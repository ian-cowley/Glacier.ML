using System;
using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Gpu.Drivers;
using Glacier.Gpu.Engines;
using Glacier.Gpu.RingBuffer;
using Glacier.ML.Core;

namespace Glacier.ML.Compute;

/// <summary>
/// Hardware accelerator for Glacier.ML operations.
/// Provides honest dual-backend GPU offload (NVIDIA CUDA PTX/CUBIN and AMD ROCm/HIP COv5 HSACO via <c>Glacier.Gpu</c>),
/// persistent CUDA ring-buffer vector kernels, and multi-core AVX-512/AVX2/NEON CPU SIMD.
/// </summary>
public static unsafe class GpuMlAccelerator
{
    private const int RingBufferAutoThreshold = 65536;
    private const int HipVectorAutoThreshold = 262144;
    private const int MetalVectorAutoThreshold = 65536;
    private const int CudaKMeansAutoRowThreshold = 512;
    private const int MetalKMeansAutoRowThreshold = 512;
    private const int HipKMeansAutoWorkThreshold = 250_000;

    private static readonly Lock s_ringInitLock = new();
    private static readonly Lock s_ringBufferLock = new();
    private static readonly ConcurrentQueue<GpuMlStreamContext> s_streamPool = new();

    private static NvidiaSassEngine? s_nvidiaEngine;
    private static PersistentRingBuffer? s_ringBuffer;
    private static IntPtr s_hVecA;
    private static IntPtr s_dVecA;
    private static IntPtr s_hVecB;
    private static IntPtr s_dVecB;
    private static IntPtr s_hVecC;
    private static IntPtr s_dVecC;
    private static nuint s_capVecBytes;

    static GpuMlAccelerator()
    {
        AppDomain.CurrentDomain.ProcessExit += static (_, _) => ShutdownRingBuffer();
    }

    internal static IntPtr ContextHandle => CudaMlBackend.Instance.ContextHandle;

    public static bool IsNvidiaAvailable => !OperatingSystem.IsMacOS() && CudaMlBackend.Instance.IsAvailable;
    public static bool IsAmdAvailable => !OperatingSystem.IsMacOS() && HipMlBackend.Instance.IsAvailable;
    public static bool IsMetalAvailable => OperatingSystem.IsMacOS() && MetalMlBackend.Instance.IsAvailable;
    public static bool IsDualGpuAvailable => IsNvidiaAvailable && IsAmdAvailable;
    public static bool IsGpuAvailable => IsNvidiaAvailable || IsAmdAvailable || IsMetalAvailable;
    public static string NvidiaDeviceName => !OperatingSystem.IsMacOS() ? CudaMlBackend.Instance.DeviceName : "Unavailable";
    public static string AmdDeviceName => !OperatingSystem.IsMacOS() ? HipMlBackend.Instance.DeviceName : "Unavailable";
    public static string MetalDeviceName => OperatingSystem.IsMacOS() ? MetalMlBackend.Instance.DeviceName : "Unavailable";

    #region Backend Resolution & Session Factories

    internal static IMlGpuBackend? TryResolveBackend(GpuTarget target, int autoWorkScale = int.MaxValue)
    {
        switch (target)
        {
            case GpuTarget.Cpu:
                return null;

            case GpuTarget.Nvidia:
                CudaMlBackend.Instance.EnsureReadyOrThrow();
                return CudaMlBackend.Instance;

            case GpuTarget.Amd:
                HipMlBackend.Instance.EnsureReadyOrThrow();
                return HipMlBackend.Instance;

            case GpuTarget.Metal:
                MetalMlBackend.Instance.EnsureReadyOrThrow();
                return MetalMlBackend.Instance;

            case GpuTarget.DualGpu:
                if (!IsNvidiaAvailable || !IsAmdAvailable)
                {
                    throw new PlatformNotSupportedException(
                        $"GpuTarget.DualGpu requires both NVIDIA CUDA (available={IsNvidiaAvailable}) and AMD ROCm/HIP (available={IsAmdAvailable}).");
                }
                return CudaMlBackend.Instance;

            case GpuTarget.Auto:
                if (OperatingSystem.IsMacOS())
                {
                    if (autoWorkScale >= MetalKMeansAutoRowThreshold && IsMetalAvailable)
                        return MetalMlBackend.Instance;
                    return null;
                }
                if (autoWorkScale >= CudaKMeansAutoRowThreshold && IsNvidiaAvailable)
                    return CudaMlBackend.Instance;
                if (autoWorkScale >= HipKMeansAutoWorkThreshold && IsAmdAvailable)
                    return HipMlBackend.Instance;
                return null;

            default:
                throw new NotSupportedException($"GpuTarget.{target} is not supported.");
        }
    }

    internal static IGpuKMeansSession? TryCreateKMeansSession(ReadOnlySpan<float> samples, int n, int k, int d, GpuTarget target)
    {
        if (n <= 0 || k <= 0 || d <= 0) return null;

        switch (target)
        {
            case GpuTarget.Cpu:
                return null;

            case GpuTarget.Nvidia:
                return CudaMlBackend.Instance.CreateKMeansSession(samples, n, k, d);

            case GpuTarget.Amd:
                return HipMlBackend.Instance.CreateKMeansSession(samples, n, k, d);

            case GpuTarget.Metal:
                return MetalMlBackend.Instance.CreateKMeansSession(samples, n, k, d);

            case GpuTarget.DualGpu:
                if (!IsNvidiaAvailable || !IsAmdAvailable)
                {
                    throw new PlatformNotSupportedException(
                        $"GpuTarget.DualGpu requires both NVIDIA CUDA (available={IsNvidiaAvailable}) and AMD ROCm/HIP (available={IsAmdAvailable}).");
                }
                return new DualGpuKMeansSession(samples, n, k, d);

            case GpuTarget.Auto:
                if (OperatingSystem.IsMacOS())
                {
                    if (n >= MetalKMeansAutoRowThreshold && IsMetalAvailable)
                    {
                        try { return MetalMlBackend.Instance.CreateKMeansSession(samples, n, k, d); }
                        catch { /* Auto permits CPU fallback if runtime driver fails */ }
                    }
                    return null;
                }
                if (n >= CudaKMeansAutoRowThreshold && IsNvidiaAvailable)
                {
                    try { return CudaMlBackend.Instance.CreateKMeansSession(samples, n, k, d); }
                    catch { /* Auto permits CPU fallback if runtime driver fails */ }
                }
                if ((long)n * d >= HipKMeansAutoWorkThreshold && IsAmdAvailable)
                {
                    try { return HipMlBackend.Instance.CreateKMeansSession(samples, n, k, d); }
                    catch { /* Auto permits CPU fallback if runtime driver fails */ }
                }
                return null;

            default:
                throw new NotSupportedException($"GpuTarget.{target} is not supported.");
        }
    }

    internal static IGpuGbdtSession? TryCreateGbdtSession(byte[][] trBins, int nRows, int nFeat, GpuTarget target)
    {
        if (nRows <= 0 || nFeat <= 0) return null;

        switch (target)
        {
            case GpuTarget.Cpu:
                return null;
            case GpuTarget.Nvidia:
                return CudaMlBackend.Instance.CreateGbdtSession(trBins, nRows, nFeat);
            case GpuTarget.Amd:
                return HipMlBackend.Instance.CreateGbdtSession(trBins, nRows, nFeat);
            case GpuTarget.Metal:
                return MetalMlBackend.Instance.CreateGbdtSession(trBins, nRows, nFeat);
            case GpuTarget.DualGpu:
                if (!IsNvidiaAvailable || !IsAmdAvailable)
                {
                    throw new PlatformNotSupportedException(
                        $"GpuTarget.DualGpu requires both NVIDIA CUDA (available={IsNvidiaAvailable}) and AMD ROCm/HIP (available={IsAmdAvailable}).");
                }
                return CudaMlBackend.Instance.CreateGbdtSession(trBins, nRows, nFeat);
            case GpuTarget.Auto:
                if (OperatingSystem.IsMacOS())
                {
                    if (nRows >= 100_000 && IsMetalAvailable)
                    {
                        try { return MetalMlBackend.Instance.CreateGbdtSession(trBins, nRows, nFeat); }
                        catch { }
                    }
                    return null;
                }
                // Only offload GBDT histograms in Auto mode for large tables where GPU shared atomics beat Zen 5 AVX-512
                if (nRows >= 100_000 && IsNvidiaAvailable)
                {
                    try { return CudaMlBackend.Instance.CreateGbdtSession(trBins, nRows, nFeat); }
                    catch { }
                }
                if (nRows >= 250_000 && IsAmdAvailable)
                {
                    try { return HipMlBackend.Instance.CreateGbdtSession(trBins, nRows, nFeat); }
                    catch { }
                }
                return null;
            default:
                throw new NotSupportedException($"GpuTarget.{target} is not supported.");
        }
    }

    #endregion

    #region K-Means Assignment Offload

    /// <summary>
    /// Executes nearest-centroid assignment across N samples on the specified hardware target.
    /// Returns true if executed on GPU, false if caller should execute on CPU (<see cref="GpuTarget.Cpu"/> or small <see cref="GpuTarget.Auto"/>).
    /// Explicit GPU targets (<see cref="GpuTarget.Nvidia"/>, <see cref="GpuTarget.Amd"/>, <see cref="GpuTarget.DualGpu"/>)
    /// fail loudly by throwing an exception if the requested hardware is unavailable or fails—never silently falling back to CPU.
    /// </summary>
    public static bool AssignClustersGpu(
        ReadOnlySpan<float> samples,
        ReadOnlySpan<float> centroids,
        Span<int> assignments,
        int n,
        int k,
        int d,
        GpuTarget target = GpuTarget.Auto)
    {
        if (n <= 0 || k <= 0 || d <= 0)
        {
            if (target is GpuTarget.Nvidia or GpuTarget.Amd or GpuTarget.Metal or GpuTarget.DualGpu)
            {
                _ = TryResolveBackend(target);
            }
            return false;
        }

        if (samples.Length < (long)n * d)
            throw new ArgumentException("Samples span is smaller than n * d.", nameof(samples));
        if (centroids.Length < (long)k * d)
            throw new ArgumentException("Centroids span is smaller than k * d.", nameof(centroids));
        if (assignments.Length < n)
            throw new ArgumentException("Assignments span is smaller than n.", nameof(assignments));

        switch (target)
        {
            case GpuTarget.Cpu:
                return false;

            case GpuTarget.Nvidia:
                CudaMlBackend.Instance.KMeansAssign(samples, centroids, assignments, n, k, d);
                return true;

            case GpuTarget.Amd:
                HipMlBackend.Instance.KMeansAssign(samples, centroids, assignments, n, k, d);
                return true;

            case GpuTarget.Metal:
                MetalMlBackend.Instance.KMeansAssign(samples, centroids, assignments, n, k, d);
                return true;

            case GpuTarget.DualGpu:
                if (!IsNvidiaAvailable || !IsAmdAvailable)
                {
                    throw new PlatformNotSupportedException(
                        $"GpuTarget.DualGpu requires both NVIDIA CUDA (available={IsNvidiaAvailable}) and AMD ROCm/HIP (available={IsAmdAvailable}).");
                }
                ExecuteDualGpuKMeansAssign(samples, centroids, assignments, n, k, d);
                return true;

            case GpuTarget.Auto:
                if (OperatingSystem.IsMacOS())
                {
                    if (n >= MetalKMeansAutoRowThreshold && IsMetalAvailable)
                    {
                        try
                        {
                            MetalMlBackend.Instance.KMeansAssign(samples, centroids, assignments, n, k, d);
                            return true;
                        }
                        catch
                        {
                            // Auto allows safe fallback
                        }
                    }
                    return false;
                }
                if (n >= CudaKMeansAutoRowThreshold && IsNvidiaAvailable)
                {
                    try
                    {
                        CudaMlBackend.Instance.KMeansAssign(samples, centroids, assignments, n, k, d);
                        return true;
                    }
                    catch
                    {
                        // Auto allows safe fallback
                    }
                }
                if ((long)n * d >= HipKMeansAutoWorkThreshold && IsAmdAvailable)
                {
                    try
                    {
                        HipMlBackend.Instance.KMeansAssign(samples, centroids, assignments, n, k, d);
                        return true;
                    }
                    catch
                    {
                        // Auto allows safe fallback
                    }
                }
                return false;

            default:
                throw new NotSupportedException($"GpuTarget.{target} is not supported.");
        }
    }

    private static void ExecuteDualGpuKMeansAssign(
        ReadOnlySpan<float> samples,
        ReadOnlySpan<float> centroids,
        Span<int> assignments,
        int n,
        int k,
        int d)
    {
        if (n < 2)
        {
            CudaMlBackend.Instance.KMeansAssign(samples, centroids, assignments, n, k, d);
            return;
        }

        // Split ~75% to discrete NVIDIA CUDA and ~25% to AMD RDNA iGPU
        int split = Math.Clamp((n * 3) / 4, 1, n - 1);
        int rightCount = n - split;

        fixed (float* pS = samples)
        fixed (float* pC = centroids)
        fixed (int* pA = assignments)
        {
            nint addrS = (nint)pS;
            nint addrC = (nint)pC;
            nint addrA = (nint)pA;

            Exception? errNv = null, errAmd = null;
            Parallel.Invoke(
                () =>
                {
                    try
                    {
                        CudaMlBackend.Instance.KMeansAssign(
                            new ReadOnlySpan<float>((float*)addrS, split * d),
                            new ReadOnlySpan<float>((float*)addrC, k * d),
                            new Span<int>((int*)addrA, split),
                            split, k, d);
                    }
                    catch (Exception ex) { errNv = ex; }
                },
                () =>
                {
                    try
                    {
                        HipMlBackend.Instance.KMeansAssign(
                            new ReadOnlySpan<float>((float*)addrS + (long)split * d, rightCount * d),
                            new ReadOnlySpan<float>((float*)addrC, k * d),
                            new Span<int>((int*)addrA + split, rightCount),
                            rightCount, k, d);
                    }
                    catch (Exception ex) { errAmd = ex; }
                });

            if (errNv != null) throw new AggregateException("DualGpu KMeansAssign failed on NVIDIA.", errNv);
            if (errAmd != null) throw new AggregateException("DualGpu KMeansAssign failed on AMD HIP.", errAmd);
        }
    }

    #endregion

    #region TreeSHAP & k-NN Offload

    internal static bool TryComputeTreeShapLeaf(
        ReadOnlySpan<float> samples,
        int nRows,
        int nCols,
        int nLeaves,
        ReadOnlySpan<int> leafCondStart,
        ReadOnlySpan<int> leafCondLen,
        ReadOnlySpan<float> leafValues,
        ReadOnlySpan<int> condFeat,
        ReadOnlySpan<float> condMin,
        ReadOnlySpan<float> condMax,
        ReadOnlySpan<byte> condAllowNan,
        ReadOnlySpan<float> condQ,
        ReadOnlySpan<float> shapWeights,
        Span<float> outShap,
        GpuTarget target)
    {
        switch (target)
        {
            case GpuTarget.Cpu:
                return false;

            case GpuTarget.Nvidia:
                CudaMlBackend.Instance.ComputeTreeShapLeaf(samples, nRows, nCols, nLeaves, leafCondStart, leafCondLen, leafValues, condFeat, condMin, condMax, condAllowNan, condQ, shapWeights, outShap);
                return true;

            case GpuTarget.Amd:
                HipMlBackend.Instance.ComputeTreeShapLeaf(samples, nRows, nCols, nLeaves, leafCondStart, leafCondLen, leafValues, condFeat, condMin, condMax, condAllowNan, condQ, shapWeights, outShap);
                return true;

            case GpuTarget.Metal:
                MetalMlBackend.Instance.ComputeTreeShapLeaf(samples, nRows, nCols, nLeaves, leafCondStart, leafCondLen, leafValues, condFeat, condMin, condMax, condAllowNan, condQ, shapWeights, outShap);
                return true;

            case GpuTarget.DualGpu:
                if (!IsNvidiaAvailable || !IsAmdAvailable)
                    throw new PlatformNotSupportedException($"GpuTarget.DualGpu requires both NVIDIA CUDA and AMD HIP.");
                ExecuteDualGpuTreeShap(samples, nRows, nCols, nLeaves, leafCondStart, leafCondLen, leafValues, condFeat, condMin, condMax, condAllowNan, condQ, shapWeights, outShap);
                return true;

            case GpuTarget.Auto:
                long work = (long)nRows * nLeaves;
                if (OperatingSystem.IsMacOS())
                {
                    if (work >= 100_000 && IsMetalAvailable)
                    {
                        try
                        {
                            MetalMlBackend.Instance.ComputeTreeShapLeaf(samples, nRows, nCols, nLeaves, leafCondStart, leafCondLen, leafValues, condFeat, condMin, condMax, condAllowNan, condQ, shapWeights, outShap);
                            return true;
                        }
                        catch { }
                    }
                    return false;
                }
                if (work >= 100_000 && IsNvidiaAvailable)
                {
                    try
                    {
                        CudaMlBackend.Instance.ComputeTreeShapLeaf(samples, nRows, nCols, nLeaves, leafCondStart, leafCondLen, leafValues, condFeat, condMin, condMax, condAllowNan, condQ, shapWeights, outShap);
                        return true;
                    }
                    catch { }
                }
                if (work >= 500_000 && IsAmdAvailable)
                {
                    try
                    {
                        HipMlBackend.Instance.ComputeTreeShapLeaf(samples, nRows, nCols, nLeaves, leafCondStart, leafCondLen, leafValues, condFeat, condMin, condMax, condAllowNan, condQ, shapWeights, outShap);
                        return true;
                    }
                    catch { }
                }
                return false;

            default:
                throw new NotSupportedException($"GpuTarget.{target} is not supported.");
        }
    }

    private static void ExecuteDualGpuTreeShap(
        ReadOnlySpan<float> samples,
        int nRows,
        int nCols,
        int nLeaves,
        ReadOnlySpan<int> leafCondStart,
        ReadOnlySpan<int> leafCondLen,
        ReadOnlySpan<float> leafValues,
        ReadOnlySpan<int> condFeat,
        ReadOnlySpan<float> condMin,
        ReadOnlySpan<float> condMax,
        ReadOnlySpan<byte> condAllowNan,
        ReadOnlySpan<float> condQ,
        ReadOnlySpan<float> shapWeights,
        Span<float> outShap)
    {
        if (nRows < 2)
        {
            CudaMlBackend.Instance.ComputeTreeShapLeaf(samples, nRows, nCols, nLeaves, leafCondStart, leafCondLen, leafValues, condFeat, condMin, condMax, condAllowNan, condQ, shapWeights, outShap);
            return;
        }

        int split = Math.Clamp((nRows * 3) / 4, 1, nRows - 1);
        int rightRows = nRows - split;
        int nCond = condFeat.Length;

        fixed (float* pSamples = samples)
        fixed (int* pStart = leafCondStart)
        fixed (int* pLen = leafCondLen)
        fixed (float* pVal = leafValues)
        fixed (int* pFeat = condFeat)
        fixed (float* pMin = condMin)
        fixed (float* pMax = condMax)
        fixed (byte* pNan = condAllowNan)
        fixed (float* pQ = condQ)
        fixed (float* pW = shapWeights)
        fixed (float* pOut = outShap)
        {
            nint aS = (nint)pSamples, aSt = (nint)pStart, aLn = (nint)pLen, aV = (nint)pVal;
            nint aF = (nint)pFeat, aMn = (nint)pMin, aMx = (nint)pMax, aNn = (nint)pNan, aQ = (nint)pQ, aW = (nint)pW, aOut = (nint)pOut;
            int wLen = shapWeights.Length;

            Exception? errNv = null, errAmd = null;
            Parallel.Invoke(
                () =>
                {
                    try
                    {
                        CudaMlBackend.Instance.ComputeTreeShapLeaf(
                            new ReadOnlySpan<float>((float*)aS, split * nCols), split, nCols, nLeaves,
                            new ReadOnlySpan<int>((int*)aSt, nLeaves), new ReadOnlySpan<int>((int*)aLn, nLeaves), new ReadOnlySpan<float>((float*)aV, nLeaves),
                            new ReadOnlySpan<int>((int*)aF, nCond), new ReadOnlySpan<float>((float*)aMn, nCond), new ReadOnlySpan<float>((float*)aMx, nCond),
                            new ReadOnlySpan<byte>((byte*)aNn, nCond), new ReadOnlySpan<float>((float*)aQ, nCond), new ReadOnlySpan<float>((float*)aW, wLen),
                            new Span<float>((float*)aOut, split * nCols));
                    }
                    catch (Exception ex) { errNv = ex; }
                },
                () =>
                {
                    try
                    {
                        HipMlBackend.Instance.ComputeTreeShapLeaf(
                            new ReadOnlySpan<float>((float*)aS + (long)split * nCols, rightRows * nCols), rightRows, nCols, nLeaves,
                            new ReadOnlySpan<int>((int*)aSt, nLeaves), new ReadOnlySpan<int>((int*)aLn, nLeaves), new ReadOnlySpan<float>((float*)aV, nLeaves),
                            new ReadOnlySpan<int>((int*)aF, nCond), new ReadOnlySpan<float>((float*)aMn, nCond), new ReadOnlySpan<float>((float*)aMx, nCond),
                            new ReadOnlySpan<byte>((byte*)aNn, nCond), new ReadOnlySpan<float>((float*)aQ, nCond), new ReadOnlySpan<float>((float*)aW, wLen),
                            new Span<float>((float*)aOut + (long)split * nCols, rightRows * nCols));
                    }
                    catch (Exception ex) { errAmd = ex; }
                });

            if (errNv != null) throw new AggregateException("DualGpu TreeSHAP failed on NVIDIA.", errNv);
            if (errAmd != null) throw new AggregateException("DualGpu TreeSHAP failed on AMD HIP.", errAmd);
        }
    }

    internal static bool TryComputeKnnDistSq(
        ReadOnlySpan<float> queries,
        ReadOnlySpan<float> corpus,
        Span<float> outDistSq,
        int nQueries,
        int nCorpus,
        int d,
        int queryOffset,
        GpuTarget target)
    {
        switch (target)
        {
            case GpuTarget.Cpu:
                return false;
            case GpuTarget.Nvidia:
                CudaMlBackend.Instance.ComputeKnnDistSq(queries, corpus, outDistSq, nQueries, nCorpus, d, queryOffset);
                return true;
            case GpuTarget.Amd:
                HipMlBackend.Instance.ComputeKnnDistSq(queries, corpus, outDistSq, nQueries, nCorpus, d, queryOffset);
                return true;
            case GpuTarget.Metal:
                MetalMlBackend.Instance.ComputeKnnDistSq(queries, corpus, outDistSq, nQueries, nCorpus, d, queryOffset);
                return true;
            case GpuTarget.DualGpu:
                if (!IsNvidiaAvailable || !IsAmdAvailable)
                    throw new PlatformNotSupportedException("GpuTarget.DualGpu requires both NVIDIA CUDA and AMD HIP.");
                CudaMlBackend.Instance.ComputeKnnDistSq(queries, corpus, outDistSq, nQueries, nCorpus, d, queryOffset);
                return true;
            case GpuTarget.Auto:
                long ops = (long)nQueries * nCorpus * d;
                if (OperatingSystem.IsMacOS())
                {
                    if (ops >= 2_000_000 && IsMetalAvailable)
                    {
                        try { MetalMlBackend.Instance.ComputeKnnDistSq(queries, corpus, outDistSq, nQueries, nCorpus, d, queryOffset); return true; }
                        catch { }
                    }
                    return false;
                }
                if (ops >= 2_000_000 && IsNvidiaAvailable)
                {
                    try { CudaMlBackend.Instance.ComputeKnnDistSq(queries, corpus, outDistSq, nQueries, nCorpus, d, queryOffset); return true; }
                    catch { }
                }
                if (ops >= 8_000_000 && IsAmdAvailable)
                {
                    try { HipMlBackend.Instance.ComputeKnnDistSq(queries, corpus, outDistSq, nQueries, nCorpus, d, queryOffset); return true; }
                    catch { }
                }
                return false;
            default:
                throw new NotSupportedException($"GpuTarget.{target} is not supported.");
        }
    }

    #endregion

    #region Matrix Operations (CPU SIMD Gram Matrix / Projection)

    /// <summary>
    /// Computes the Gram matrix G = X^T * X (size D x D) from feature matrix X (size N x D) on multi-core CPU SIMD.
    /// Supports <see cref="GpuTarget.Auto"/> and <see cref="GpuTarget.Cpu"/>; throws <see cref="NotSupportedException"/> for explicit GPU-only targets.
    /// </summary>
    public static void ComputeGramMatrix(FeatureMatrix x, Span<float> gram, GpuTarget target = GpuTarget.Auto)
    {
        ArgumentNullException.ThrowIfNull(x);
        if (target is GpuTarget.Nvidia or GpuTarget.Amd or GpuTarget.Metal or GpuTarget.DualGpu)
            throw new NotSupportedException($"GpuTarget.{target} is not supported by ComputeGramMatrix (CPU SIMD only). Use Auto or Cpu.");

        int n = x.Rows;
        int d = x.Columns;
        long dd = (long)d * d;
        if (gram.Length < dd)
            throw new ArgumentException("Gram buffer is too small.", nameof(gram));
        if (n == 0 || d == 0) return;

        if (x.IsColumnar)
        {
            ReadOnlyMemory<float>[] colMemories = new ReadOnlyMemory<float>[d];
            for (int c = 0; c < d; c++) colMemories[c] = x.GetColumnMemory(c);

            fixed (float* pGram = gram)
            {
                float* pG = pGram;
                Parallel.For(0, d, i =>
                {
                    ReadOnlySpan<float> colI = colMemories[i].Span;
                    for (int j = i; j < d; j++)
                    {
                        float val = DotProductSimd(colI, colMemories[j].Span);
                        pG[(long)i * d + j] = val;
                        pG[(long)j * d + i] = val;
                    }
                });
            }
            return;
        }

        nuint byteCount = checked((nuint)((long)d * n * sizeof(float)));
        float* pXTransposed = (float*)NativeMemory.AlignedAlloc(byteCount, 64);

        try
        {
            fixed (float* pXRaw = x.Span)
            {
                float* pSrc = pXRaw;
                Parallel.For(0, d, col =>
                {
                    long colOffset = (long)col * n;
                    for (int row = 0; row < n; row++)
                    {
                        pXTransposed[colOffset + row] = pSrc[(long)row * d + col];
                    }
                });
            }

            fixed (float* pGram = gram)
            {
                float* pG = pGram;
                Parallel.For(0, d, i =>
                {
                    var colI = new ReadOnlySpan<float>(pXTransposed + ((long)i * n), n);
                    for (int j = i; j < d; j++)
                    {
                        var colJ = new ReadOnlySpan<float>(pXTransposed + ((long)j * n), n);
                        float val = DotProductSimd(colI, colJ);
                        pG[(long)i * d + j] = val;
                        pG[(long)j * d + i] = val;
                    }
                });
            }
        }
        finally
        {
            NativeMemory.AlignedFree(pXTransposed);
        }
    }

    /// <summary>
    /// Computes feature projection Y = X * W where X is (N x D) and W is (D x K), producing (N x K) on multi-core CPU SIMD.
    /// Supports <see cref="GpuTarget.Auto"/> and <see cref="GpuTarget.Cpu"/>; throws <see cref="NotSupportedException"/> for explicit GPU-only targets.
    /// </summary>
    public static void ProjectFeatures(
        FeatureMatrix x,
        ReadOnlySpan<float> weights,
        Span<float> destination,
        int k,
        GpuTarget target = GpuTarget.Auto)
    {
        ArgumentNullException.ThrowIfNull(x);
        if (target is GpuTarget.Nvidia or GpuTarget.Amd or GpuTarget.Metal or GpuTarget.DualGpu)
            throw new NotSupportedException($"GpuTarget.{target} is not supported by ProjectFeatures (CPU SIMD only). Use Auto or Cpu.");
        if (k <= 0)
            throw new ArgumentOutOfRangeException(nameof(k), "Projection component count k must be positive.");

        int n = x.Rows;
        int d = x.Columns;
        if (weights.Length < (long)d * k)
            throw new ArgumentException("Weights buffer length mismatch.", nameof(weights));
        if (destination.Length < (long)n * k)
            throw new ArgumentException("Destination buffer length mismatch.", nameof(destination));
        if (n == 0 || d == 0) return;

        if (x.IsColumnar)
        {
            ReadOnlyMemory<float>[] colMemories = new ReadOnlyMemory<float>[d];
            for (int c = 0; c < d; c++) colMemories[c] = x.GetColumnMemory(c);

            fixed (float* pW = weights)
            fixed (float* pDest = destination)
            {
                float* pWPtr = pW;
                float* pD = pDest;
                Parallel.For(0, n, i =>
                {
                    long yOffset = (long)i * k;
                    for (int j = 0; j < k; j++) pD[yOffset + j] = 0f;
                    for (int p = 0; p < d; p++)
                    {
                        float xp = colMemories[p].Span[i];
                        long wRow = (long)p * k;
                        for (int j = 0; j < k; j++) pD[yOffset + j] += xp * pWPtr[wRow + j];
                    }
                });
            }
            return;
        }

        nuint byteCount = checked((nuint)((long)k * d * sizeof(float)));
        float* pWTransposed = (float*)NativeMemory.AlignedAlloc(byteCount, 64);

        try
        {
            for (int p = 0; p < d; p++)
            {
                long pRow = (long)p * k;
                for (int j = 0; j < k; j++)
                {
                    pWTransposed[(long)j * d + p] = weights[(int)(pRow + j)];
                }
            }

            fixed (float* pXRaw = x.Span)
            fixed (float* pDest = destination)
            {
                float* pSrc = pXRaw;
                float* pD = pDest;
                Parallel.For(0, n, i =>
                {
                    var xRow = new ReadOnlySpan<float>(pSrc + ((long)i * d), d);
                    long yOffset = (long)i * k;
                    for (int j = 0; j < k; j++)
                    {
                        var wComp = new ReadOnlySpan<float>(pWTransposed + ((long)j * d), d);
                        pD[yOffset + j] = DotProductSimd(xRow, wComp);
                    }
                });
            }
        }
        finally
        {
            NativeMemory.AlignedFree(pWTransposed);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    private static float DotProductSimd(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        float sum = 0f;
        int i = 0;
        int length = a.Length;

        if (Vector512.IsHardwareAccelerated && length >= Vector512<float>.Count)
        {
            var acc512 = Vector512<float>.Zero;
            int step = Vector512<float>.Count;
            int limit = length - step;
            while (i <= limit)
            {
                var va = Vector512.LoadUnsafe(ref MemoryMarshal.GetReference(a), (nuint)i);
                var vb = Vector512.LoadUnsafe(ref MemoryMarshal.GetReference(b), (nuint)i);
                acc512 = Vector512.FusedMultiplyAdd(va, vb, acc512);
                i += step;
            }
            sum += Vector512.Sum(acc512);
        }
        else if (Vector256.IsHardwareAccelerated && length >= Vector256<float>.Count)
        {
            var acc256 = Vector256<float>.Zero;
            int step = Vector256<float>.Count;
            int limit = length - step;
            while (i <= limit)
            {
                var va = Vector256.LoadUnsafe(ref MemoryMarshal.GetReference(a), (nuint)i);
                var vb = Vector256.LoadUnsafe(ref MemoryMarshal.GetReference(b), (nuint)i);
                acc256 = Vector256.FusedMultiplyAdd(va, vb, acc256);
                i += step;
            }
            sum += Vector256.Sum(acc256);
        }

        for (; i < length; i++) sum += a[i] * b[i];
        return sum;
    }

    #endregion

    #region Persistent Ring Buffer & Vector Operations

    [MethodImpl(MethodImplOptions.NoInlining)]
    public static PersistentRingBuffer? GetRingBuffer()
    {
        if (s_ringBuffer != null && !s_ringBuffer.IsDisposed) return s_ringBuffer;
        lock (s_ringInitLock)
        {
            if (s_ringBuffer != null && !s_ringBuffer.IsDisposed) return s_ringBuffer;
            if (!IsNvidiaAvailable) return null;

            try
            {
                s_nvidiaEngine ??= new NvidiaSassEngine();
                if (!s_nvidiaEngine.IsInitialized)
                    s_nvidiaEngine.Initialize();

                s_ringBuffer = s_nvidiaEngine.GetOrCreateRingBuffer(256);
                return s_ringBuffer;
            }
            catch
            {
                return null;
            }
        }
    }

    /// <summary>
    /// Cleanly shuts down the persistent GPU ring buffer worker and pooled stream contexts if running.
    /// </summary>
    public static void ShutdownRingBuffer()
    {
        lock (s_ringBufferLock)
        {
            try
            {
                if (s_ringBuffer != null && !s_ringBuffer.IsDisposed)
                {
                    s_ringBuffer.Dispose();
                    s_ringBuffer = null;
                }
            }
            catch
            {
                // Ignore teardown errors on process exit
            }
        }

        while (s_streamPool.TryDequeue(out var ctx))
        {
            try { ctx.Dispose(); } catch { }
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool EnsureVectorBuffers(nuint requiredBytes)
    {
        nuint allocBytes = requiredBytes < 1024 * 1024 ? 1024 * 1024 : requiredBytes;
        if (allocBytes <= s_capVecBytes && s_hVecA != IntPtr.Zero && s_hVecB != IntPtr.Zero && s_hVecC != IntPtr.Zero)
            return true;

        bool wasRingRunning = s_ringBuffer != null && !s_ringBuffer.IsDisposed;
        if (wasRingRunning)
        {
            s_ringBuffer!.Dispose();
            s_ringBuffer = null;
        }

        if (s_hVecA != IntPtr.Zero) { CuDriver.MemFreeHost(s_hVecA); s_hVecA = s_dVecA = IntPtr.Zero; }
        if (s_hVecB != IntPtr.Zero) { CuDriver.MemFreeHost(s_hVecB); s_hVecB = s_dVecB = IntPtr.Zero; }
        if (s_hVecC != IntPtr.Zero) { CuDriver.MemFreeHost(s_hVecC); s_hVecC = s_dVecC = IntPtr.Zero; }
        s_capVecBytes = 0;

        uint flags = CuDriver.CU_MEMHOSTALLOC_DEVICEMAP | CuDriver.CU_MEMHOSTALLOC_PORTABLE;
        IntPtr hA = IntPtr.Zero, dA = IntPtr.Zero;
        IntPtr hB = IntPtr.Zero, dB = IntPtr.Zero;
        IntPtr hC = IntPtr.Zero, dC = IntPtr.Zero;

        if (CuDriver.MemHostAlloc(out hA, allocBytes, flags) != 0 ||
            CuDriver.MemHostGetDevicePointer(out dA, hA, 0) != 0 ||
            CuDriver.MemHostAlloc(out hB, allocBytes, flags) != 0 ||
            CuDriver.MemHostGetDevicePointer(out dB, hB, 0) != 0 ||
            CuDriver.MemHostAlloc(out hC, allocBytes, flags) != 0 ||
            CuDriver.MemHostGetDevicePointer(out dC, hC, 0) != 0)
        {
            if (hA != IntPtr.Zero) CuDriver.MemFreeHost(hA);
            if (hB != IntPtr.Zero) CuDriver.MemFreeHost(hB);
            if (hC != IntPtr.Zero) CuDriver.MemFreeHost(hC);
            return false;
        }

        s_hVecA = hA; s_dVecA = dA;
        s_hVecB = hB; s_dVecB = dB;
        s_hVecC = hC; s_dVecC = dC;
        s_capVecBytes = allocBytes;

        if (wasRingRunning && s_nvidiaEngine != null)
        {
            s_ringBuffer = s_nvidiaEngine.GetOrCreateRingBuffer(256);
        }
        return true;
    }

    /// <summary>
    /// Executes element-wise vector addition: C = A + B.
    /// Explicit GPU targets (<see cref="GpuTarget.Nvidia"/>, <see cref="GpuTarget.Amd"/>, <see cref="GpuTarget.DualGpu"/>)
    /// execute strictly on the requested GPU hardware and throw if unavailable or failing.
    /// </summary>
    public static void VectorAdd(
        ReadOnlySpan<float> a,
        ReadOnlySpan<float> b,
        Span<float> destination,
        GpuTarget target = GpuTarget.Auto)
    {
        int count = a.Length;
        if (b.Length != count || destination.Length < count)
            throw new ArgumentException("Vector dimension mismatch.");

        switch (target)
        {
            case GpuTarget.Cpu:
                if (count > 0) VectorAddSimd(a, b, destination);
                return;

            case GpuTarget.Nvidia:
                CudaMlBackend.Instance.EnsureReadyOrThrow();
                if (count == 0) return;
                if (!TryExecuteRingBufferVectorOp(TaskOpCode.VectorAdd, a, b, destination, 0f))
                {
                    CudaMlBackend.Instance.VectorAdd(a, b, destination);
                }
                return;

            case GpuTarget.Amd:
                HipMlBackend.Instance.VectorAdd(a, b, destination);
                return;

            case GpuTarget.Metal:
                MetalMlBackend.Instance.VectorAdd(a, b, destination);
                return;

            case GpuTarget.DualGpu:
                if (!IsNvidiaAvailable || !IsAmdAvailable)
                    throw new PlatformNotSupportedException($"GpuTarget.DualGpu requires both NVIDIA CUDA and AMD HIP.");
                ExecuteDualGpuVectorOp(isFma: false, a, b, destination, 0f);
                return;

            case GpuTarget.Auto:
                if (count == 0) return;
                if (OperatingSystem.IsMacOS())
                {
                    if (count >= MetalVectorAutoThreshold && IsMetalAvailable)
                    {
                        try { MetalMlBackend.Instance.VectorAdd(a, b, destination); return; }
                        catch { }
                    }
                    VectorAddSimd(a, b, destination);
                    return;
                }
                if (count >= RingBufferAutoThreshold && IsNvidiaAvailable &&
                    TryExecuteRingBufferVectorOp(TaskOpCode.VectorAdd, a, b, destination, 0f))
                    return;
                if (count >= HipVectorAutoThreshold && IsAmdAvailable)
                {
                    try { HipMlBackend.Instance.VectorAdd(a, b, destination); return; }
                    catch { }
                }
                VectorAddSimd(a, b, destination);
                return;

            default:
                throw new NotSupportedException($"GpuTarget.{target} is not supported.");
        }
    }

    /// <summary>
    /// Executes element-wise fused multiply-add: C = A * scalar + B.
    /// Explicit GPU targets (<see cref="GpuTarget.Nvidia"/>, <see cref="GpuTarget.Amd"/>, <see cref="GpuTarget.DualGpu"/>)
    /// execute strictly on the requested GPU hardware and throw if unavailable or failing.
    /// </summary>
    public static void VectorFma(
        ReadOnlySpan<float> a,
        ReadOnlySpan<float> b,
        Span<float> destination,
        float scalar,
        GpuTarget target = GpuTarget.Auto)
    {
        int count = a.Length;
        if (b.Length != count || destination.Length < count)
            throw new ArgumentException("Vector dimension mismatch.");

        switch (target)
        {
            case GpuTarget.Cpu:
                if (count > 0) VectorFmaSimd(a, b, destination, scalar);
                return;

            case GpuTarget.Nvidia:
                CudaMlBackend.Instance.EnsureReadyOrThrow();
                if (count == 0) return;
                if (!TryExecuteRingBufferVectorOp(TaskOpCode.VectorFma, a, b, destination, scalar))
                {
                    CudaMlBackend.Instance.VectorFma(a, b, destination, scalar);
                }
                return;

            case GpuTarget.Amd:
                HipMlBackend.Instance.VectorFma(a, b, destination, scalar);
                return;

            case GpuTarget.Metal:
                MetalMlBackend.Instance.VectorFma(a, b, destination, scalar);
                return;

            case GpuTarget.DualGpu:
                if (!IsNvidiaAvailable || !IsAmdAvailable)
                    throw new PlatformNotSupportedException($"GpuTarget.DualGpu requires both NVIDIA CUDA and AMD HIP.");
                ExecuteDualGpuVectorOp(isFma: true, a, b, destination, scalar);
                return;

            case GpuTarget.Auto:
                if (count == 0) return;
                if (OperatingSystem.IsMacOS())
                {
                    if (count >= MetalVectorAutoThreshold && IsMetalAvailable)
                    {
                        try { MetalMlBackend.Instance.VectorFma(a, b, destination, scalar); return; }
                        catch { }
                    }
                    VectorFmaSimd(a, b, destination, scalar);
                    return;
                }
                if (count >= RingBufferAutoThreshold && IsNvidiaAvailable &&
                    TryExecuteRingBufferVectorOp(TaskOpCode.VectorFma, a, b, destination, scalar))
                    return;
                if (count >= HipVectorAutoThreshold && IsAmdAvailable)
                {
                    try { HipMlBackend.Instance.VectorFma(a, b, destination, scalar); return; }
                    catch { }
                }
                VectorFmaSimd(a, b, destination, scalar);
                return;

            default:
                throw new NotSupportedException($"GpuTarget.{target} is not supported.");
        }
    }

    private static void ExecuteDualGpuVectorOp(bool isFma, ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> destination, float scalar)
    {
        int count = a.Length;
        if (count == 0) return;
        if (count < 2)
        {
            if (isFma) CudaMlBackend.Instance.VectorFma(a, b, destination, scalar);
            else CudaMlBackend.Instance.VectorAdd(a, b, destination);
            return;
        }

        int split = Math.Clamp((count * 3) / 4, 1, count - 1);
        int right = count - split;
        fixed (float* pA = a)
        fixed (float* pB = b)
        fixed (float* pD = destination)
        {
            nint addrA = (nint)pA, addrB = (nint)pB, addrD = (nint)pD;
            Exception? errNv = null, errAmd = null;
            Parallel.Invoke(
                () =>
                {
                    try
                    {
                        var sa = new ReadOnlySpan<float>((float*)addrA, split);
                        var sb = new ReadOnlySpan<float>((float*)addrB, split);
                        var sd = new Span<float>((float*)addrD, split);
                        if (isFma) CudaMlBackend.Instance.VectorFma(sa, sb, sd, scalar);
                        else CudaMlBackend.Instance.VectorAdd(sa, sb, sd);
                    }
                    catch (Exception ex) { errNv = ex; }
                },
                () =>
                {
                    try
                    {
                        var sa = new ReadOnlySpan<float>((float*)addrA + split, right);
                        var sb = new ReadOnlySpan<float>((float*)addrB + split, right);
                        var sd = new Span<float>((float*)addrD + split, right);
                        if (isFma) HipMlBackend.Instance.VectorFma(sa, sb, sd, scalar);
                        else HipMlBackend.Instance.VectorAdd(sa, sb, sd);
                    }
                    catch (Exception ex) { errAmd = ex; }
                });
            if (errNv != null) throw new AggregateException("DualGpu vector op failed on NVIDIA.", errNv);
            if (errAmd != null) throw new AggregateException("DualGpu vector op failed on AMD HIP.", errAmd);
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool TryExecuteRingBufferVectorOp(
        TaskOpCode opCode,
        ReadOnlySpan<float> a,
        ReadOnlySpan<float> b,
        Span<float> destination,
        float scalar)
    {
        if (!IsNvidiaAvailable) return false;

        int count = a.Length;
        nuint bytes = checked((nuint)(uint)count * sizeof(float));

        lock (s_ringBufferLock)
        {
            try
            {
                lock (s_ringInitLock)
                {
                    s_nvidiaEngine ??= new NvidiaSassEngine();
                    if (!s_nvidiaEngine.IsInitialized)
                        s_nvidiaEngine.Initialize();
                }

                if (CuDriver.CtxSetCurrent(s_nvidiaEngine.ContextHandle) != 0)
                    return false;

                if (!EnsureVectorBuffers(bytes))
                    return false;

                var ring = GetRingBuffer();
                if (ring == null) return false;

                var spanA = new Span<float>((void*)s_hVecA, count);
                var spanB = new Span<float>((void*)s_hVecB, count);
                a.CopyTo(spanA);
                b.CopyTo(spanB);

                ring.SubmitAndWait(opCode, (uint)count, (ulong)s_dVecA, (ulong)s_dVecB, (ulong)s_dVecC, scalar);

                var spanC = new ReadOnlySpan<float>((void*)s_hVecC, count);
                spanC.CopyTo(destination);
                return true;
            }
            catch
            {
                return false;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    private static void VectorAddSimd(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> dest)
    {
        int length = a.Length;
        int i = 0;
        ref float rA = ref MemoryMarshal.GetReference(a);
        ref float rB = ref MemoryMarshal.GetReference(b);
        ref float rD = ref MemoryMarshal.GetReference(dest);

        if (Vector512.IsHardwareAccelerated && length >= Vector512<float>.Count)
        {
            int step = Vector512<float>.Count;
            int limit = length - step;
            while (i <= limit)
            {
                var va = Vector512.LoadUnsafe(ref rA, (nuint)i);
                var vb = Vector512.LoadUnsafe(ref rB, (nuint)i);
                (va + vb).StoreUnsafe(ref rD, (nuint)i);
                i += step;
            }
        }
        else if (Vector256.IsHardwareAccelerated && length >= Vector256<float>.Count)
        {
            int step = Vector256<float>.Count;
            int limit = length - step;
            while (i <= limit)
            {
                var va = Vector256.LoadUnsafe(ref rA, (nuint)i);
                var vb = Vector256.LoadUnsafe(ref rB, (nuint)i);
                (va + vb).StoreUnsafe(ref rD, (nuint)i);
                i += step;
            }
        }

        for (; i < length; i++) dest[i] = a[i] + b[i];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    private static void VectorFmaSimd(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> dest, float scalar)
    {
        int length = a.Length;
        int i = 0;
        ref float rA = ref MemoryMarshal.GetReference(a);
        ref float rB = ref MemoryMarshal.GetReference(b);
        ref float rD = ref MemoryMarshal.GetReference(dest);

        if (Vector512.IsHardwareAccelerated && length >= Vector512<float>.Count)
        {
            var vScalar = Vector512.Create(scalar);
            int step = Vector512<float>.Count;
            int limit = length - step;
            while (i <= limit)
            {
                var va = Vector512.LoadUnsafe(ref rA, (nuint)i);
                var vb = Vector512.LoadUnsafe(ref rB, (nuint)i);
                Vector512.FusedMultiplyAdd(va, vScalar, vb).StoreUnsafe(ref rD, (nuint)i);
                i += step;
            }
        }
        else if (Vector256.IsHardwareAccelerated && length >= Vector256<float>.Count)
        {
            var vScalar = Vector256.Create(scalar);
            int step = Vector256<float>.Count;
            int limit = length - step;
            while (i <= limit)
            {
                var va = Vector256.LoadUnsafe(ref rA, (nuint)i);
                var vb = Vector256.LoadUnsafe(ref rB, (nuint)i);
                Vector256.FusedMultiplyAdd(va, vScalar, vb).StoreUnsafe(ref rD, (nuint)i);
                i += step;
            }
        }

        for (; i < length; i++) dest[i] = a[i] * scalar + b[i];
    }

    #endregion

    private sealed class DualGpuKMeansSession : IGpuKMeansSession
    {
        private readonly IGpuKMeansSession _nvSession;
        private readonly IGpuKMeansSession _amdSession;
        private readonly int _split, _n, _k, _d;

        public DualGpuKMeansSession(ReadOnlySpan<float> samples, int n, int k, int d)
        {
            _n = n; _k = k; _d = d;
            _split = Math.Clamp((n * 3) / 4, 1, Math.Max(1, n - 1));
            _nvSession = CudaMlBackend.Instance.CreateKMeansSession(samples.Slice(0, _split * d), _split, k, d);
            _amdSession = HipMlBackend.Instance.CreateKMeansSession(samples.Slice(_split * d, (n - _split) * d), n - _split, k, d);
        }

        public void Assign(ReadOnlySpan<float> centroids, Span<int> assignments)
        {
            fixed (float* pC = centroids)
            fixed (int* pA = assignments)
            {
                nint aC = (nint)pC, aA = (nint)pA;
                Exception? e1 = null, e2 = null;
                Parallel.Invoke(
                    () => { try { _nvSession.Assign(new ReadOnlySpan<float>((float*)aC, _k * _d), new Span<int>((int*)aA, _split)); } catch (Exception ex) { e1 = ex; } },
                    () => { try { _amdSession.Assign(new ReadOnlySpan<float>((float*)aC, _k * _d), new Span<int>((int*)aA + _split, _n - _split)); } catch (Exception ex) { e2 = ex; } });
                if (e1 != null) throw e1;
                if (e2 != null) throw e2;
            }
        }

        public void Reduce(ReadOnlySpan<int> assignments, Span<float> centroidSums, Span<int> clusterCounts)
        {
            float[] s1 = new float[_k * _d];
            float[] s2 = new float[_k * _d];
            int[] c1 = new int[_k];
            int[] c2 = new int[_k];

            fixed (int* pA = assignments)
            {
                nint aA = (nint)pA;
                Exception? e1 = null, e2 = null;
                Parallel.Invoke(
                    () => { try { _nvSession.Reduce(new ReadOnlySpan<int>((int*)aA, _split), s1, c1); } catch (Exception ex) { e1 = ex; } },
                    () => { try { _amdSession.Reduce(new ReadOnlySpan<int>((int*)aA + _split, _n - _split), s2, c2); } catch (Exception ex) { e2 = ex; } });
                if (e1 != null) throw e1;
                if (e2 != null) throw e2;
            }

            for (int i = 0; i < _k * _d; i++) centroidSums[i] = s1[i] + s2[i];
            for (int i = 0; i < _k; i++) clusterCounts[i] = c1[i] + c2[i];
        }

        public void Dispose()
        {
            _nvSession.Dispose();
            _amdSession.Dispose();
        }
    }
}

/// <summary>
/// Thread-safe per-stream device execution context for NVIDIA CUDA ML offload.
/// </summary>
public sealed class GpuMlStreamContext : IDisposable
{
    public IntPtr Stream { get; }
    public IntPtr DeviceSamples { get; private set; }
    public IntPtr DeviceCentroids { get; private set; }
    public IntPtr DeviceAssignments { get; private set; }

    public nuint CapSamples { get; private set; }
    public nuint CapCentroids { get; private set; }
    public nuint CapAssignments { get; private set; }

    private bool _disposed;

    public GpuMlStreamContext()
    {
        if (GpuMlAccelerator.IsNvidiaAvailable && GpuMlAccelerator.ContextHandle != IntPtr.Zero)
        {
            if (CuDriver.CtxSetCurrent(GpuMlAccelerator.ContextHandle) == 0 &&
                CuDriver.StreamCreate(out IntPtr stream, CuDriver.CU_STREAM_NON_BLOCKING) == 0)
            {
                Stream = stream;
            }
        }
    }

    public void EnsureCapacity(nuint bytesSamples, nuint bytesCentroids, nuint bytesAssignments)
    {
        if (!GpuMlAccelerator.IsNvidiaAvailable || GpuMlAccelerator.ContextHandle == IntPtr.Zero)
            return;
        if (CuDriver.CtxSetCurrent(GpuMlAccelerator.ContextHandle) != 0)
            return;

        if (bytesSamples > CapSamples)
        {
            if (DeviceSamples != IntPtr.Zero) { CuDriver.MemFree(DeviceSamples); DeviceSamples = IntPtr.Zero; CapSamples = 0; }
            if (CuDriver.MemAlloc(out IntPtr dS, bytesSamples) == 0) { DeviceSamples = dS; CapSamples = bytesSamples; }
        }
        if (bytesCentroids > CapCentroids)
        {
            if (DeviceCentroids != IntPtr.Zero) { CuDriver.MemFree(DeviceCentroids); DeviceCentroids = IntPtr.Zero; CapCentroids = 0; }
            if (CuDriver.MemAlloc(out IntPtr dC, bytesCentroids) == 0) { DeviceCentroids = dC; CapCentroids = bytesCentroids; }
        }
        if (bytesAssignments > CapAssignments)
        {
            if (DeviceAssignments != IntPtr.Zero) { CuDriver.MemFree(DeviceAssignments); DeviceAssignments = IntPtr.Zero; CapAssignments = 0; }
            if (CuDriver.MemAlloc(out IntPtr dA, bytesAssignments) == 0) { DeviceAssignments = dA; CapAssignments = bytesAssignments; }
        }
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            if (GpuMlAccelerator.IsNvidiaAvailable && GpuMlAccelerator.ContextHandle != IntPtr.Zero &&
                CuDriver.CtxSetCurrent(GpuMlAccelerator.ContextHandle) == 0)
            {
                if (DeviceSamples != IntPtr.Zero) { CuDriver.MemFree(DeviceSamples); DeviceSamples = IntPtr.Zero; }
                if (DeviceCentroids != IntPtr.Zero) { CuDriver.MemFree(DeviceCentroids); DeviceCentroids = IntPtr.Zero; }
                if (DeviceAssignments != IntPtr.Zero) { CuDriver.MemFree(DeviceAssignments); DeviceAssignments = IntPtr.Zero; }
                if (Stream != IntPtr.Zero) CuDriver.StreamDestroy(Stream);
            }
        }
    }
}
