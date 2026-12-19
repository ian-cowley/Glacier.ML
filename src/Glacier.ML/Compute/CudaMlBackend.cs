using System;
using System.IO;
using System.Runtime.CompilerServices;
using System.Text;
using System.Threading;
using Glacier.Gpu.Compilation;
using Glacier.Gpu.Drivers;
using Glacier.ML.Core;

namespace Glacier.ML.Compute;

internal sealed unsafe class CudaMlBackend : IMlGpuBackend
{
    private const string EmbeddedPtxSuffix = "glacier_ml_kernels.ptx";
    internal static readonly CudaMlBackend Instance = new();

    private readonly Lock _initLock = new();
    private volatile bool _initialized;
    private volatile bool _available;
    private string? _initError;

    private IntPtr _ctx;
    private IntPtr _module;
    private IntPtr _fnVectorAdd;
    private IntPtr _fnVectorFma;
    private IntPtr _fnKMeansAssign;
    private IntPtr _fnKMeansReduce;
    private IntPtr _fnGbdtHist;
    private IntPtr _fnKnnDistSq;
    private IntPtr _fnTreeShapLeaf;

    private string _deviceName = "Unavailable";
    private int _smCount;

    // Test-only fault injection flag for honest negative testing (never masks CPU fallback)
    internal bool SimulateUnavailable { get; set; }

    private CudaMlBackend()
    {
        AppDomain.CurrentDomain.ProcessExit += static (_, _) => Instance.DisposeContext();
    }

    public GpuTarget Kind => GpuTarget.Nvidia;
    public bool IsAvailable => !SimulateUnavailable && EnsureInitialized();
    public string DeviceName => IsAvailable ? _deviceName : "Unavailable";
    public int WarpSize => 32;
    public int MultiprocessorCount => IsAvailable ? _smCount : 0;
    internal IntPtr ContextHandle => IsAvailable ? _ctx : IntPtr.Zero;

    private bool EnsureInitialized()
    {
        if (_initialized) return _available;
        lock (_initLock)
        {
            if (_initialized) return _available;
            try
            {
                if (!CuDriver.IsAvailable())
                {
                    _initError = "NVIDIA CUDA driver (nvcuda.dll / libcuda.so.1) is not available.";
                    _available = false;
                    return false;
                }

                if (CuDriver.Init(0) != 0 || CuDriver.DeviceGetCount(out int count) != 0 || count <= 0)
                {
                    _initError = "No CUDA-capable NVIDIA GPU devices found.";
                    _available = false;
                    return false;
                }

                if (CuDriver.DeviceGet(out int dev, 0) != 0)
                {
                    _initError = "cuDeviceGet(0) failed.";
                    _available = false;
                    return false;
                }

                _deviceName = CuDriver.GetDeviceName(dev);
                _smCount = Math.Max(1, CuDriver.GetMultiprocessorCount(dev));
                string arch = CuDriver.GetComputeCapability(dev);

                if (CuDriver.CtxCreate(out _ctx, 0, dev) != 0 || _ctx == IntPtr.Zero)
                {
                    _initError = "cuCtxCreate failed.";
                    _available = false;
                    return false;
                }

                string ptx = LoadEmbeddedPtx();
                ptx = KernelCompiler.NormalizePtxDirectives(ptx, arch);
                byte[] ptxBytes = Encoding.UTF8.GetBytes(ptx + "\0");

                if (CuDriver.ModuleLoadData(out _module, ptxBytes) != 0 || _module == IntPtr.Zero)
                {
                    _initError = $"cuModuleLoadData failed for architecture {arch}.";
                    DisposeContext();
                    _available = false;
                    return false;
                }

                bool ok =
                    CuDriver.ModuleGetFunction(out _fnVectorAdd, _module, "vector_add_fp32") == 0 &&
                    CuDriver.ModuleGetFunction(out _fnVectorFma, _module, "vector_fma_fp32") == 0 &&
                    CuDriver.ModuleGetFunction(out _fnKMeansAssign, _module, "kmeans_assign_fp32") == 0 &&
                    CuDriver.ModuleGetFunction(out _fnKMeansReduce, _module, "kmeans_reduce_fp32") == 0 &&
                    CuDriver.ModuleGetFunction(out _fnGbdtHist, _module, "gbdt_hist_fp32") == 0 &&
                    CuDriver.ModuleGetFunction(out _fnKnnDistSq, _module, "knn_dist_sq_fp32") == 0 &&
                    CuDriver.ModuleGetFunction(out _fnTreeShapLeaf, _module, "treeshap_leaf_fp32") == 0;

                if (!ok)
                {
                    _initError = "Failed to resolve one or more CUDA kernels from glacier_ml_kernels.ptx.";
                    DisposeContext();
                    _available = false;
                    return false;
                }

                _available = true;
                return true;
            }
            catch (Exception ex)
            {
                _initError = ex.Message;
                DisposeContext();
                _available = false;
                return false;
            }
            finally
            {
                _initialized = true;
            }
        }
    }

    internal void EnsureReadyOrThrow()
    {
        if (SimulateUnavailable)
            throw new PlatformNotSupportedException("NVIDIA CUDA backend is simulated unavailable for testing.");
        if (!EnsureInitialized())
            throw new PlatformNotSupportedException(_initError ?? "NVIDIA CUDA backend failed to initialize.");
        Check(CuDriver.CtxSetCurrent(_ctx), "cuCtxSetCurrent");
    }

    private static string LoadEmbeddedPtx()
    {
        var asm = typeof(CudaMlBackend).Assembly;
        foreach (string resName in asm.GetManifestResourceNames())
        {
            if (resName.EndsWith(EmbeddedPtxSuffix, StringComparison.OrdinalIgnoreCase))
            {
                using Stream? stream = asm.GetManifestResourceStream(resName);
                if (stream is null) break;
                using var reader = new StreamReader(stream, Encoding.UTF8);
                return reader.ReadToEnd();
            }
        }

        string diskPath = Path.Combine(AppContext.BaseDirectory, "Kernels", "glacier_ml_kernels.ptx");
        if (File.Exists(diskPath))
            return File.ReadAllText(diskPath, Encoding.UTF8);

        throw new FileNotFoundException("Embedded CUDA PTX kernel resource 'glacier_ml_kernels.ptx' not found.");
    }

    private void DisposeContext()
    {
        if (_module != IntPtr.Zero)
        {
            CuDriver.ModuleUnload(_module);
            _module = IntPtr.Zero;
        }
        if (_ctx != IntPtr.Zero)
        {
            CuDriver.CtxDestroy(_ctx);
            _ctx = IntPtr.Zero;
        }
    }

    private static void Check(int code, string op)
    {
        if (code != 0)
            throw new InvalidOperationException($"CUDA driver call '{op}' failed with error code {code}.");
    }

    public void VectorAdd(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> destination)
    {
        EnsureReadyOrThrow();
        ulong count = (ulong)a.Length;
        if (count == 0) return;

        nuint bytes = checked((nuint)(count * sizeof(float)));
        IntPtr dA = IntPtr.Zero, dB = IntPtr.Zero, dC = IntPtr.Zero, stream = IntPtr.Zero;
        try
        {
            Check(CuDriver.MemAlloc(out dA, bytes), "cuMemAlloc(A)");
            Check(CuDriver.MemAlloc(out dB, bytes), "cuMemAlloc(B)");
            Check(CuDriver.MemAlloc(out dC, bytes), "cuMemAlloc(C)");
            Check(CuDriver.StreamCreate(out stream, CuDriver.CU_STREAM_NON_BLOCKING), "cuStreamCreate");

            fixed (float* pA = a)
            fixed (float* pB = b)
            fixed (float* pC = destination)
            {
                Check(CuDriver.MemcpyHtoDAsync(dA, (IntPtr)pA, bytes, stream), "cuMemcpyHtoDAsync(A)");
                Check(CuDriver.MemcpyHtoDAsync(dB, (IntPtr)pB, bytes, stream), "cuMemcpyHtoDAsync(B)");

                void** pParams = stackalloc void*[4];
                pParams[0] = &dA;
                pParams[1] = &dB;
                pParams[2] = &dC;
                pParams[3] = &count;

                uint block = 256;
                uint grid = (uint)((count + block - 1) / block);
                Check(CuDriver.LaunchKernel(_fnVectorAdd, grid, 1, 1, block, 1, 1, 0, stream, (IntPtr)pParams, IntPtr.Zero), "cuLaunchKernel(vector_add_fp32)");
                Check(CuDriver.MemcpyDtoHAsync((IntPtr)pC, dC, bytes, stream), "cuMemcpyDtoHAsync(C)");
                Check(CuDriver.StreamSynchronize(stream), "cuStreamSynchronize");
            }
        }
        finally
        {
            if (stream != IntPtr.Zero) CuDriver.StreamDestroy(stream);
            if (dA != IntPtr.Zero) CuDriver.MemFree(dA);
            if (dB != IntPtr.Zero) CuDriver.MemFree(dB);
            if (dC != IntPtr.Zero) CuDriver.MemFree(dC);
        }
    }

    public void VectorFma(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> destination, float scalar)
    {
        EnsureReadyOrThrow();
        ulong count = (ulong)a.Length;
        if (count == 0) return;

        nuint bytes = checked((nuint)(count * sizeof(float)));
        IntPtr dA = IntPtr.Zero, dB = IntPtr.Zero, dC = IntPtr.Zero, stream = IntPtr.Zero;
        try
        {
            Check(CuDriver.MemAlloc(out dA, bytes), "cuMemAlloc(A)");
            Check(CuDriver.MemAlloc(out dB, bytes), "cuMemAlloc(B)");
            Check(CuDriver.MemAlloc(out dC, bytes), "cuMemAlloc(C)");
            Check(CuDriver.StreamCreate(out stream, CuDriver.CU_STREAM_NON_BLOCKING), "cuStreamCreate");

            fixed (float* pA = a)
            fixed (float* pB = b)
            fixed (float* pC = destination)
            {
                Check(CuDriver.MemcpyHtoDAsync(dA, (IntPtr)pA, bytes, stream), "cuMemcpyHtoDAsync(A)");
                Check(CuDriver.MemcpyHtoDAsync(dB, (IntPtr)pB, bytes, stream), "cuMemcpyHtoDAsync(B)");

                void** pParams = stackalloc void*[5];
                pParams[0] = &dA;
                pParams[1] = &dB;
                pParams[2] = &dC;
                pParams[3] = &scalar;
                pParams[4] = &count;

                uint block = 256;
                uint grid = (uint)((count + block - 1) / block);
                Check(CuDriver.LaunchKernel(_fnVectorFma, grid, 1, 1, block, 1, 1, 0, stream, (IntPtr)pParams, IntPtr.Zero), "cuLaunchKernel(vector_fma_fp32)");
                Check(CuDriver.MemcpyDtoHAsync((IntPtr)pC, dC, bytes, stream), "cuMemcpyDtoHAsync(C)");
                Check(CuDriver.StreamSynchronize(stream), "cuStreamSynchronize");
            }
        }
        finally
        {
            if (stream != IntPtr.Zero) CuDriver.StreamDestroy(stream);
            if (dA != IntPtr.Zero) CuDriver.MemFree(dA);
            if (dB != IntPtr.Zero) CuDriver.MemFree(dB);
            if (dC != IntPtr.Zero) CuDriver.MemFree(dC);
        }
    }

    public void KMeansAssign(ReadOnlySpan<float> samples, ReadOnlySpan<float> centroids, Span<int> assignments, int n, int k, int d)
    {
        EnsureReadyOrThrow();
        if (n <= 0 || k <= 0 || d <= 0) return;

        ulong n64 = (ulong)n;
        uint k32 = (uint)k;
        uint d32 = (uint)d;
        nuint bytesS = checked((nuint)((long)n * d * sizeof(float)));
        nuint bytesC = checked((nuint)((long)k * d * sizeof(float)));
        nuint bytesA = checked((nuint)((long)n * sizeof(int)));

        IntPtr dS = IntPtr.Zero, dC = IntPtr.Zero, dA = IntPtr.Zero, stream = IntPtr.Zero;
        try
        {
            Check(CuDriver.MemAlloc(out dS, bytesS), "cuMemAlloc(samples)");
            Check(CuDriver.MemAlloc(out dC, bytesC), "cuMemAlloc(centroids)");
            Check(CuDriver.MemAlloc(out dA, bytesA), "cuMemAlloc(assignments)");
            Check(CuDriver.StreamCreate(out stream, CuDriver.CU_STREAM_NON_BLOCKING), "cuStreamCreate");

            fixed (float* pS = samples)
            fixed (float* pC = centroids)
            fixed (int* pA = assignments)
            {
                Check(CuDriver.MemcpyHtoDAsync(dS, (IntPtr)pS, bytesS, stream), "cuMemcpyHtoDAsync(samples)");
                Check(CuDriver.MemcpyHtoDAsync(dC, (IntPtr)pC, bytesC, stream), "cuMemcpyHtoDAsync(centroids)");

                void** pParams = stackalloc void*[6];
                pParams[0] = &dS;
                pParams[1] = &dC;
                pParams[2] = &dA;
                pParams[3] = &n64;
                pParams[4] = &k32;
                pParams[5] = &d32;

                uint block = 256;
                uint grid = (uint)(((ulong)n + block - 1) / block);
                Check(CuDriver.LaunchKernel(_fnKMeansAssign, grid, 1, 1, block, 1, 1, 0, stream, (IntPtr)pParams, IntPtr.Zero), "cuLaunchKernel(kmeans_assign_fp32)");
                Check(CuDriver.MemcpyDtoHAsync((IntPtr)pA, dA, bytesA, stream), "cuMemcpyDtoHAsync(assignments)");
                Check(CuDriver.StreamSynchronize(stream), "cuStreamSynchronize");
            }
        }
        finally
        {
            if (stream != IntPtr.Zero) CuDriver.StreamDestroy(stream);
            if (dS != IntPtr.Zero) CuDriver.MemFree(dS);
            if (dC != IntPtr.Zero) CuDriver.MemFree(dC);
            if (dA != IntPtr.Zero) CuDriver.MemFree(dA);
        }
    }

    public IGpuKMeansSession CreateKMeansSession(ReadOnlySpan<float> samples, int n, int k, int d)
    {
        EnsureReadyOrThrow();
        return new CudaKMeansSession(this, samples, n, k, d);
    }

    public IGpuGbdtSession CreateGbdtSession(byte[][] trBins, int nRows, int nFeat)
    {
        EnsureReadyOrThrow();
        return new CudaGbdtSession(this, trBins, nRows, nFeat);
    }

    public void ComputeTreeShapLeaf(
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
        EnsureReadyOrThrow();
        if (nRows <= 0 || nLeaves <= 0 || condFeat.Length == 0) return;

        nuint bytesSamples = checked((nuint)((long)nRows * nCols * sizeof(float)));
        nuint bytesLeavesI = checked((nuint)(nLeaves * sizeof(int)));
        nuint bytesLeavesF = checked((nuint)(nLeaves * sizeof(float)));
        int nCond = condFeat.Length;
        nuint bytesCondI = checked((nuint)(nCond * sizeof(int)));
        nuint bytesCondF = checked((nuint)(nCond * sizeof(float)));
        nuint bytesCondB = checked((nuint)nCond);
        nuint bytesWeights = checked((nuint)(shapWeights.Length * sizeof(float)));
        nuint bytesOut = checked((nuint)((long)nRows * nCols * sizeof(float)));

        IntPtr dSamples = 0, dStart = 0, dLen = 0, dLeafVal = 0;
        IntPtr dFeat = 0, dMin = 0, dMax = 0, dNan = 0, dQ = 0, dWeights = 0, dOut = 0;
        IntPtr stream = 0;

        try
        {
            Check(CuDriver.StreamCreate(out stream, CuDriver.CU_STREAM_NON_BLOCKING), "cuStreamCreate");
            Check(CuDriver.MemAlloc(out dSamples, bytesSamples), "cuMemAlloc");
            Check(CuDriver.MemAlloc(out dStart, bytesLeavesI), "cuMemAlloc");
            Check(CuDriver.MemAlloc(out dLen, bytesLeavesI), "cuMemAlloc");
            Check(CuDriver.MemAlloc(out dLeafVal, bytesLeavesF), "cuMemAlloc");
            Check(CuDriver.MemAlloc(out dFeat, bytesCondI), "cuMemAlloc");
            Check(CuDriver.MemAlloc(out dMin, bytesCondF), "cuMemAlloc");
            Check(CuDriver.MemAlloc(out dMax, bytesCondF), "cuMemAlloc");
            Check(CuDriver.MemAlloc(out dNan, bytesCondB), "cuMemAlloc");
            Check(CuDriver.MemAlloc(out dQ, bytesCondF), "cuMemAlloc");
            Check(CuDriver.MemAlloc(out dWeights, bytesWeights), "cuMemAlloc");
            Check(CuDriver.MemAlloc(out dOut, bytesOut), "cuMemAlloc");
            Check(CuDriver.MemsetD8Async(dOut, 0, bytesOut, stream), "cuMemsetD8Async");

            fixed (float* pSamples = samples)
            fixed (int* pStart = leafCondStart)
            fixed (int* pLen = leafCondLen)
            fixed (float* pLeafVal = leafValues)
            fixed (int* pFeat = condFeat)
            fixed (float* pMin = condMin)
            fixed (float* pMax = condMax)
            fixed (byte* pNan = condAllowNan)
            fixed (float* pQ = condQ)
            fixed (float* pWeights = shapWeights)
            fixed (float* pOut = outShap)
            {
                Check(CuDriver.MemcpyHtoDAsync(dSamples, (IntPtr)pSamples, bytesSamples, stream), "cuMemcpyHtoDAsync");
                Check(CuDriver.MemcpyHtoDAsync(dStart, (IntPtr)pStart, bytesLeavesI, stream), "cuMemcpyHtoDAsync");
                Check(CuDriver.MemcpyHtoDAsync(dLen, (IntPtr)pLen, bytesLeavesI, stream), "cuMemcpyHtoDAsync");
                Check(CuDriver.MemcpyHtoDAsync(dLeafVal, (IntPtr)pLeafVal, bytesLeavesF, stream), "cuMemcpyHtoDAsync");
                Check(CuDriver.MemcpyHtoDAsync(dFeat, (IntPtr)pFeat, bytesCondI, stream), "cuMemcpyHtoDAsync");
                Check(CuDriver.MemcpyHtoDAsync(dMin, (IntPtr)pMin, bytesCondF, stream), "cuMemcpyHtoDAsync");
                Check(CuDriver.MemcpyHtoDAsync(dMax, (IntPtr)pMax, bytesCondF, stream), "cuMemcpyHtoDAsync");
                Check(CuDriver.MemcpyHtoDAsync(dNan, (IntPtr)pNan, bytesCondB, stream), "cuMemcpyHtoDAsync");
                Check(CuDriver.MemcpyHtoDAsync(dQ, (IntPtr)pQ, bytesCondF, stream), "cuMemcpyHtoDAsync");
                Check(CuDriver.MemcpyHtoDAsync(dWeights, (IntPtr)pWeights, bytesWeights, stream), "cuMemcpyHtoDAsync");

                uint r32 = (uint)nRows, c32 = (uint)nCols, l32 = (uint)nLeaves;
                void** pParams = stackalloc void*[14];
                pParams[0] = &dSamples;
                pParams[1] = &r32;
                pParams[2] = &c32;
                pParams[3] = &l32;
                pParams[4] = &dStart;
                pParams[5] = &dLen;
                pParams[6] = &dLeafVal;
                pParams[7] = &dFeat;
                pParams[8] = &dMin;
                pParams[9] = &dMax;
                pParams[10] = &dNan;
                pParams[11] = &dQ;
                pParams[12] = &dWeights;
                pParams[13] = &dOut;

                ulong totalWork = (ulong)nRows * (ulong)nLeaves;
                uint block = 256;
                uint grid = (uint)((totalWork + block - 1) / block);
                Check(CuDriver.LaunchKernel(_fnTreeShapLeaf, grid, 1, 1, block, 1, 1, 0, stream, (IntPtr)pParams, IntPtr.Zero), "cuLaunchKernel(treeshap_leaf_fp32)");
                Check(CuDriver.MemcpyDtoHAsync((IntPtr)pOut, dOut, bytesOut, stream), "cuMemcpyDtoHAsync");
                Check(CuDriver.StreamSynchronize(stream), "cuStreamSynchronize");
            }
        }
        finally
        {
            if (stream != 0) CuDriver.StreamDestroy(stream);
            if (dSamples != 0) CuDriver.MemFree(dSamples);
            if (dStart != 0) CuDriver.MemFree(dStart);
            if (dLen != 0) CuDriver.MemFree(dLen);
            if (dLeafVal != 0) CuDriver.MemFree(dLeafVal);
            if (dFeat != 0) CuDriver.MemFree(dFeat);
            if (dMin != 0) CuDriver.MemFree(dMin);
            if (dMax != 0) CuDriver.MemFree(dMax);
            if (dNan != 0) CuDriver.MemFree(dNan);
            if (dQ != 0) CuDriver.MemFree(dQ);
            if (dWeights != 0) CuDriver.MemFree(dWeights);
            if (dOut != 0) CuDriver.MemFree(dOut);
        }
    }

    public void ComputeKnnDistSq(
        ReadOnlySpan<float> queries,
        ReadOnlySpan<float> corpus,
        Span<float> outDistSq,
        int nQueries,
        int nCorpus,
        int d,
        int queryOffset)
    {
        EnsureReadyOrThrow();
        if (nQueries <= 0 || nCorpus <= 0 || d <= 0) return;

        nuint bytesQ = checked((nuint)((long)(queryOffset + nQueries) * d * sizeof(float)));
        nuint bytesC = checked((nuint)((long)nCorpus * d * sizeof(float)));
        nuint bytesOut = checked((nuint)((long)nQueries * nCorpus * sizeof(float)));

        IntPtr dQ = 0, dC = 0, dOut = 0, stream = 0;
        try
        {
            Check(CuDriver.StreamCreate(out stream, CuDriver.CU_STREAM_NON_BLOCKING), "cuStreamCreate");
            Check(CuDriver.MemAlloc(out dQ, bytesQ), "cuMemAlloc");
            Check(CuDriver.MemAlloc(out dC, bytesC), "cuMemAlloc");
            Check(CuDriver.MemAlloc(out dOut, bytesOut), "cuMemAlloc");

            fixed (float* pQ = queries)
            fixed (float* pC = corpus)
            fixed (float* pOut = outDistSq)
            {
                Check(CuDriver.MemcpyHtoDAsync(dQ, (IntPtr)pQ, bytesQ, stream), "cuMemcpyHtoDAsync");
                Check(CuDriver.MemcpyHtoDAsync(dC, (IntPtr)pC, bytesC, stream), "cuMemcpyHtoDAsync");

                uint q32 = (uint)nQueries, c32 = (uint)nCorpus, d32 = (uint)d, off32 = (uint)queryOffset;
                void** pParams = stackalloc void*[7];
                pParams[0] = &dQ;
                pParams[1] = &dC;
                pParams[2] = &dOut;
                pParams[3] = &q32;
                pParams[4] = &c32;
                pParams[5] = &d32;
                pParams[6] = &off32;

                uint gridX = (c32 + 15u) / 16u;
                uint gridY = (q32 + 15u) / 16u;
                Check(CuDriver.LaunchKernel(_fnKnnDistSq, gridX, gridY, 1, 16, 16, 1, 0, stream, (IntPtr)pParams, IntPtr.Zero), "cuLaunchKernel(knn_dist_sq_fp32)");
                Check(CuDriver.MemcpyDtoHAsync((IntPtr)pOut, dOut, bytesOut, stream), "cuMemcpyDtoHAsync");
                Check(CuDriver.StreamSynchronize(stream), "cuStreamSynchronize");
            }
        }
        finally
        {
            if (stream != 0) CuDriver.StreamDestroy(stream);
            if (dQ != 0) CuDriver.MemFree(dQ);
            if (dC != 0) CuDriver.MemFree(dC);
            if (dOut != 0) CuDriver.MemFree(dOut);
        }
    }

    private sealed class CudaKMeansSession : IGpuKMeansSession
    {
        private readonly CudaMlBackend _backend;
        private readonly int _n, _k, _d;
        private readonly IntPtr _stream;
        private readonly IntPtr _dSamples, _dCentroids, _dAssignments, _dSums, _dCounts;
        private bool _disposed;

        public CudaKMeansSession(CudaMlBackend backend, ReadOnlySpan<float> samples, int n, int k, int d)
        {
            _backend = backend;
            _n = n;
            _k = k;
            _d = d;
            nuint bytesS = checked((nuint)((long)n * d * sizeof(float)));
            nuint bytesC = checked((nuint)((long)k * d * sizeof(float)));
            nuint bytesA = checked((nuint)((long)n * sizeof(int)));
            nuint bytesCnt = checked((nuint)((long)k * sizeof(int)));

            try
            {
                Check(CuDriver.StreamCreate(out _stream, CuDriver.CU_STREAM_NON_BLOCKING), "cuStreamCreate");
                Check(CuDriver.MemAlloc(out _dSamples, bytesS), "cuMemAlloc(samples)");
                Check(CuDriver.MemAlloc(out _dCentroids, bytesC), "cuMemAlloc(centroids)");
                Check(CuDriver.MemAlloc(out _dAssignments, bytesA), "cuMemAlloc(assignments)");
                Check(CuDriver.MemAlloc(out _dSums, bytesC), "cuMemAlloc(sums)");
                Check(CuDriver.MemAlloc(out _dCounts, bytesCnt), "cuMemAlloc(counts)");

                fixed (float* pS = samples)
                {
                    Check(CuDriver.MemcpyHtoDAsync(_dSamples, (IntPtr)pS, bytesS, _stream), "cuMemcpyHtoDAsync(samples)");
                    Check(CuDriver.StreamSynchronize(_stream), "cuStreamSynchronize");
                }
            }
            catch
            {
                Dispose();
                throw;
            }
        }

        public void Assign(ReadOnlySpan<float> centroids, Span<int> assignments)
        {
            _backend.EnsureReadyOrThrow();
            nuint bytesC = checked((nuint)((long)_k * _d * sizeof(float)));
            nuint bytesA = checked((nuint)((long)_n * sizeof(int)));
            fixed (float* pC = centroids)
            fixed (int* pA = assignments)
            {
                Check(CuDriver.MemcpyHtoDAsync(_dCentroids, (IntPtr)pC, bytesC, _stream), "cuMemcpyHtoDAsync");
                ulong n64 = (ulong)_n;
                uint k32 = (uint)_k, d32 = (uint)_d;
                IntPtr dS = _dSamples, dC = _dCentroids, dA = _dAssignments;
                void** pParams = stackalloc void*[6];
                pParams[0] = &dS;
                pParams[1] = &dC;
                pParams[2] = &dA;
                pParams[3] = &n64;
                pParams[4] = &k32;
                pParams[5] = &d32;

                uint block = 256;
                uint grid = (uint)(((ulong)_n + block - 1) / block);
                Check(CuDriver.LaunchKernel(_backend._fnKMeansAssign, grid, 1, 1, block, 1, 1, 0, _stream, (IntPtr)pParams, IntPtr.Zero), "cuLaunchKernel(kmeans_assign_fp32)");
                Check(CuDriver.MemcpyDtoHAsync((IntPtr)pA, _dAssignments, bytesA, _stream), "cuMemcpyDtoHAsync");
                Check(CuDriver.StreamSynchronize(_stream), "cuStreamSynchronize");
            }
        }

        public void Reduce(ReadOnlySpan<int> assignments, Span<float> centroidSums, Span<int> clusterCounts)
        {
            _backend.EnsureReadyOrThrow();
            if (assignments.Length < _n)
                throw new ArgumentException($"Assignments span ({assignments.Length}) is smaller than sample count ({_n}).", nameof(assignments));
            if (centroidSums.Length < (long)_k * _d)
                throw new ArgumentException($"Centroid sums span ({centroidSums.Length}) is smaller than {(long)_k * _d}.", nameof(centroidSums));
            if (clusterCounts.Length < _k)
                throw new ArgumentException($"Cluster counts span ({clusterCounts.Length}) is smaller than {_k}.", nameof(clusterCounts));

            nuint bytesA = checked((nuint)((long)_n * sizeof(int)));
            nuint bytesC = checked((nuint)((long)_k * _d * sizeof(float)));
            nuint bytesCnt = checked((nuint)((long)_k * sizeof(int)));

            fixed (int* pAssign = assignments)
            {
                Check(CuDriver.MemcpyHtoDAsync(_dAssignments, (IntPtr)pAssign, bytesA, _stream), "cuMemcpyHtoDAsync(assignments)");
                Check(CuDriver.MemsetD8Async(_dSums, 0, bytesC, _stream), "cuMemsetD8Async");
                Check(CuDriver.MemsetD8Async(_dCounts, 0, bytesCnt, _stream), "cuMemsetD8Async");

                ulong n64 = (ulong)_n;
                uint k32 = (uint)_k, d32 = (uint)_d;
                IntPtr dS = _dSamples, dA = _dAssignments, dSums = _dSums, dCnt = _dCounts;
                void** pParams = stackalloc void*[7];
                pParams[0] = &dS;
                pParams[1] = &dA;
                pParams[2] = &dSums;
                pParams[3] = &dCnt;
                pParams[4] = &n64;
                pParams[5] = &k32;
                pParams[6] = &d32;

                uint block = 256;
                uint grid = (uint)Math.Clamp((_n + 255) / 256, 1, Math.Max(1, _backend._smCount * 8));
                Check(CuDriver.LaunchKernel(_backend._fnKMeansReduce, grid, 1, 1, block, 1, 1, 0, _stream, (IntPtr)pParams, IntPtr.Zero), "cuLaunchKernel(kmeans_reduce_fp32)");

                fixed (float* pSum = centroidSums)
                fixed (int* pCnt = clusterCounts)
                {
                    Check(CuDriver.MemcpyDtoHAsync((IntPtr)pSum, _dSums, bytesC, _stream), "cuMemcpyDtoHAsync");
                    Check(CuDriver.MemcpyDtoHAsync((IntPtr)pCnt, _dCounts, bytesCnt, _stream), "cuMemcpyDtoHAsync");
                    Check(CuDriver.StreamSynchronize(_stream), "cuStreamSynchronize");
                }
            }
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            if (_backend.ContextHandle != IntPtr.Zero && CuDriver.CtxSetCurrent(_backend.ContextHandle) == 0)
            {
                if (_stream != 0) CuDriver.StreamDestroy(_stream);
                if (_dSamples != 0) CuDriver.MemFree(_dSamples);
                if (_dCentroids != 0) CuDriver.MemFree(_dCentroids);
                if (_dAssignments != 0) CuDriver.MemFree(_dAssignments);
                if (_dSums != 0) CuDriver.MemFree(_dSums);
                if (_dCounts != 0) CuDriver.MemFree(_dCounts);
            }
        }
    }

    private sealed class CudaGbdtSession : IGpuGbdtSession
    {
        private readonly CudaMlBackend _backend;
        private readonly int _nRows, _nFeat;
        private readonly IntPtr _stream;
        private readonly IntPtr[] _dBins;
        private readonly IntPtr _dGrad, _dHess, _dOrder, _dOutG, _dOutH, _dOutC;
        private bool _disposed;

        public CudaGbdtSession(CudaMlBackend backend, byte[][] trBins, int nRows, int nFeat)
        {
            _backend = backend;
            _nRows = nRows;
            _nFeat = nFeat;
            _dBins = new IntPtr[nFeat];

            try
            {
                Check(CuDriver.StreamCreate(out _stream, CuDriver.CU_STREAM_NON_BLOCKING), "cuStreamCreate");
                nuint colBytes = checked((nuint)nRows);
                for (int f = 0; f < nFeat; f++)
                {
                    Check(CuDriver.MemAlloc(out _dBins[f], colBytes), "cuMemAlloc(bins)");
                    fixed (byte* pB = trBins[f])
                    {
                        Check(CuDriver.MemcpyHtoDAsync(_dBins[f], (IntPtr)pB, colBytes, _stream), "cuMemcpyHtoDAsync(bins)");
                        Check(CuDriver.StreamSynchronize(_stream), "cuStreamSynchronize(bins)");
                    }
                }

                nuint fBytes = checked((nuint)(nRows * sizeof(float)));
                nuint iBytes = checked((nuint)(nRows * sizeof(int)));
                Check(CuDriver.MemAlloc(out _dGrad, fBytes), "cuMemAlloc(grad)");
                Check(CuDriver.MemAlloc(out _dHess, fBytes), "cuMemAlloc(hess)");
                Check(CuDriver.MemAlloc(out _dOrder, iBytes), "cuMemAlloc(order)");
                Check(CuDriver.MemAlloc(out _dOutG, 256 * sizeof(float)), "cuMemAlloc(outG)");
                Check(CuDriver.MemAlloc(out _dOutH, 256 * sizeof(float)), "cuMemAlloc(outH)");
                Check(CuDriver.MemAlloc(out _dOutC, 256 * sizeof(int)), "cuMemAlloc(outC)");
                Check(CuDriver.StreamSynchronize(_stream), "cuStreamSynchronize");
            }
            catch
            {
                Dispose();
                throw;
            }
        }

        public void UploadIterationState(ReadOnlySpan<float> grad, ReadOnlySpan<float> hess, ReadOnlySpan<int> sampleOrder)
        {
            _backend.EnsureReadyOrThrow();
            nuint fBytes = checked((nuint)(_nRows * sizeof(float)));
            nuint iBytes = checked((nuint)(sampleOrder.Length * sizeof(int)));
            fixed (float* pG = grad)
            fixed (float* pH = hess)
            fixed (int* pO = sampleOrder)
            {
                Check(CuDriver.MemcpyHtoDAsync(_dGrad, (IntPtr)pG, fBytes, _stream), "cuMemcpyHtoDAsync(grad)");
                Check(CuDriver.MemcpyHtoDAsync(_dHess, (IntPtr)pH, fBytes, _stream), "cuMemcpyHtoDAsync(hess)");
                Check(CuDriver.MemcpyHtoDAsync(_dOrder, (IntPtr)pO, iBytes, _stream), "cuMemcpyHtoDAsync(order)");
            }
            Check(CuDriver.StreamSynchronize(_stream), "cuStreamSynchronize");
        }

        public void BuildHistogram(int featureIndex, int offset, int count, Span<float> outBinG, Span<float> outBinH, Span<int> outBinC)
        {
            _backend.EnsureReadyOrThrow();
            Check(CuDriver.MemsetD8Async(_dOutG, 0, 256 * sizeof(float), _stream), "cuMemsetD8Async");
            Check(CuDriver.MemsetD8Async(_dOutH, 0, 256 * sizeof(float), _stream), "cuMemsetD8Async");
            Check(CuDriver.MemsetD8Async(_dOutC, 0, 256 * sizeof(int), _stream), "cuMemsetD8Async");

            uint off32 = (uint)offset, cnt32 = (uint)count;
            IntPtr dB = _dBins[featureIndex], dG = _dGrad, dH = _dHess, dO = _dOrder, dOG = _dOutG, dOH = _dOutH, dOC = _dOutC;
            void** pParams = stackalloc void*[9];
            pParams[0] = &dB;
            pParams[1] = &dG;
            pParams[2] = &dH;
            pParams[3] = &dO;
            pParams[4] = &off32;
            pParams[5] = &cnt32;
            pParams[6] = &dOG;
            pParams[7] = &dOH;
            pParams[8] = &dOC;

            uint block = 256;
            uint grid = (uint)Math.Clamp((count + 255) / 256, 1, Math.Max(1, _backend._smCount * 8));
            Check(CuDriver.LaunchKernel(_backend._fnGbdtHist, grid, 1, 1, block, 1, 1, 0, _stream, (IntPtr)pParams, IntPtr.Zero), "cuLaunchKernel(gbdt_hist_fp32)");

            fixed (float* pOG = outBinG)
            fixed (float* pOH = outBinH)
            fixed (int* pOC = outBinC)
            {
                Check(CuDriver.MemcpyDtoHAsync((IntPtr)pOG, _dOutG, 256 * sizeof(float), _stream), "cuMemcpyDtoHAsync");
                Check(CuDriver.MemcpyDtoHAsync((IntPtr)pOH, _dOutH, 256 * sizeof(float), _stream), "cuMemcpyDtoHAsync");
                Check(CuDriver.MemcpyDtoHAsync((IntPtr)pOC, _dOutC, 256 * sizeof(int), _stream), "cuMemcpyDtoHAsync");
            }
            Check(CuDriver.StreamSynchronize(_stream), "cuStreamSynchronize");
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            if (_backend.ContextHandle != IntPtr.Zero && CuDriver.CtxSetCurrent(_backend.ContextHandle) == 0)
            {
                if (_stream != 0) CuDriver.StreamDestroy(_stream);
                for (int f = 0; f < _dBins.Length; f++)
                    if (_dBins[f] != 0) CuDriver.MemFree(_dBins[f]);
                if (_dGrad != 0) CuDriver.MemFree(_dGrad);
                if (_dHess != 0) CuDriver.MemFree(_dHess);
                if (_dOrder != 0) CuDriver.MemFree(_dOrder);
                if (_dOutG != 0) CuDriver.MemFree(_dOutG);
                if (_dOutH != 0) CuDriver.MemFree(_dOutH);
                if (_dOutC != 0) CuDriver.MemFree(_dOutC);
            }
        }
    }
}
