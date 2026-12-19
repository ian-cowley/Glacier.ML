using System;
using System.IO;
using System.Threading;
using Glacier.Gpu.Drivers;
using Glacier.Gpu.Engines;
using Glacier.ML.Core;

namespace Glacier.ML.Compute;

internal sealed unsafe class HipMlBackend : IMlGpuBackend
{
    private const string EmbeddedHsacoSuffix = "glacier_ml_kernels.hsaco";
    internal static readonly HipMlBackend Instance = new();

    private readonly Lock _initLock = new();
    private volatile bool _initialized;
    private volatile bool _available;
    private string? _initError;

    private AmdRdnaEngine? _engine;
    private IntPtr _module;
    private IntPtr _fnVectorAdd;
    private IntPtr _fnVectorFma;
    private IntPtr _fnKMeansAssign;
    private IntPtr _fnKMeansReduce;
    private IntPtr _fnGbdtHist;
    private IntPtr _fnKnnDistSq;
    private IntPtr _fnTreeShapLeaf;

    internal bool SimulateUnavailable { get; set; }

    private HipMlBackend()
    {
        AppDomain.CurrentDomain.ProcessExit += static (_, _) => Instance.DisposeEngine();
    }

    public GpuTarget Kind => GpuTarget.Amd;
    public bool IsAvailable => !SimulateUnavailable && EnsureInitialized();
    public string DeviceName => IsAvailable && _engine != null ? _engine.DeviceInfo.DeviceName : "Unavailable";
    public int WarpSize => IsAvailable && _engine != null ? _engine.DeviceInfo.WarpSize : 32;
    public int MultiprocessorCount => IsAvailable && _engine != null ? _engine.DeviceInfo.ComputeUnitsOrSms : 0;

    private bool EnsureInitialized()
    {
        if (_initialized) return _available;
        lock (_initLock)
        {
            if (_initialized) return _available;
            try
            {
                if (!HipDriver.IsAvailable())
                {
                    _initError = "AMD ROCm/HIP driver (amdhip64*.dll / libamdhip64.so) is not available.";
                    _available = false;
                    return false;
                }

                var engine = new AmdRdnaEngine();
                engine.Initialize();

                byte[] hsaco = LoadEmbeddedHsaco();
                IntPtr mod = engine.LoadModule(hsaco);

                _fnVectorAdd = engine.GetFunction(mod, "vector_add_fp32");
                _fnVectorFma = engine.GetFunction(mod, "vector_fma_fp32");
                _fnKMeansAssign = engine.GetFunction(mod, "kmeans_assign_fp32");
                _fnKMeansReduce = engine.GetFunction(mod, "kmeans_reduce_fp32");
                _fnGbdtHist = engine.GetFunction(mod, "gbdt_hist_fp32");
                _fnKnnDistSq = engine.GetFunction(mod, "knn_dist_sq_fp32");
                _fnTreeShapLeaf = engine.GetFunction(mod, "treeshap_leaf_fp32");

                _engine = engine;
                _module = mod;
                _available = true;
                return true;
            }
            catch (Exception ex)
            {
                _initError = ex.Message;
                DisposeEngine();
                _available = false;
                return false;
            }
            finally
            {
                _initialized = true;
            }
        }
    }

    internal AmdRdnaEngine EnsureReadyOrThrow()
    {
        if (SimulateUnavailable)
            throw new PlatformNotSupportedException("AMD ROCm/HIP backend is simulated unavailable for testing.");
        if (!EnsureInitialized() || _engine == null)
            throw new PlatformNotSupportedException(_initError ?? "AMD ROCm/HIP backend failed to initialize.");

        if (_engine.ContextHandle != IntPtr.Zero)
        {
            HipDriver.Check(HipDriver.CtxSetCurrent(_engine.ContextHandle), "hipCtxSetCurrent");
        }
        else
        {
            HipDriver.Check(HipDriver.SetDevice(_engine.DeviceOrdinal), "hipSetDevice");
        }
        return _engine;
    }

    private static byte[] LoadEmbeddedHsaco()
    {
        var asm = typeof(HipMlBackend).Assembly;
        foreach (string resName in asm.GetManifestResourceNames())
        {
            if (resName.EndsWith(EmbeddedHsacoSuffix, StringComparison.OrdinalIgnoreCase))
            {
                using Stream? stream = asm.GetManifestResourceStream(resName);
                if (stream is null) break;
                byte[] bytes = new byte[stream.Length];
                stream.ReadExactly(bytes);
                return bytes;
            }
        }

        string diskPath = Path.Combine(AppContext.BaseDirectory, "Kernels", "glacier_ml_kernels.hsaco");
        if (File.Exists(diskPath))
            return File.ReadAllBytes(diskPath);

        throw new FileNotFoundException("Embedded AMD HSACO kernel resource 'glacier_ml_kernels.hsaco' not found.");
    }

    private void DisposeEngine()
    {
        if (_engine != null)
        {
            try
            {
                if (_module != IntPtr.Zero)
                {
                    _engine.UnloadModule(_module);
                    _module = IntPtr.Zero;
                }
                _engine.Dispose();
            }
            catch
            {
                // Best effort on exit
            }
            _engine = null;
        }
    }

    public void VectorAdd(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> destination)
    {
        AmdRdnaEngine engine = EnsureReadyOrThrow();
        ulong count = (ulong)a.Length;
        if (count == 0) return;

        nuint bytes = checked((nuint)(count * sizeof(float)));
        IntPtr dA = 0, dB = 0, dC = 0, stream = 0;
        try
        {
            HipDriver.Check(HipDriver.Malloc(out dA, bytes), "hipMalloc(A)");
            HipDriver.Check(HipDriver.Malloc(out dB, bytes), "hipMalloc(B)");
            HipDriver.Check(HipDriver.Malloc(out dC, bytes), "hipMalloc(C)");
            HipDriver.Check(HipDriver.StreamCreateWithFlags(out stream, HipDriver.HIP_STREAM_NON_BLOCKING), "hipStreamCreateWithFlags");

            fixed (float* pA = a)
            fixed (float* pB = b)
            fixed (float* pC = destination)
            {
                HipDriver.Check(HipDriver.MemcpyHtoDAsync(dA, (IntPtr)pA, bytes, stream), "hipMemcpyHtoDAsync(A)");
                HipDriver.Check(HipDriver.MemcpyHtoDAsync(dB, (IntPtr)pB, bytes, stream), "hipMemcpyHtoDAsync(B)");

                IntPtr* kParams = stackalloc IntPtr[4];
                kParams[0] = (IntPtr)(&dA);
                kParams[1] = (IntPtr)(&dB);
                kParams[2] = (IntPtr)(&dC);
                kParams[3] = (IntPtr)(&count);

                uint block = 256;
                uint grid = (uint)((count + block - 1) / block);
                engine.LaunchKernel(_fnVectorAdd, grid, 1, 1, block, 1, 1, 0, stream, new ReadOnlySpan<IntPtr>(kParams, 4));
                HipDriver.Check(HipDriver.MemcpyDtoHAsync((IntPtr)pC, dC, bytes, stream), "hipMemcpyDtoHAsync(C)");
                HipDriver.Check(HipDriver.StreamSynchronize(stream), "hipStreamSynchronize");
            }
        }
        finally
        {
            if (stream != 0) HipDriver.StreamDestroy(stream);
            if (dA != 0) HipDriver.Free(dA);
            if (dB != 0) HipDriver.Free(dB);
            if (dC != 0) HipDriver.Free(dC);
        }
    }

    public void VectorFma(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> destination, float scalar)
    {
        AmdRdnaEngine engine = EnsureReadyOrThrow();
        ulong count = (ulong)a.Length;
        if (count == 0) return;

        nuint bytes = checked((nuint)(count * sizeof(float)));
        IntPtr dA = 0, dB = 0, dC = 0, stream = 0;
        try
        {
            HipDriver.Check(HipDriver.Malloc(out dA, bytes), "hipMalloc(A)");
            HipDriver.Check(HipDriver.Malloc(out dB, bytes), "hipMalloc(B)");
            HipDriver.Check(HipDriver.Malloc(out dC, bytes), "hipMalloc(C)");
            HipDriver.Check(HipDriver.StreamCreateWithFlags(out stream, HipDriver.HIP_STREAM_NON_BLOCKING), "hipStreamCreateWithFlags");

            fixed (float* pA = a)
            fixed (float* pB = b)
            fixed (float* pC = destination)
            {
                HipDriver.Check(HipDriver.MemcpyHtoDAsync(dA, (IntPtr)pA, bytes, stream), "hipMemcpyHtoDAsync(A)");
                HipDriver.Check(HipDriver.MemcpyHtoDAsync(dB, (IntPtr)pB, bytes, stream), "hipMemcpyHtoDAsync(B)");

                IntPtr* kParams = stackalloc IntPtr[5];
                kParams[0] = (IntPtr)(&dA);
                kParams[1] = (IntPtr)(&dB);
                kParams[2] = (IntPtr)(&dC);
                kParams[3] = (IntPtr)(&scalar);
                kParams[4] = (IntPtr)(&count);

                uint block = 256;
                uint grid = (uint)((count + block - 1) / block);
                engine.LaunchKernel(_fnVectorFma, grid, 1, 1, block, 1, 1, 0, stream, new ReadOnlySpan<IntPtr>(kParams, 5));
                HipDriver.Check(HipDriver.MemcpyDtoHAsync((IntPtr)pC, dC, bytes, stream), "hipMemcpyDtoHAsync(C)");
                HipDriver.Check(HipDriver.StreamSynchronize(stream), "hipStreamSynchronize");
            }
        }
        finally
        {
            if (stream != 0) HipDriver.StreamDestroy(stream);
            if (dA != 0) HipDriver.Free(dA);
            if (dB != 0) HipDriver.Free(dB);
            if (dC != 0) HipDriver.Free(dC);
        }
    }

    public void KMeansAssign(ReadOnlySpan<float> samples, ReadOnlySpan<float> centroids, Span<int> assignments, int n, int k, int d)
    {
        AmdRdnaEngine engine = EnsureReadyOrThrow();
        if (n <= 0 || k <= 0 || d <= 0) return;

        ulong n64 = (ulong)n;
        uint k32 = (uint)k, d32 = (uint)d;
        nuint bytesS = checked((nuint)((long)n * d * sizeof(float)));
        nuint bytesC = checked((nuint)((long)k * d * sizeof(float)));
        nuint bytesA = checked((nuint)((long)n * sizeof(int)));

        IntPtr dS = 0, dC = 0, dA = 0, stream = 0;
        try
        {
            HipDriver.Check(HipDriver.Malloc(out dS, bytesS), "hipMalloc(samples)");
            HipDriver.Check(HipDriver.Malloc(out dC, bytesC), "hipMalloc(centroids)");
            HipDriver.Check(HipDriver.Malloc(out dA, bytesA), "hipMalloc(assignments)");
            HipDriver.Check(HipDriver.StreamCreateWithFlags(out stream, HipDriver.HIP_STREAM_NON_BLOCKING), "hipStreamCreateWithFlags");

            fixed (float* pS = samples)
            fixed (float* pC = centroids)
            fixed (int* pA = assignments)
            {
                HipDriver.Check(HipDriver.MemcpyHtoDAsync(dS, (IntPtr)pS, bytesS, stream), "hipMemcpyHtoDAsync");
                HipDriver.Check(HipDriver.MemcpyHtoDAsync(dC, (IntPtr)pC, bytesC, stream), "hipMemcpyHtoDAsync");

                IntPtr* kParams = stackalloc IntPtr[6];
                kParams[0] = (IntPtr)(&dS);
                kParams[1] = (IntPtr)(&dC);
                kParams[2] = (IntPtr)(&dA);
                kParams[3] = (IntPtr)(&n64);
                kParams[4] = (IntPtr)(&k32);
                kParams[5] = (IntPtr)(&d32);

                uint block = 256;
                uint grid = (uint)(((ulong)n + block - 1) / block);
                engine.LaunchKernel(_fnKMeansAssign, grid, 1, 1, block, 1, 1, 0, stream, new ReadOnlySpan<IntPtr>(kParams, 6));
                HipDriver.Check(HipDriver.MemcpyDtoHAsync((IntPtr)pA, dA, bytesA, stream), "hipMemcpyDtoHAsync");
                HipDriver.Check(HipDriver.StreamSynchronize(stream), "hipStreamSynchronize");
            }
        }
        finally
        {
            if (stream != 0) HipDriver.StreamDestroy(stream);
            if (dS != 0) HipDriver.Free(dS);
            if (dC != 0) HipDriver.Free(dC);
            if (dA != 0) HipDriver.Free(dA);
        }
    }

    public IGpuKMeansSession CreateKMeansSession(ReadOnlySpan<float> samples, int n, int k, int d)
    {
        AmdRdnaEngine engine = EnsureReadyOrThrow();
        return new HipKMeansSession(this, engine, samples, n, k, d);
    }

    public IGpuGbdtSession CreateGbdtSession(byte[][] trBins, int nRows, int nFeat)
    {
        AmdRdnaEngine engine = EnsureReadyOrThrow();
        return new HipGbdtSession(this, engine, trBins, nRows, nFeat);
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
        AmdRdnaEngine engine = EnsureReadyOrThrow();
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
            HipDriver.Check(HipDriver.StreamCreateWithFlags(out stream, HipDriver.HIP_STREAM_NON_BLOCKING), "hipStreamCreateWithFlags");
            HipDriver.Check(HipDriver.Malloc(out dSamples, bytesSamples), "hipMalloc");
            HipDriver.Check(HipDriver.Malloc(out dStart, bytesLeavesI), "hipMalloc");
            HipDriver.Check(HipDriver.Malloc(out dLen, bytesLeavesI), "hipMalloc");
            HipDriver.Check(HipDriver.Malloc(out dLeafVal, bytesLeavesF), "hipMalloc");
            HipDriver.Check(HipDriver.Malloc(out dFeat, bytesCondI), "hipMalloc");
            HipDriver.Check(HipDriver.Malloc(out dMin, bytesCondF), "hipMalloc");
            HipDriver.Check(HipDriver.Malloc(out dMax, bytesCondF), "hipMalloc");
            HipDriver.Check(HipDriver.Malloc(out dNan, bytesCondB), "hipMalloc");
            HipDriver.Check(HipDriver.Malloc(out dQ, bytesCondF), "hipMalloc");
            HipDriver.Check(HipDriver.Malloc(out dWeights, bytesWeights), "hipMalloc");
            HipDriver.Check(HipDriver.Malloc(out dOut, bytesOut), "hipMalloc");
            HipDriver.Check(HipDriver.MemsetD8Async(dOut, 0, bytesOut, stream), "hipMemsetD8Async");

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
                HipDriver.Check(HipDriver.MemcpyHtoDAsync(dSamples, (IntPtr)pSamples, bytesSamples, stream), "hipMemcpyHtoDAsync");
                HipDriver.Check(HipDriver.MemcpyHtoDAsync(dStart, (IntPtr)pStart, bytesLeavesI, stream), "hipMemcpyHtoDAsync");
                HipDriver.Check(HipDriver.MemcpyHtoDAsync(dLen, (IntPtr)pLen, bytesLeavesI, stream), "hipMemcpyHtoDAsync");
                HipDriver.Check(HipDriver.MemcpyHtoDAsync(dLeafVal, (IntPtr)pLeafVal, bytesLeavesF, stream), "hipMemcpyHtoDAsync");
                HipDriver.Check(HipDriver.MemcpyHtoDAsync(dFeat, (IntPtr)pFeat, bytesCondI, stream), "hipMemcpyHtoDAsync");
                HipDriver.Check(HipDriver.MemcpyHtoDAsync(dMin, (IntPtr)pMin, bytesCondF, stream), "hipMemcpyHtoDAsync");
                HipDriver.Check(HipDriver.MemcpyHtoDAsync(dMax, (IntPtr)pMax, bytesCondF, stream), "hipMemcpyHtoDAsync");
                HipDriver.Check(HipDriver.MemcpyHtoDAsync(dNan, (IntPtr)pNan, bytesCondB, stream), "hipMemcpyHtoDAsync");
                HipDriver.Check(HipDriver.MemcpyHtoDAsync(dQ, (IntPtr)pQ, bytesCondF, stream), "hipMemcpyHtoDAsync");
                HipDriver.Check(HipDriver.MemcpyHtoDAsync(dWeights, (IntPtr)pWeights, bytesWeights, stream), "hipMemcpyHtoDAsync");

                uint r32 = (uint)nRows, c32 = (uint)nCols, l32 = (uint)nLeaves;
                IntPtr* kParams = stackalloc IntPtr[14];
                kParams[0] = (IntPtr)(&dSamples);
                kParams[1] = (IntPtr)(&r32);
                kParams[2] = (IntPtr)(&c32);
                kParams[3] = (IntPtr)(&l32);
                kParams[4] = (IntPtr)(&dStart);
                kParams[5] = (IntPtr)(&dLen);
                kParams[6] = (IntPtr)(&dLeafVal);
                kParams[7] = (IntPtr)(&dFeat);
                kParams[8] = (IntPtr)(&dMin);
                kParams[9] = (IntPtr)(&dMax);
                kParams[10] = (IntPtr)(&dNan);
                kParams[11] = (IntPtr)(&dQ);
                kParams[12] = (IntPtr)(&dWeights);
                kParams[13] = (IntPtr)(&dOut);

                ulong totalWork = (ulong)nRows * (ulong)nLeaves;
                uint block = 256;
                uint grid = (uint)((totalWork + block - 1) / block);
                engine.LaunchKernel(_fnTreeShapLeaf, grid, 1, 1, block, 1, 1, 0, stream, new ReadOnlySpan<IntPtr>(kParams, 14));
                HipDriver.Check(HipDriver.MemcpyDtoHAsync((IntPtr)pOut, dOut, bytesOut, stream), "hipMemcpyDtoHAsync");
                HipDriver.Check(HipDriver.StreamSynchronize(stream), "hipStreamSynchronize");
            }
        }
        finally
        {
            if (stream != 0) HipDriver.StreamDestroy(stream);
            if (dSamples != 0) HipDriver.Free(dSamples);
            if (dStart != 0) HipDriver.Free(dStart);
            if (dLen != 0) HipDriver.Free(dLen);
            if (dLeafVal != 0) HipDriver.Free(dLeafVal);
            if (dFeat != 0) HipDriver.Free(dFeat);
            if (dMin != 0) HipDriver.Free(dMin);
            if (dMax != 0) HipDriver.Free(dMax);
            if (dNan != 0) HipDriver.Free(dNan);
            if (dQ != 0) HipDriver.Free(dQ);
            if (dWeights != 0) HipDriver.Free(dWeights);
            if (dOut != 0) HipDriver.Free(dOut);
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
        AmdRdnaEngine engine = EnsureReadyOrThrow();
        if (nQueries <= 0 || nCorpus <= 0 || d <= 0) return;

        nuint bytesQ = checked((nuint)((long)(queryOffset + nQueries) * d * sizeof(float)));
        nuint bytesC = checked((nuint)((long)nCorpus * d * sizeof(float)));
        nuint bytesOut = checked((nuint)((long)nQueries * nCorpus * sizeof(float)));

        IntPtr dQ = 0, dC = 0, dOut = 0, stream = 0;
        try
        {
            HipDriver.Check(HipDriver.StreamCreateWithFlags(out stream, HipDriver.HIP_STREAM_NON_BLOCKING), "hipStreamCreateWithFlags");
            HipDriver.Check(HipDriver.Malloc(out dQ, bytesQ), "hipMalloc");
            HipDriver.Check(HipDriver.Malloc(out dC, bytesC), "hipMalloc");
            HipDriver.Check(HipDriver.Malloc(out dOut, bytesOut), "hipMalloc");

            fixed (float* pQ = queries)
            fixed (float* pC = corpus)
            fixed (float* pOut = outDistSq)
            {
                HipDriver.Check(HipDriver.MemcpyHtoDAsync(dQ, (IntPtr)pQ, bytesQ, stream), "hipMemcpyHtoDAsync");
                HipDriver.Check(HipDriver.MemcpyHtoDAsync(dC, (IntPtr)pC, bytesC, stream), "hipMemcpyHtoDAsync");

                uint q32 = (uint)nQueries, c32 = (uint)nCorpus, d32 = (uint)d, off32 = (uint)queryOffset;
                IntPtr* kParams = stackalloc IntPtr[7];
                kParams[0] = (IntPtr)(&dQ);
                kParams[1] = (IntPtr)(&dC);
                kParams[2] = (IntPtr)(&dOut);
                kParams[3] = (IntPtr)(&q32);
                kParams[4] = (IntPtr)(&c32);
                kParams[5] = (IntPtr)(&d32);
                kParams[6] = (IntPtr)(&off32);

                uint gridX = (c32 + 15u) / 16u;
                uint gridY = (q32 + 15u) / 16u;
                engine.LaunchKernel(_fnKnnDistSq, gridX, gridY, 1, 16, 16, 1, 0, stream, new ReadOnlySpan<IntPtr>(kParams, 7));
                HipDriver.Check(HipDriver.MemcpyDtoHAsync((IntPtr)pOut, dOut, bytesOut, stream), "hipMemcpyDtoHAsync");
                HipDriver.Check(HipDriver.StreamSynchronize(stream), "hipStreamSynchronize");
            }
        }
        finally
        {
            if (stream != 0) HipDriver.StreamDestroy(stream);
            if (dQ != 0) HipDriver.Free(dQ);
            if (dC != 0) HipDriver.Free(dC);
            if (dOut != 0) HipDriver.Free(dOut);
        }
    }

    private sealed class HipKMeansSession : IGpuKMeansSession
    {
        private readonly HipMlBackend _backend;
        private readonly AmdRdnaEngine _engine;
        private readonly int _n, _k, _d;
        private readonly IntPtr _stream;
        private readonly IntPtr _dSamples, _dCentroids, _dAssignments, _dSums, _dCounts;
        private bool _disposed;

        public HipKMeansSession(HipMlBackend backend, AmdRdnaEngine engine, ReadOnlySpan<float> samples, int n, int k, int d)
        {
            _backend = backend;
            _engine = engine;
            _n = n;
            _k = k;
            _d = d;
            nuint bytesS = checked((nuint)((long)n * d * sizeof(float)));
            nuint bytesC = checked((nuint)((long)k * d * sizeof(float)));
            nuint bytesA = checked((nuint)((long)n * sizeof(int)));
            nuint bytesCnt = checked((nuint)((long)k * sizeof(int)));

            try
            {
                HipDriver.Check(HipDriver.StreamCreateWithFlags(out _stream, HipDriver.HIP_STREAM_NON_BLOCKING), "hipStreamCreateWithFlags");
                HipDriver.Check(HipDriver.Malloc(out _dSamples, bytesS), "hipMalloc(samples)");
                HipDriver.Check(HipDriver.Malloc(out _dCentroids, bytesC), "hipMalloc(centroids)");
                HipDriver.Check(HipDriver.Malloc(out _dAssignments, bytesA), "hipMalloc(assignments)");
                HipDriver.Check(HipDriver.Malloc(out _dSums, bytesC), "hipMalloc(sums)");
                HipDriver.Check(HipDriver.Malloc(out _dCounts, bytesCnt), "hipMalloc(counts)");

                fixed (float* pS = samples)
                {
                    HipDriver.Check(HipDriver.MemcpyHtoDAsync(_dSamples, (IntPtr)pS, bytesS, _stream), "hipMemcpyHtoDAsync(samples)");
                    HipDriver.Check(HipDriver.StreamSynchronize(_stream), "hipStreamSynchronize");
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
                HipDriver.Check(HipDriver.MemcpyHtoDAsync(_dCentroids, (IntPtr)pC, bytesC, _stream), "hipMemcpyHtoDAsync");
                ulong n64 = (ulong)_n;
                uint k32 = (uint)_k, d32 = (uint)_d;
                IntPtr dS = _dSamples, dC = _dCentroids, dA = _dAssignments;
                IntPtr* kParams = stackalloc IntPtr[6];
                kParams[0] = (IntPtr)(&dS);
                kParams[1] = (IntPtr)(&dC);
                kParams[2] = (IntPtr)(&dA);
                kParams[3] = (IntPtr)(&n64);
                kParams[4] = (IntPtr)(&k32);
                kParams[5] = (IntPtr)(&d32);

                uint block = 256;
                uint grid = (uint)(((ulong)_n + block - 1) / block);
                _engine.LaunchKernel(_backend._fnKMeansAssign, grid, 1, 1, block, 1, 1, 0, _stream, new ReadOnlySpan<IntPtr>(kParams, 6));
                HipDriver.Check(HipDriver.MemcpyDtoHAsync((IntPtr)pA, _dAssignments, bytesA, _stream), "hipMemcpyDtoHAsync");
                HipDriver.Check(HipDriver.StreamSynchronize(_stream), "hipStreamSynchronize");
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
                HipDriver.Check(HipDriver.MemcpyHtoDAsync(_dAssignments, (IntPtr)pAssign, bytesA, _stream), "hipMemcpyHtoDAsync(assignments)");
                HipDriver.Check(HipDriver.MemsetD8Async(_dSums, 0, bytesC, _stream), "hipMemsetD8Async");
                HipDriver.Check(HipDriver.MemsetD8Async(_dCounts, 0, bytesCnt, _stream), "hipMemsetD8Async");

                ulong n64 = (ulong)_n;
                uint k32 = (uint)_k, d32 = (uint)_d;
                IntPtr dS = _dSamples, dA = _dAssignments, dSums = _dSums, dCnt = _dCounts;
                IntPtr* kParams = stackalloc IntPtr[7];
                kParams[0] = (IntPtr)(&dS);
                kParams[1] = (IntPtr)(&dA);
                kParams[2] = (IntPtr)(&dSums);
                kParams[3] = (IntPtr)(&dCnt);
                kParams[4] = (IntPtr)(&n64);
                kParams[5] = (IntPtr)(&k32);
                kParams[6] = (IntPtr)(&d32);

                uint block = 256;
                uint grid = (uint)Math.Clamp((_n + 255) / 256, 1, Math.Max(1, _backend.MultiprocessorCount * 8));
                _engine.LaunchKernel(_backend._fnKMeansReduce, grid, 1, 1, block, 1, 1, 0, _stream, new ReadOnlySpan<IntPtr>(kParams, 7));

                fixed (float* pSum = centroidSums)
                fixed (int* pCnt = clusterCounts)
                {
                    HipDriver.Check(HipDriver.MemcpyDtoHAsync((IntPtr)pSum, _dSums, bytesC, _stream), "hipMemcpyDtoHAsync");
                    HipDriver.Check(HipDriver.MemcpyDtoHAsync((IntPtr)pCnt, _dCounts, bytesCnt, _stream), "hipMemcpyDtoHAsync");
                    HipDriver.Check(HipDriver.StreamSynchronize(_stream), "hipStreamSynchronize");
                }
            }
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            if (!_engine.IsInitialized) return;
            if (_engine.ContextHandle != IntPtr.Zero) HipDriver.CtxSetCurrent(_engine.ContextHandle);
            if (_stream != 0) HipDriver.StreamDestroy(_stream);
            if (_dSamples != 0) HipDriver.Free(_dSamples);
            if (_dCentroids != 0) HipDriver.Free(_dCentroids);
            if (_dAssignments != 0) HipDriver.Free(_dAssignments);
            if (_dSums != 0) HipDriver.Free(_dSums);
            if (_dCounts != 0) HipDriver.Free(_dCounts);
        }
    }

    private sealed class HipGbdtSession : IGpuGbdtSession
    {
        private readonly HipMlBackend _backend;
        private readonly AmdRdnaEngine _engine;
        private readonly int _nRows;
        private readonly IntPtr _stream;
        private readonly IntPtr[] _dBins;
        private readonly IntPtr _dGrad, _dHess, _dOrder, _dOutG, _dOutH, _dOutC;
        private bool _disposed;

        public HipGbdtSession(HipMlBackend backend, AmdRdnaEngine engine, byte[][] trBins, int nRows, int nFeat)
        {
            _backend = backend;
            _engine = engine;
            _nRows = nRows;
            _dBins = new IntPtr[nFeat];

            try
            {
                HipDriver.Check(HipDriver.StreamCreateWithFlags(out _stream, HipDriver.HIP_STREAM_NON_BLOCKING), "hipStreamCreateWithFlags");
                nuint colBytes = checked((nuint)nRows);
                for (int f = 0; f < nFeat; f++)
                {
                    HipDriver.Check(HipDriver.Malloc(out _dBins[f], colBytes), "hipMalloc(bins)");
                    fixed (byte* pB = trBins[f])
                    {
                        HipDriver.Check(HipDriver.MemcpyHtoDAsync(_dBins[f], (IntPtr)pB, colBytes, _stream), "hipMemcpyHtoDAsync(bins)");
                        HipDriver.Check(HipDriver.StreamSynchronize(_stream), "hipStreamSynchronize(bins)");
                    }
                }

                nuint fBytes = checked((nuint)(nRows * sizeof(float)));
                nuint iBytes = checked((nuint)(nRows * sizeof(int)));
                HipDriver.Check(HipDriver.Malloc(out _dGrad, fBytes), "hipMalloc(grad)");
                HipDriver.Check(HipDriver.Malloc(out _dHess, fBytes), "hipMalloc(hess)");
                HipDriver.Check(HipDriver.Malloc(out _dOrder, iBytes), "hipMalloc(order)");
                HipDriver.Check(HipDriver.Malloc(out _dOutG, 256 * sizeof(float)), "hipMalloc(outG)");
                HipDriver.Check(HipDriver.Malloc(out _dOutH, 256 * sizeof(float)), "hipMalloc(outH)");
                HipDriver.Check(HipDriver.Malloc(out _dOutC, 256 * sizeof(int)), "hipMalloc(outC)");
                HipDriver.Check(HipDriver.StreamSynchronize(_stream), "hipStreamSynchronize");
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
                HipDriver.Check(HipDriver.MemcpyHtoDAsync(_dGrad, (IntPtr)pG, fBytes, _stream), "hipMemcpyHtoDAsync(grad)");
                HipDriver.Check(HipDriver.MemcpyHtoDAsync(_dHess, (IntPtr)pH, fBytes, _stream), "hipMemcpyHtoDAsync(hess)");
                HipDriver.Check(HipDriver.MemcpyHtoDAsync(_dOrder, (IntPtr)pO, iBytes, _stream), "hipMemcpyHtoDAsync(order)");
            }
            HipDriver.Check(HipDriver.StreamSynchronize(_stream), "hipStreamSynchronize");
        }

        public void BuildHistogram(int featureIndex, int offset, int count, Span<float> outBinG, Span<float> outBinH, Span<int> outBinC)
        {
            _backend.EnsureReadyOrThrow();
            HipDriver.Check(HipDriver.MemsetD8Async(_dOutG, 0, 256 * sizeof(float), _stream), "hipMemsetD8Async");
            HipDriver.Check(HipDriver.MemsetD8Async(_dOutH, 0, 256 * sizeof(float), _stream), "hipMemsetD8Async");
            HipDriver.Check(HipDriver.MemsetD8Async(_dOutC, 0, 256 * sizeof(int), _stream), "hipMemsetD8Async");

            uint off32 = (uint)offset, cnt32 = (uint)count;
            IntPtr dB = _dBins[featureIndex], dG = _dGrad, dH = _dHess, dO = _dOrder, dOG = _dOutG, dOH = _dOutH, dOC = _dOutC;
            IntPtr* kParams = stackalloc IntPtr[9];
            kParams[0] = (IntPtr)(&dB);
            kParams[1] = (IntPtr)(&dG);
            kParams[2] = (IntPtr)(&dH);
            kParams[3] = (IntPtr)(&dO);
            kParams[4] = (IntPtr)(&off32);
            kParams[5] = (IntPtr)(&cnt32);
            kParams[6] = (IntPtr)(&dOG);
            kParams[7] = (IntPtr)(&dOH);
            kParams[8] = (IntPtr)(&dOC);

            uint block = 256;
            uint grid = (uint)Math.Clamp((count + 255) / 256, 1, Math.Max(1, _backend.MultiprocessorCount * 8));
            _engine.LaunchKernel(_backend._fnGbdtHist, grid, 1, 1, block, 1, 1, 0, _stream, new ReadOnlySpan<IntPtr>(kParams, 9));

            fixed (float* pOG = outBinG)
            fixed (float* pOH = outBinH)
            fixed (int* pOC = outBinC)
            {
                HipDriver.Check(HipDriver.MemcpyDtoHAsync((IntPtr)pOG, _dOutG, 256 * sizeof(float), _stream), "hipMemcpyDtoHAsync");
                HipDriver.Check(HipDriver.MemcpyDtoHAsync((IntPtr)pOH, _dOutH, 256 * sizeof(float), _stream), "hipMemcpyDtoHAsync");
                HipDriver.Check(HipDriver.MemcpyDtoHAsync((IntPtr)pOC, _dOutC, 256 * sizeof(int), _stream), "hipMemcpyDtoHAsync");
            }
            HipDriver.Check(HipDriver.StreamSynchronize(_stream), "hipStreamSynchronize");
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            if (!_engine.IsInitialized) return;
            if (_engine.ContextHandle != IntPtr.Zero) HipDriver.CtxSetCurrent(_engine.ContextHandle);
            if (_stream != 0) HipDriver.StreamDestroy(_stream);
            for (int f = 0; f < _dBins.Length; f++)
                if (_dBins[f] != 0) HipDriver.Free(_dBins[f]);
            if (_dGrad != 0) HipDriver.Free(_dGrad);
            if (_dHess != 0) HipDriver.Free(_dHess);
            if (_dOrder != 0) HipDriver.Free(_dOrder);
            if (_dOutG != 0) HipDriver.Free(_dOutG);
            if (_dOutH != 0) HipDriver.Free(_dOutH);
            if (_dOutC != 0) HipDriver.Free(_dOutC);
        }
    }
}
