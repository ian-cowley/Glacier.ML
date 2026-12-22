using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Versioning;
using System.Threading;
using Glacier.Gpu.Drivers;
using Glacier.ML.Core;

namespace Glacier.ML.Compute;

/// <summary>
/// Bare-metal Apple Silicon Metal 3/4 backend implementing <see cref="IMlGpuBackend"/>
/// strictly via the published <see cref="MetalDriver.NativeRuntime"/> (<see cref="IMetalRuntime"/>) API.
/// Uses zero-copy <c>MTLResourceStorageModeShared</c> unified memory buffers and runtime-compiled MSL kernels.
/// </summary>
internal sealed unsafe class MetalMlBackend : IMlGpuBackend
{
    private const int ThreadExecutionWidthFallback = 32;
    private const int DefaultBlock1D = 256;
    private const int KnnTileDim = 16;
    private const int KnnBlockTile = 64;
    private const long MaxKnnCacheBytes = 80L * 1024 * 1024;

    // Runtime-compiled MSL ports of ALL 7 kernels in src/Glacier.ML/Kernels/glacier_ml_kernels.cu.
    // Strict Apple Silicon invariants:
    // - No `double` types anywhere in MSL.
    // - Matching vector ranks on grid/threadgroup attributes (uint for 1D, uint2 for 2D).
    // - Threadgroup memory strictly under 32 KiB:
    //     kmeans_reduce_fp32 : 2048*4+256*4  = 9,216 B
    //     gbdt_hist_fp32     : 256*(4+4+4)   = 3,072 B
    //     knn_dist_sq_fp32   : 2*64*17*4     = 8,704 B
    private const string MslKernelSource = """
#include <metal_stdlib>
#include <metal_atomic>
using namespace metal;

#define TREESHAP_MAX_PATH_FEATS 32

struct VectorAddParams {
    uint count;
};

struct VectorFmaParams {
    float scalar;
    uint count;
};

struct KMeansParams {
    uint n;
    uint k;
    uint d;
};

struct GbdtHistParams {
    uint offset;
    uint count;
};

struct KnnParams {
    uint nQueries;
    uint nCorpus;
    uint d;
    uint queryOffset;
};

struct TreeShapParams {
    uint nRows;
    uint nCols;
    uint nLeaves;
};

kernel void vector_add_fp32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant VectorAddParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < p.count) {
        c[tid] = a[tid] + b[tid];
    }
}

kernel void vector_fma_fp32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant VectorFmaParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < p.count) {
        c[tid] = fma(a[tid], p.scalar, b[tid]);
    }
}

kernel void kmeans_assign_fp32(
    device const float* samples [[buffer(0)]],
    device const float* centroids [[buffer(1)]],
    device int* assignments [[buffer(2)]],
    constant KMeansParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.n || p.k == 0u) {
        return;
    }

    ulong xBase = (ulong)tid * (ulong)p.d;
    int bestCluster = 0;
    float bestDist = 3.402823466e+38f;

    if ((p.d & 3u) == 0u) {
        uint d4 = p.d >> 2;
        device const float4* x4 = (device const float4*)(samples + xBase);
        for (uint c = 0u; c < p.k; c++) {
            device const float4* c4 = (device const float4*)(centroids + (ulong)c * (ulong)p.d);
            float4 dist4 = float4(0.0f);
            for (uint j = 0u; j < d4; j++) {
                float4 dj = x4[j] - c4[j];
                dist4 = fma(dj, dj, dist4);
            }
            float dist = (dist4.x + dist4.y) + (dist4.z + dist4.w);
            if (dist < bestDist) {
                bestDist = dist;
                bestCluster = (int)c;
            }
        }
    } else {
        for (uint c = 0u; c < p.k; c++) {
            ulong cBase = (ulong)c * (ulong)p.d;
            float dist = 0.0f;
            uint j = 0u;
            for (; j + 3u < p.d; j += 4u) {
                float d0 = samples[xBase + j + 0u] - centroids[cBase + j + 0u];
                float d1 = samples[xBase + j + 1u] - centroids[cBase + j + 1u];
                float d2 = samples[xBase + j + 2u] - centroids[cBase + j + 2u];
                float d3 = samples[xBase + j + 3u] - centroids[cBase + j + 3u];
                dist = fma(d0, d0, dist);
                dist = fma(d1, d1, dist);
                dist = fma(d2, d2, dist);
                dist = fma(d3, d3, dist);
            }
            for (; j < p.d; j++) {
                float dj = samples[xBase + j] - centroids[cBase + j];
                dist = fma(dj, dj, dist);
            }
            if (dist < bestDist) {
                bestDist = dist;
                bestCluster = (int)c;
            }
        }
    }

    assignments[tid] = bestCluster;
}

inline void tg_atomic_add_float(threadgroup atomic_uint* addr, float val);

kernel void kmeans_reduce_fp32(
    device const float* samples [[buffer(0)]],
    device const int* assignments [[buffer(1)]],
    device atomic_float* centroidSums [[buffer(2)]],
    device atomic_int* clusterCounts [[buffer(3)]],
    constant KMeansParams& p [[buffer(4)]],
    uint lid [[thread_index_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint tid [[thread_position_in_grid]],
    uint totalThreads [[threads_per_grid]])
{
    threadgroup atomic_uint s_sums[2048];
    threadgroup atomic_int s_counts[256];

    uint totalFloats = p.k * p.d;
    bool useShared = (p.k > 0u && p.k <= 256u && totalFloats > 0u && totalFloats <= 2048u);

    if (useShared) {
        for (uint i = lid; i < p.k; i += tgSize) {
            atomic_store_explicit(&s_counts[i], 0, memory_order_relaxed);
        }
        for (uint i = lid; i < totalFloats; i += tgSize) {
            atomic_store_explicit(&s_sums[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = tid; r < p.n; r += totalThreads) {
            int c = assignments[r];
            if ((uint)c < p.k) {
                atomic_fetch_add_explicit(&s_counts[c], 1, memory_order_relaxed);
                ulong xBase = (ulong)r * (ulong)p.d;
                uint dstBase = (uint)c * p.d;
                for (uint j = 0u; j < p.d; j++) {
                    tg_atomic_add_float(&s_sums[dstBase + j], samples[xBase + j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint c = lid; c < p.k; c += tgSize) {
            int cnt = atomic_load_explicit(&s_counts[c], memory_order_relaxed);
            if (cnt != 0) {
                atomic_fetch_add_explicit(&clusterCounts[c], cnt, memory_order_relaxed);
                uint srcBase = c * p.d;
                for (uint j = 0u; j < p.d; j++) {
                    float val = as_type<float>(atomic_load_explicit(&s_sums[srcBase + j], memory_order_relaxed));
                    if (val != 0.0f) {
                        atomic_fetch_add_explicit(&centroidSums[(ulong)c * (ulong)p.d + j], val, memory_order_relaxed);
                    }
                }
            }
        }
    } else {
        for (uint r = tid; r < p.n; r += totalThreads) {
            int c = assignments[r];
            if ((uint)c < p.k) {
                atomic_fetch_add_explicit(&clusterCounts[c], 1, memory_order_relaxed);
                ulong xBase = (ulong)r * (ulong)p.d;
                ulong dstBase = (ulong)c * (ulong)p.d;
                for (uint j = 0u; j < p.d; j++) {
                    atomic_fetch_add_explicit(&centroidSums[dstBase + j], samples[xBase + j], memory_order_relaxed);
                }
            }
        }
    }
}

inline void tg_atomic_add_float(threadgroup atomic_uint* addr, float val) {
    uint expected = atomic_load_explicit(addr, memory_order_relaxed);
    while (true) {
        uint desired = as_type<uint>(as_type<float>(expected) + val);
        if (atomic_compare_exchange_weak_explicit(
                addr, &expected, desired,
                memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
}

kernel void gbdt_hist_fp32(
    device const uchar* colBins [[buffer(0)]],
    device const float* grad [[buffer(1)]],
    device const float* hess [[buffer(2)]],
    device const int* sampleOrder [[buffer(3)]],
    device atomic_float* outBinG [[buffer(4)]],
    device atomic_float* outBinH [[buffer(5)]],
    device atomic_int* outBinC [[buffer(6)]],
    constant GbdtHistParams& p [[buffer(7)]],
    uint lid [[thread_position_in_threadgroup]],
    uint globalIdx [[thread_position_in_grid]],
    uint totalThreads [[threads_per_grid]])
{
    threadgroup atomic_uint s_g[256];
    threadgroup atomic_uint s_h[256];
    threadgroup atomic_int s_c[256];

    if (lid < 256u) {
        atomic_store_explicit(&s_g[lid], 0u, memory_order_relaxed);
        atomic_store_explicit(&s_h[lid], 0u, memory_order_relaxed);
        atomic_store_explicit(&s_c[lid], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = globalIdx; i < p.count; i += totalThreads) {
        int row = sampleOrder[p.offset + i];
        uint b = (uint)colBins[row];
        tg_atomic_add_float(&s_g[b], grad[row]);
        tg_atomic_add_float(&s_h[b], hess[row]);
        atomic_fetch_add_explicit(&s_c[b], 1, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < 256u) {
        int cnt = atomic_load_explicit(&s_c[lid], memory_order_relaxed);
        if (cnt != 0) {
            float gSum = as_type<float>(atomic_load_explicit(&s_g[lid], memory_order_relaxed));
            float hSum = as_type<float>(atomic_load_explicit(&s_h[lid], memory_order_relaxed));
            atomic_fetch_add_explicit(&outBinG[lid], gSum, memory_order_relaxed);
            atomic_fetch_add_explicit(&outBinH[lid], hSum, memory_order_relaxed);
            atomic_fetch_add_explicit(&outBinC[lid], cnt, memory_order_relaxed);
        }
    }
}

// 64x64 output tile per 16x16 (256-thread) threadgroup, 4x4 register blocking per thread.
// Threadgroup memory: 2 * 64 * 17 * 4 = 8,704 B (< 32 KiB).
kernel void knn_dist_sq_fp32(
    device const float* queries [[buffer(0)]],
    device const float* corpus [[buffer(1)]],
    device float* outDistSq [[buffer(2)]],
    constant KnnParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    threadgroup float s_q[64][17];
    threadgroup float s_c[64][17];

    uint tx = lid.x;
    uint ty = lid.y;
    uint linear = ty * 16u + tx;
    uint qBlockBase = tgp.y * 64u;
    uint cBlockBase = tgp.x * 64u;

    float acc[4][4];
    for (uint r = 0u; r < 4u; r++)
        for (uint c = 0u; c < 4u; c++)
            acc[r][c] = 0.0f;

    uint loadRow = linear >> 2;        // 0..63
    uint loadColBase = (linear & 3u) << 2; // 0, 4, 8, 12

    for (uint baseD = 0u; baseD < p.d; baseD += 16u) {
        uint kEnd = min(16u, p.d - baseD);
        uint gQ = qBlockBase + loadRow;
        uint gC = cBlockBase + loadRow;
        for (uint u = 0u; u < 4u; u++) {
            uint kOff = loadColBase + u;
            s_q[loadRow][kOff] = (gQ < p.nQueries && kOff < kEnd)
                ? queries[(ulong)(p.queryOffset + gQ) * (ulong)p.d + baseD + kOff]
                : 0.0f;
            s_c[loadRow][kOff] = (gC < p.nCorpus && kOff < kEnd)
                ? corpus[(ulong)gC * (ulong)p.d + baseD + kOff]
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 0u; k < kEnd; k++) {
            float qr[4];
            float cc[4];
            qr[0] = s_q[ty * 4u + 0u][k];
            qr[1] = s_q[ty * 4u + 1u][k];
            qr[2] = s_q[ty * 4u + 2u][k];
            qr[3] = s_q[ty * 4u + 3u][k];
            cc[0] = s_c[tx * 4u + 0u][k];
            cc[1] = s_c[tx * 4u + 1u][k];
            cc[2] = s_c[tx * 4u + 2u][k];
            cc[3] = s_c[tx * 4u + 3u][k];

            for (uint r = 0u; r < 4u; r++) {
                float d0 = qr[r] - cc[0];
                float d1 = qr[r] - cc[1];
                float d2 = qr[r] - cc[2];
                float d3 = qr[r] - cc[3];
                acc[r][0] = fma(d0, d0, acc[r][0]);
                acc[r][1] = fma(d1, d1, acc[r][1]);
                acc[r][2] = fma(d2, d2, acc[r][2]);
                acc[r][3] = fma(d3, d3, acc[r][3]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint r = 0u; r < 4u; r++) {
        uint qIdx = qBlockBase + ty * 4u + r;
        if (qIdx < p.nQueries) {
            ulong rowBase = (ulong)qIdx * (ulong)p.nCorpus;
            for (uint c = 0u; c < 4u; c++) {
                uint cIdx = cBlockBase + tx * 4u + c;
                if (cIdx < p.nCorpus) {
                    outDistSq[rowBase + cIdx] = acc[r][c];
                }
            }
        }
    }
}

kernel void treeshap_leaf_fp32(
    device const float* samples [[buffer(0)]],
    device const int* leafCondStart [[buffer(1)]],
    device const int* leafCondLen [[buffer(2)]],
    device const float* leafValues [[buffer(3)]],
    device const int* condFeat [[buffer(4)]],
    device const float* condMin [[buffer(5)]],
    device const float* condMax [[buffer(6)]],
    device const uchar* condAllowNan [[buffer(7)]],
    device const float* condQ [[buffer(8)]],
    device const float* shapWeights [[buffer(9)]],
    device atomic_float* outShap [[buffer(10)]],
    constant TreeShapParams& p [[buffer(11)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]])
{
    ulong tid = (ulong)tgp * (ulong)tgSize + (ulong)lid;
    ulong totalWork = (ulong)p.nRows * (ulong)p.nLeaves;
    if (tid >= totalWork) {
        return;
    }

    uint row = (uint)(tid / (ulong)p.nLeaves);
    uint leaf = (uint)(tid % (ulong)p.nLeaves);

    int k = leafCondLen[leaf];
    if (k <= 0 || k > TREESHAP_MAX_PATH_FEATS) {
        return;
    }

    int cStart = leafCondStart[leaf];
    ulong xBase = (ulong)row * (ulong)p.nCols;

    float poly[TREESHAP_MAX_PATH_FEATS + 1];
    poly[0] = 1.0f;
    for (int m = 1; m <= k; m++) {
        poly[m] = 0.0f;
    }

    uint sMask = 0u;
    for (int i = 0; i < k; i++) {
        int idx = cStart + i;
        float v = samples[xBase + (ulong)condFeat[idx]];
        bool sat = isnan(v)
            ? (condAllowNan[idx] != 0)
            : (v > condMin[idx] && v <= condMax[idx]);
        float s = sat ? 1.0f : 0.0f;
        if (sat) {
            sMask |= (1u << (uint)i);
        }
        float q = condQ[idx];

        for (int m = i + 1; m >= 1; m--) {
            poly[m] = q * poly[m] + s * poly[m - 1];
        }
        poly[0] *= q;
    }

    float vLeaf = leafValues[leaf];
    int wOff = (k * (k - 1)) / 2;
    ulong rowOutBase = (ulong)row * (ulong)p.nCols;

    for (int i = 0; i < k; i++) {
        int idx = cStart + i;
        float q = condQ[idx];
        bool sat = ((sMask >> (uint)i) & 1u) != 0u;
        float s = sat ? 1.0f : 0.0f;
        float sumW = 0.0f;

        if (sat) {
            float cNext = poly[k];
            sumW += cNext * shapWeights[wOff + (k - 1)];
            for (int m = k - 2; m >= 0; m--) {
                cNext = poly[m + 1] - q * cNext;
                sumW += cNext * shapWeights[wOff + m];
            }
        } else if (q > 0.0f) {
            float invQ = 1.0f / q;
            for (int m = 0; m < k; m++) {
                sumW += (poly[m] * invQ) * shapWeights[wOff + m];
            }
        }

        float phi = vLeaf * (s - q) * sumW;
        if (phi != 0.0f) {
            atomic_fetch_add_explicit(&outShap[rowOutBase + (ulong)condFeat[idx]], phi, memory_order_relaxed);
        }
    }
}
""";

    [StructLayout(LayoutKind.Sequential)]
    private readonly struct VectorAddParams(uint count)
    {
        public readonly uint Count = count;
    }

    [StructLayout(LayoutKind.Sequential)]
    private readonly struct VectorFmaParams(float scalar, uint count)
    {
        public readonly float Scalar = scalar;
        public readonly uint Count = count;
    }

    [StructLayout(LayoutKind.Sequential)]
    private readonly struct KMeansParams(uint n, uint k, uint d)
    {
        public readonly uint N = n;
        public readonly uint K = k;
        public readonly uint D = d;
    }

    [StructLayout(LayoutKind.Sequential)]
    private readonly struct GbdtHistParams(uint offset, uint count)
    {
        public readonly uint Offset = offset;
        public readonly uint Count = count;
    }

    [StructLayout(LayoutKind.Sequential)]
    private readonly struct KnnParams(uint nQueries, uint nCorpus, uint d, uint queryOffset)
    {
        public readonly uint NQueries = nQueries;
        public readonly uint NCorpus = nCorpus;
        public readonly uint D = d;
        public readonly uint QueryOffset = queryOffset;
    }

    [StructLayout(LayoutKind.Sequential)]
    private readonly struct TreeShapParams(uint nRows, uint nCols, uint nLeaves)
    {
        public readonly uint NRows = nRows;
        public readonly uint NCols = nCols;
        public readonly uint NLeaves = nLeaves;
    }

    internal static readonly MetalMlBackend Instance = new();

    private readonly Lock _initLock = new();
    private readonly Lock _knnCacheLock = new();
    private IntPtr _knnBufQ;
    private nuint _knnCapQ;
    private IntPtr _knnBufC;
    private nuint _knnCapC;
    private IntPtr _knnBufOut;
    private nuint _knnCapOut;

    private volatile bool _initialized;
    private volatile bool _available;
    private string? _initError;

    private IMetalRuntime? _runtime;
    private IntPtr _device;
    private IntPtr _queue;
    private IntPtr _library;
    private IntPtr _psoVectorAdd;
    private IntPtr _psoVectorFma;
    private IntPtr _psoKMeansAssign;
    private IntPtr _psoKMeansReduce;
    private IntPtr _psoGbdtHist;
    private IntPtr _psoKnnDistSq;
    private IntPtr _psoTreeShapLeaf;

    private string _deviceName = "Unavailable";
    private int _warpSize = ThreadExecutionWidthFallback;
    private int _gpuCores;

    // Test-only fault injection flag for honest negative testing (never masks CPU fallback)
    internal bool SimulateUnavailable { get; set; }

    private MetalMlBackend()
    {
        AppDomain.CurrentDomain.ProcessExit += static (_, _) => Instance.DisposeMetalState();
    }

    public GpuTarget Kind => GpuTarget.Metal;
    public bool IsAvailable => OperatingSystem.IsMacOS() && !SimulateUnavailable && EnsureInitialized();
    public string DeviceName => IsAvailable ? _deviceName : "Unavailable";
    public int WarpSize => IsAvailable ? _warpSize : ThreadExecutionWidthFallback;
    public int MultiprocessorCount => IsAvailable ? _gpuCores : 0;

    private bool EnsureInitialized()
    {
        if (!OperatingSystem.IsMacOS()) return false;
        if (_initialized) return _available;

        lock (_initLock)
        {
            if (_initialized) return _available;
            try
            {
                _available = InitializeOnMacOS();
                return _available;
            }
            catch (Exception ex)
            {
                _initError = ex.Message;
                DisposeMetalState();
                _available = false;
                return false;
            }
            finally
            {
                _initialized = true;
            }
        }
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private bool InitializeOnMacOS()
    {
        IMetalRuntime rt = MetalDriver.NativeRuntime;
        if (!rt.IsAvailable || rt.GetDeviceCount() <= 0)
        {
            _initError = "Apple Metal runtime is not available on this host.";
            return false;
        }

        IntPtr dev = rt.CreateDevice(0);
        if (dev == IntPtr.Zero)
        {
            _initError = "MetalDriver.CreateDevice(0) returned zero.";
            return false;
        }

        _runtime = rt;
        _device = dev;

        MetalDeviceProperties props = rt.GetDeviceProperties(dev);
        _deviceName = props.Name;
        _gpuCores = (long)props.HighestSupportedFamily switch
        {
            >= 1011L => 12, // Apple11 (M6)
            (long)MTLGPUFamily.Apple10 => 10,
            (long)MTLGPUFamily.Apple9 => 10,
            _ => 8
        };

        _queue = rt.CreateCommandQueue(dev);
        IntPtr lib = rt.CompileLibrary(dev, MslKernelSource, out string? compileErr);
        if (lib == IntPtr.Zero)
        {
            throw new InvalidOperationException($"Failed to compile Glacier.ML MSL library: {compileErr ?? "unknown error"}");
        }
        _library = lib;

        _psoVectorAdd = CreatePipeline(rt, dev, lib, "vector_add_fp32");
        _psoVectorFma = CreatePipeline(rt, dev, lib, "vector_fma_fp32");
        _psoKMeansAssign = CreatePipeline(rt, dev, lib, "kmeans_assign_fp32");
        _psoKMeansReduce = CreatePipeline(rt, dev, lib, "kmeans_reduce_fp32");
        _psoGbdtHist = CreatePipeline(rt, dev, lib, "gbdt_hist_fp32");
        _psoKnnDistSq = CreatePipeline(rt, dev, lib, "knn_dist_sq_fp32");
        _psoTreeShapLeaf = CreatePipeline(rt, dev, lib, "treeshap_leaf_fp32");

        nuint execWidth = rt.GetThreadExecutionWidth(_psoVectorAdd);
        _warpSize = execWidth > 0 ? (int)execWidth : ThreadExecutionWidthFallback;
        return true;
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static IntPtr CreatePipeline(IMetalRuntime rt, IntPtr dev, IntPtr lib, string functionName)
    {
        IntPtr fn = rt.GetFunction(lib, functionName);
        if (fn == IntPtr.Zero)
            throw new InvalidOperationException($"MSL kernel function '{functionName}' not found in compiled library.");
        try
        {
            IntPtr pso = rt.CreateComputePipelineState(dev, fn, out string? err);
            if (pso == IntPtr.Zero)
                throw new InvalidOperationException($"Failed to create compute pipeline state for '{functionName}': {err ?? "unknown error"}");
            return pso;
        }
        finally
        {
            rt.ReleaseObject(fn);
        }
    }

    internal IMetalRuntime EnsureReadyOrThrow()
    {
        if (!OperatingSystem.IsMacOS())
            throw new PlatformNotSupportedException("Apple Metal backend is only supported on macOS (Apple Silicon).");
        if (SimulateUnavailable)
            throw new PlatformNotSupportedException("Apple Metal backend is simulated unavailable for testing.");
        if (!EnsureInitialized() || _runtime == null || _device == IntPtr.Zero || _queue == IntPtr.Zero)
            throw new PlatformNotSupportedException(_initError ?? "Apple Metal backend failed to initialize.");
        return _runtime;
    }

    private void DisposeMetalState()
    {
        if (!OperatingSystem.IsMacOS()) return;
        DisposeMetalStateOnMacOS();
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void DisposeMetalStateOnMacOS()
    {
        IMetalRuntime? rt = _runtime;
        if (rt == null) return;

        try
        {
            lock (_knnCacheLock)
            {
                ReleaseIfNonZero(rt, ref _knnBufOut); _knnCapOut = 0;
                ReleaseIfNonZero(rt, ref _knnBufC); _knnCapC = 0;
                ReleaseIfNonZero(rt, ref _knnBufQ); _knnCapQ = 0;
            }
            ReleaseIfNonZero(rt, ref _psoTreeShapLeaf);
            ReleaseIfNonZero(rt, ref _psoKnnDistSq);
            ReleaseIfNonZero(rt, ref _psoGbdtHist);
            ReleaseIfNonZero(rt, ref _psoKMeansReduce);
            ReleaseIfNonZero(rt, ref _psoKMeansAssign);
            ReleaseIfNonZero(rt, ref _psoVectorFma);
            ReleaseIfNonZero(rt, ref _psoVectorAdd);
            ReleaseIfNonZero(rt, ref _library);
            ReleaseIfNonZero(rt, ref _queue);
            ReleaseIfNonZero(rt, ref _device);
        }
        catch
        {
            // Best-effort teardown on process exit.
        }
        finally
        {
            _runtime = null;
        }
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void ReleaseIfNonZero(IMetalRuntime rt, ref IntPtr handle)
    {
        if (handle != IntPtr.Zero)
        {
            rt.ReleaseObject(handle);
            handle = IntPtr.Zero;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static ReadOnlySpan<byte> AsBytes<T>(in T value) where T : unmanaged
        => MemoryMarshal.AsBytes(new ReadOnlySpan<T>(in value));

    public void VectorAdd(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> destination)
    {
        IMetalRuntime rt = EnsureReadyOrThrow();
        if (a.Length == 0) return;
        if (!OperatingSystem.IsMacOS()) return;
        VectorAddOnMacOS(rt, a, b, destination);
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void VectorAddOnMacOS(IMetalRuntime rt, ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> destination)
    {
        int count = a.Length;
        nuint bytes = checked((nuint)(count * sizeof(float)));
        IntPtr bufA = 0, bufB = 0, bufC = 0, cmdBuf = 0, enc = 0;
        try
        {
            bufA = rt.CreateSharedBufferWithBytes(_device, MemoryMarshal.AsBytes(a));
            bufB = rt.CreateSharedBufferWithBytes(_device, MemoryMarshal.AsBytes(b));
            bufC = rt.CreateSharedBuffer(_device, bytes);

            var p = new VectorAddParams((uint)count);
            cmdBuf = rt.CreateCommandBuffer(_queue);
            enc = rt.CreateComputeCommandEncoder(cmdBuf);
            rt.SetComputePipelineState(enc, _psoVectorAdd);
            rt.SetBuffer(enc, bufA, 0, 0);
            rt.SetBuffer(enc, bufB, 0, 1);
            rt.SetBuffer(enc, bufC, 0, 2);
            rt.SetBytes(enc, AsBytes(in p), 3);

            uint gridGroups = (uint)((count + DefaultBlock1D - 1) / DefaultBlock1D);
            rt.DispatchThreadgroups(enc, MTLSize.Create1D(gridGroups), MTLSize.Create1D(DefaultBlock1D));
            rt.EndEncoding(enc);
            rt.ReleaseObject(enc); enc = 0;

            rt.Commit(cmdBuf);
            rt.WaitUntilCompleted(cmdBuf);

            new ReadOnlySpan<float>((void*)rt.GetBufferContents(bufC), count).CopyTo(destination);
        }
        finally
        {
            if (enc != 0) rt.ReleaseObject(enc);
            if (cmdBuf != 0) rt.ReleaseObject(cmdBuf);
            if (bufC != 0) rt.ReleaseObject(bufC);
            if (bufB != 0) rt.ReleaseObject(bufB);
            if (bufA != 0) rt.ReleaseObject(bufA);
        }
    }

    public void VectorFma(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> destination, float scalar)
    {
        IMetalRuntime rt = EnsureReadyOrThrow();
        if (a.Length == 0) return;
        if (!OperatingSystem.IsMacOS()) return;
        VectorFmaOnMacOS(rt, a, b, destination, scalar);
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void VectorFmaOnMacOS(IMetalRuntime rt, ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> destination, float scalar)
    {
        int count = a.Length;
        nuint bytes = checked((nuint)(count * sizeof(float)));
        IntPtr bufA = 0, bufB = 0, bufC = 0, cmdBuf = 0, enc = 0;
        try
        {
            bufA = rt.CreateSharedBufferWithBytes(_device, MemoryMarshal.AsBytes(a));
            bufB = rt.CreateSharedBufferWithBytes(_device, MemoryMarshal.AsBytes(b));
            bufC = rt.CreateSharedBuffer(_device, bytes);

            var p = new VectorFmaParams(scalar, (uint)count);
            cmdBuf = rt.CreateCommandBuffer(_queue);
            enc = rt.CreateComputeCommandEncoder(cmdBuf);
            rt.SetComputePipelineState(enc, _psoVectorFma);
            rt.SetBuffer(enc, bufA, 0, 0);
            rt.SetBuffer(enc, bufB, 0, 1);
            rt.SetBuffer(enc, bufC, 0, 2);
            rt.SetBytes(enc, AsBytes(in p), 3);

            uint gridGroups = (uint)((count + DefaultBlock1D - 1) / DefaultBlock1D);
            rt.DispatchThreadgroups(enc, MTLSize.Create1D(gridGroups), MTLSize.Create1D(DefaultBlock1D));
            rt.EndEncoding(enc);
            rt.ReleaseObject(enc); enc = 0;

            rt.Commit(cmdBuf);
            rt.WaitUntilCompleted(cmdBuf);

            new ReadOnlySpan<float>((void*)rt.GetBufferContents(bufC), count).CopyTo(destination);
        }
        finally
        {
            if (enc != 0) rt.ReleaseObject(enc);
            if (cmdBuf != 0) rt.ReleaseObject(cmdBuf);
            if (bufC != 0) rt.ReleaseObject(bufC);
            if (bufB != 0) rt.ReleaseObject(bufB);
            if (bufA != 0) rt.ReleaseObject(bufA);
        }
    }

    public void KMeansAssign(ReadOnlySpan<float> samples, ReadOnlySpan<float> centroids, Span<int> assignments, int n, int k, int d)
    {
        IMetalRuntime rt = EnsureReadyOrThrow();
        if (n <= 0 || k <= 0 || d <= 0) return;
        if (!OperatingSystem.IsMacOS()) return;
        KMeansAssignOnMacOS(rt, samples, centroids, assignments, n, k, d);
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void KMeansAssignOnMacOS(IMetalRuntime rt, ReadOnlySpan<float> samples, ReadOnlySpan<float> centroids, Span<int> assignments, int n, int k, int d)
    {
        nuint bytesA = checked((nuint)((long)n * sizeof(int)));
        IntPtr bufS = 0, bufC = 0, bufA = 0, cmdBuf = 0, enc = 0;
        try
        {
            bufS = rt.CreateSharedBufferWithBytes(_device, MemoryMarshal.AsBytes(samples.Slice(0, n * d)));
            bufC = rt.CreateSharedBufferWithBytes(_device, MemoryMarshal.AsBytes(centroids.Slice(0, k * d)));
            bufA = rt.CreateSharedBuffer(_device, bytesA);

            var p = new KMeansParams((uint)n, (uint)k, (uint)d);
            cmdBuf = rt.CreateCommandBuffer(_queue);
            enc = rt.CreateComputeCommandEncoder(cmdBuf);
            rt.SetComputePipelineState(enc, _psoKMeansAssign);
            rt.SetBuffer(enc, bufS, 0, 0);
            rt.SetBuffer(enc, bufC, 0, 1);
            rt.SetBuffer(enc, bufA, 0, 2);
            rt.SetBytes(enc, AsBytes(in p), 3);

            uint gridGroups = (uint)((n + DefaultBlock1D - 1) / DefaultBlock1D);
            rt.DispatchThreadgroups(enc, MTLSize.Create1D(gridGroups), MTLSize.Create1D(DefaultBlock1D));
            rt.EndEncoding(enc);
            rt.ReleaseObject(enc); enc = 0;

            rt.Commit(cmdBuf);
            rt.WaitUntilCompleted(cmdBuf);

            new ReadOnlySpan<int>((void*)rt.GetBufferContents(bufA), n).CopyTo(assignments);
        }
        finally
        {
            if (enc != 0) rt.ReleaseObject(enc);
            if (cmdBuf != 0) rt.ReleaseObject(cmdBuf);
            if (bufA != 0) rt.ReleaseObject(bufA);
            if (bufC != 0) rt.ReleaseObject(bufC);
            if (bufS != 0) rt.ReleaseObject(bufS);
        }
    }

    public IGpuKMeansSession CreateKMeansSession(ReadOnlySpan<float> samples, int n, int k, int d)
    {
        IMetalRuntime rt = EnsureReadyOrThrow();
        if (!OperatingSystem.IsMacOS())
            throw new PlatformNotSupportedException("Apple Metal backend is only supported on macOS.");
        return CreateKMeansSessionOnMacOS(rt, samples, n, k, d);
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private IGpuKMeansSession CreateKMeansSessionOnMacOS(IMetalRuntime rt, ReadOnlySpan<float> samples, int n, int k, int d)
        => new MetalKMeansSession(this, rt, samples, n, k, d);

    public IGpuGbdtSession CreateGbdtSession(byte[][] trBins, int nRows, int nFeat)
    {
        IMetalRuntime rt = EnsureReadyOrThrow();
        if (!OperatingSystem.IsMacOS())
            throw new PlatformNotSupportedException("Apple Metal backend is only supported on macOS.");
        return CreateGbdtSessionOnMacOS(rt, trBins, nRows, nFeat);
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private IGpuGbdtSession CreateGbdtSessionOnMacOS(IMetalRuntime rt, byte[][] trBins, int nRows, int nFeat)
        => new MetalGbdtSession(this, rt, trBins, nRows, nFeat);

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
        IMetalRuntime rt = EnsureReadyOrThrow();
        if (nRows <= 0 || nLeaves <= 0 || condFeat.Length == 0) return;
        if (!OperatingSystem.IsMacOS()) return;
        ComputeTreeShapLeafOnMacOS(rt, samples, nRows, nCols, nLeaves, leafCondStart, leafCondLen, leafValues,
            condFeat, condMin, condMax, condAllowNan, condQ, shapWeights, outShap);
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void ComputeTreeShapLeafOnMacOS(
        IMetalRuntime rt,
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
        int outCount = checked(nRows * nCols);
        nuint bytesOut = checked((nuint)((long)outCount * sizeof(float)));

        IntPtr bufSamples = 0, bufStart = 0, bufLen = 0, bufLeafVal = 0;
        IntPtr bufFeat = 0, bufMin = 0, bufMax = 0, bufNan = 0, bufQ = 0, bufWeights = 0, bufOut = 0;
        IntPtr cmdBuf = 0, enc = 0;
        try
        {
            bufSamples = rt.CreateSharedBufferWithBytes(_device, MemoryMarshal.AsBytes(samples.Slice(0, outCount)));
            bufStart = rt.CreateSharedBufferWithBytes(_device, MemoryMarshal.AsBytes(leafCondStart.Slice(0, nLeaves)));
            bufLen = rt.CreateSharedBufferWithBytes(_device, MemoryMarshal.AsBytes(leafCondLen.Slice(0, nLeaves)));
            bufLeafVal = rt.CreateSharedBufferWithBytes(_device, MemoryMarshal.AsBytes(leafValues.Slice(0, nLeaves)));
            bufFeat = rt.CreateSharedBufferWithBytes(_device, MemoryMarshal.AsBytes(condFeat));
            bufMin = rt.CreateSharedBufferWithBytes(_device, MemoryMarshal.AsBytes(condMin));
            bufMax = rt.CreateSharedBufferWithBytes(_device, MemoryMarshal.AsBytes(condMax));
            bufNan = rt.CreateSharedBufferWithBytes(_device, condAllowNan);
            bufQ = rt.CreateSharedBufferWithBytes(_device, MemoryMarshal.AsBytes(condQ));
            bufWeights = rt.CreateSharedBufferWithBytes(_device, MemoryMarshal.AsBytes(shapWeights));
            bufOut = rt.CreateSharedBuffer(_device, bytesOut);
            new Span<byte>((void*)rt.GetBufferContents(bufOut), (int)bytesOut).Clear();

            var p = new TreeShapParams((uint)nRows, (uint)nCols, (uint)nLeaves);
            cmdBuf = rt.CreateCommandBuffer(_queue);
            enc = rt.CreateComputeCommandEncoder(cmdBuf);
            rt.SetComputePipelineState(enc, _psoTreeShapLeaf);
            rt.SetBuffer(enc, bufSamples, 0, 0);
            rt.SetBuffer(enc, bufStart, 0, 1);
            rt.SetBuffer(enc, bufLen, 0, 2);
            rt.SetBuffer(enc, bufLeafVal, 0, 3);
            rt.SetBuffer(enc, bufFeat, 0, 4);
            rt.SetBuffer(enc, bufMin, 0, 5);
            rt.SetBuffer(enc, bufMax, 0, 6);
            rt.SetBuffer(enc, bufNan, 0, 7);
            rt.SetBuffer(enc, bufQ, 0, 8);
            rt.SetBuffer(enc, bufWeights, 0, 9);
            rt.SetBuffer(enc, bufOut, 0, 10);
            rt.SetBytes(enc, AsBytes(in p), 11);

            ulong totalWork = (ulong)nRows * (ulong)nLeaves;
            uint gridGroups = (uint)((totalWork + DefaultBlock1D - 1) / DefaultBlock1D);
            rt.DispatchThreadgroups(enc, MTLSize.Create1D(gridGroups), MTLSize.Create1D(DefaultBlock1D));
            rt.EndEncoding(enc);
            rt.ReleaseObject(enc); enc = 0;

            rt.Commit(cmdBuf);
            rt.WaitUntilCompleted(cmdBuf);

            new ReadOnlySpan<float>((void*)rt.GetBufferContents(bufOut), outCount).CopyTo(outShap);
        }
        finally
        {
            if (enc != 0) rt.ReleaseObject(enc);
            if (cmdBuf != 0) rt.ReleaseObject(cmdBuf);
            if (bufOut != 0) rt.ReleaseObject(bufOut);
            if (bufWeights != 0) rt.ReleaseObject(bufWeights);
            if (bufQ != 0) rt.ReleaseObject(bufQ);
            if (bufNan != 0) rt.ReleaseObject(bufNan);
            if (bufMax != 0) rt.ReleaseObject(bufMax);
            if (bufMin != 0) rt.ReleaseObject(bufMin);
            if (bufFeat != 0) rt.ReleaseObject(bufFeat);
            if (bufLeafVal != 0) rt.ReleaseObject(bufLeafVal);
            if (bufLen != 0) rt.ReleaseObject(bufLen);
            if (bufStart != 0) rt.ReleaseObject(bufStart);
            if (bufSamples != 0) rt.ReleaseObject(bufSamples);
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
        IMetalRuntime rt = EnsureReadyOrThrow();
        if (nQueries <= 0 || nCorpus <= 0 || d <= 0) return;
        if (!OperatingSystem.IsMacOS()) return;
        ComputeKnnDistSqOnMacOS(rt, queries, corpus, outDistSq, nQueries, nCorpus, d, queryOffset);
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void ComputeKnnDistSqOnMacOS(
        IMetalRuntime rt,
        ReadOnlySpan<float> queries,
        ReadOnlySpan<float> corpus,
        Span<float> outDistSq,
        int nQueries,
        int nCorpus,
        int d,
        int queryOffset)
    {
        int qLen = checked((queryOffset + nQueries) * d);
        int cLen = checked(nCorpus * d);
        int outLen = checked(nQueries * nCorpus);
        nuint bytesQ = checked((nuint)((long)qLen * sizeof(float)));
        nuint bytesC = checked((nuint)((long)cLen * sizeof(float)));
        nuint bytesOut = checked((nuint)((long)outLen * sizeof(float)));

        bool useCache = ((long)bytesQ + (long)bytesC + (long)bytesOut) <= MaxKnnCacheBytes;

        if (useCache)
        {
            lock (_knnCacheLock)
            {
                IntPtr cmdBuf = 0, enc = 0;
                try
                {
                    if (_knnBufQ == 0 || _knnCapQ < bytesQ)
                    {
                        ReleaseIfNonZero(rt, ref _knnBufQ);
                        _knnBufQ = rt.CreateSharedBuffer(_device, bytesQ);
                        _knnCapQ = bytesQ;
                    }
                    if (_knnBufC == 0 || _knnCapC < bytesC)
                    {
                        ReleaseIfNonZero(rt, ref _knnBufC);
                        _knnBufC = rt.CreateSharedBuffer(_device, bytesC);
                        _knnCapC = bytesC;
                    }
                    if (_knnBufOut == 0 || _knnCapOut < bytesOut)
                    {
                        ReleaseIfNonZero(rt, ref _knnBufOut);
                        _knnBufOut = rt.CreateSharedBuffer(_device, bytesOut);
                        _knnCapOut = bytesOut;
                    }

                    // Keep total cached bytes within hard cap.
                    if ((long)(_knnCapQ + _knnCapC + _knnCapOut) > MaxKnnCacheBytes)
                    {
                        ReleaseIfNonZero(rt, ref _knnBufQ); _knnCapQ = 0;
                        ReleaseIfNonZero(rt, ref _knnBufC); _knnCapC = 0;
                        ReleaseIfNonZero(rt, ref _knnBufOut); _knnCapOut = 0;
                        _knnBufQ = rt.CreateSharedBuffer(_device, bytesQ); _knnCapQ = bytesQ;
                        _knnBufC = rt.CreateSharedBuffer(_device, bytesC); _knnCapC = bytesC;
                        _knnBufOut = rt.CreateSharedBuffer(_device, bytesOut); _knnCapOut = bytesOut;
                    }

                    queries.Slice(0, qLen).CopyTo(new Span<float>((void*)rt.GetBufferContents(_knnBufQ), qLen));
                    corpus.Slice(0, cLen).CopyTo(new Span<float>((void*)rt.GetBufferContents(_knnBufC), cLen));

                    var p = new KnnParams((uint)nQueries, (uint)nCorpus, (uint)d, (uint)queryOffset);
                    cmdBuf = rt.CreateCommandBuffer(_queue);
                    enc = rt.CreateComputeCommandEncoder(cmdBuf);
                    rt.SetComputePipelineState(enc, _psoKnnDistSq);
                    rt.SetBuffer(enc, _knnBufQ, 0, 0);
                    rt.SetBuffer(enc, _knnBufC, 0, 1);
                    rt.SetBuffer(enc, _knnBufOut, 0, 2);
                    rt.SetBytes(enc, AsBytes(in p), 3);

                    uint gridX = (uint)((nCorpus + KnnBlockTile - 1) / KnnBlockTile);
                    uint gridY = (uint)((nQueries + KnnBlockTile - 1) / KnnBlockTile);
                    rt.DispatchThreadgroups(enc, MTLSize.Create2D(gridX, gridY), MTLSize.Create2D(KnnTileDim, KnnTileDim));
                    rt.EndEncoding(enc);
                    rt.ReleaseObject(enc); enc = 0;

                    rt.Commit(cmdBuf);
                    rt.WaitUntilCompleted(cmdBuf);

                    new ReadOnlySpan<float>((void*)rt.GetBufferContents(_knnBufOut), outLen).CopyTo(outDistSq);
                    return;
                }
                finally
                {
                    if (enc != 0) rt.ReleaseObject(enc);
                    if (cmdBuf != 0) rt.ReleaseObject(cmdBuf);
                }
            }
        }

        IntPtr bufQ = 0, bufC = 0, bufOut = 0, cmdBufT = 0, encT = 0;
        try
        {
            bufQ = rt.CreateSharedBufferWithBytes(_device, MemoryMarshal.AsBytes(queries.Slice(0, qLen)));
            bufC = rt.CreateSharedBufferWithBytes(_device, MemoryMarshal.AsBytes(corpus.Slice(0, cLen)));
            bufOut = rt.CreateSharedBuffer(_device, bytesOut);

            var p = new KnnParams((uint)nQueries, (uint)nCorpus, (uint)d, (uint)queryOffset);
            cmdBufT = rt.CreateCommandBuffer(_queue);
            encT = rt.CreateComputeCommandEncoder(cmdBufT);
            rt.SetComputePipelineState(encT, _psoKnnDistSq);
            rt.SetBuffer(encT, bufQ, 0, 0);
            rt.SetBuffer(encT, bufC, 0, 1);
            rt.SetBuffer(encT, bufOut, 0, 2);
            rt.SetBytes(encT, AsBytes(in p), 3);

            uint gridX = (uint)((nCorpus + KnnBlockTile - 1) / KnnBlockTile);
            uint gridY = (uint)((nQueries + KnnBlockTile - 1) / KnnBlockTile);
            rt.DispatchThreadgroups(encT, MTLSize.Create2D(gridX, gridY), MTLSize.Create2D(KnnTileDim, KnnTileDim));
            rt.EndEncoding(encT);
            rt.ReleaseObject(encT); encT = 0;

            rt.Commit(cmdBufT);
            rt.WaitUntilCompleted(cmdBufT);

            new ReadOnlySpan<float>((void*)rt.GetBufferContents(bufOut), outLen).CopyTo(outDistSq);
        }
        finally
        {
            if (encT != 0) rt.ReleaseObject(encT);
            if (cmdBufT != 0) rt.ReleaseObject(cmdBufT);
            if (bufOut != 0) rt.ReleaseObject(bufOut);
            if (bufC != 0) rt.ReleaseObject(bufC);
            if (bufQ != 0) rt.ReleaseObject(bufQ);
        }
    }

    [SupportedOSPlatform("macos")]
    private sealed class MetalKMeansSession : IGpuKMeansSession
    {
        private readonly MetalMlBackend _backend;
        private readonly IMetalRuntime _rt;
        private readonly int _n, _k, _d;
        private readonly IntPtr _bufSamples, _bufCentroids, _bufAssignments, _bufSums, _bufCounts;
        private bool _disposed;

        public MetalKMeansSession(MetalMlBackend backend, IMetalRuntime rt, ReadOnlySpan<float> samples, int n, int k, int d)
        {
            _backend = backend;
            _rt = rt;
            _n = n;
            _k = k;
            _d = d;

            nuint bytesC = checked((nuint)((long)k * d * sizeof(float)));
            nuint bytesA = checked((nuint)((long)n * sizeof(int)));
            nuint bytesCnt = checked((nuint)((long)k * sizeof(int)));

            try
            {
                _bufSamples = rt.CreateSharedBufferWithBytes(backend._device, MemoryMarshal.AsBytes(samples.Slice(0, n * d)));
                _bufCentroids = rt.CreateSharedBuffer(backend._device, bytesC);
                _bufAssignments = rt.CreateSharedBuffer(backend._device, bytesA);
                _bufSums = rt.CreateSharedBuffer(backend._device, bytesC);
                _bufCounts = rt.CreateSharedBuffer(backend._device, bytesCnt);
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
            int cLen = checked(_k * _d);
            centroids.Slice(0, cLen).CopyTo(new Span<float>((void*)_rt.GetBufferContents(_bufCentroids), cLen));

            IntPtr cmdBuf = 0, enc = 0;
            try
            {
                var p = new KMeansParams((uint)_n, (uint)_k, (uint)_d);
                cmdBuf = _rt.CreateCommandBuffer(_backend._queue);
                enc = _rt.CreateComputeCommandEncoder(cmdBuf);
                _rt.SetComputePipelineState(enc, _backend._psoKMeansAssign);
                _rt.SetBuffer(enc, _bufSamples, 0, 0);
                _rt.SetBuffer(enc, _bufCentroids, 0, 1);
                _rt.SetBuffer(enc, _bufAssignments, 0, 2);
                _rt.SetBytes(enc, AsBytes(in p), 3);

                uint gridGroups = (uint)((_n + DefaultBlock1D - 1) / DefaultBlock1D);
                _rt.DispatchThreadgroups(enc, MTLSize.Create1D(gridGroups), MTLSize.Create1D(DefaultBlock1D));
                _rt.EndEncoding(enc);
                _rt.ReleaseObject(enc); enc = 0;

                _rt.Commit(cmdBuf);
                _rt.WaitUntilCompleted(cmdBuf);

                new ReadOnlySpan<int>((void*)_rt.GetBufferContents(_bufAssignments), _n).CopyTo(assignments);
            }
            finally
            {
                if (enc != 0) _rt.ReleaseObject(enc);
                if (cmdBuf != 0) _rt.ReleaseObject(cmdBuf);
            }
        }

        public void Reduce(ReadOnlySpan<int> assignments, Span<float> centroidSums, Span<int> clusterCounts)
        {
            _backend.EnsureReadyOrThrow();
            if (assignments.Length < _n)
                throw new ArgumentException($"Assignments span ({assignments.Length}) is smaller than sample count ({_n}).", nameof(assignments));
            int cLen = checked(_k * _d);
            if (centroidSums.Length < cLen)
                throw new ArgumentException($"Centroid sums span ({centroidSums.Length}) is smaller than {cLen}.", nameof(centroidSums));
            if (clusterCounts.Length < _k)
                throw new ArgumentException($"Cluster counts span ({clusterCounts.Length}) is smaller than {_k}.", nameof(clusterCounts));

            assignments.Slice(0, _n).CopyTo(new Span<int>((void*)_rt.GetBufferContents(_bufAssignments), _n));
            new Span<float>((void*)_rt.GetBufferContents(_bufSums), cLen).Clear();
            new Span<int>((void*)_rt.GetBufferContents(_bufCounts), _k).Clear();

            IntPtr cmdBuf = 0, enc = 0;
            try
            {
                var p = new KMeansParams((uint)_n, (uint)_k, (uint)_d);
                cmdBuf = _rt.CreateCommandBuffer(_backend._queue);
                enc = _rt.CreateComputeCommandEncoder(cmdBuf);
                _rt.SetComputePipelineState(enc, _backend._psoKMeansReduce);
                _rt.SetBuffer(enc, _bufSamples, 0, 0);
                _rt.SetBuffer(enc, _bufAssignments, 0, 1);
                _rt.SetBuffer(enc, _bufSums, 0, 2);
                _rt.SetBuffer(enc, _bufCounts, 0, 3);
                _rt.SetBytes(enc, AsBytes(in p), 4);

                uint gridGroups = (uint)Math.Clamp((_n + DefaultBlock1D - 1) / DefaultBlock1D, 1, Math.Max(1, _backend.MultiprocessorCount * 8));
                _rt.DispatchThreadgroups(enc, MTLSize.Create1D(gridGroups), MTLSize.Create1D(DefaultBlock1D));
                _rt.EndEncoding(enc);
                _rt.ReleaseObject(enc); enc = 0;

                _rt.Commit(cmdBuf);
                _rt.WaitUntilCompleted(cmdBuf);

                new ReadOnlySpan<float>((void*)_rt.GetBufferContents(_bufSums), cLen).CopyTo(centroidSums);
                new ReadOnlySpan<int>((void*)_rt.GetBufferContents(_bufCounts), _k).CopyTo(clusterCounts);
            }
            finally
            {
                if (enc != 0) _rt.ReleaseObject(enc);
                if (cmdBuf != 0) _rt.ReleaseObject(cmdBuf);
            }
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            if (_bufCounts != 0) _rt.ReleaseObject(_bufCounts);
            if (_bufSums != 0) _rt.ReleaseObject(_bufSums);
            if (_bufAssignments != 0) _rt.ReleaseObject(_bufAssignments);
            if (_bufCentroids != 0) _rt.ReleaseObject(_bufCentroids);
            if (_bufSamples != 0) _rt.ReleaseObject(_bufSamples);
        }
    }

    [SupportedOSPlatform("macos")]
    private sealed class MetalGbdtSession : IGpuGbdtSession
    {
        private readonly MetalMlBackend _backend;
        private readonly IMetalRuntime _rt;
        private readonly int _nRows;
        private readonly IntPtr[] _bufBins;
        private readonly IntPtr _bufGrad, _bufHess, _bufOrder, _bufOutG, _bufOutH, _bufOutC;
        private bool _disposed;

        public MetalGbdtSession(MetalMlBackend backend, IMetalRuntime rt, byte[][] trBins, int nRows, int nFeat)
        {
            _backend = backend;
            _rt = rt;
            _nRows = nRows;
            _bufBins = new IntPtr[nFeat];

            try
            {
                for (int f = 0; f < nFeat; f++)
                {
                    _bufBins[f] = rt.CreateSharedBufferWithBytes(backend._device, trBins[f].AsSpan(0, nRows));
                }

                nuint fBytes = checked((nuint)((long)nRows * sizeof(float)));
                nuint iBytes = checked((nuint)((long)nRows * sizeof(int)));
                _bufGrad = rt.CreateSharedBuffer(backend._device, fBytes);
                _bufHess = rt.CreateSharedBuffer(backend._device, fBytes);
                _bufOrder = rt.CreateSharedBuffer(backend._device, iBytes);
                _bufOutG = rt.CreateSharedBuffer(backend._device, 256 * sizeof(float));
                _bufOutH = rt.CreateSharedBuffer(backend._device, 256 * sizeof(float));
                _bufOutC = rt.CreateSharedBuffer(backend._device, 256 * sizeof(int));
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
            grad.Slice(0, _nRows).CopyTo(new Span<float>((void*)_rt.GetBufferContents(_bufGrad), _nRows));
            hess.Slice(0, _nRows).CopyTo(new Span<float>((void*)_rt.GetBufferContents(_bufHess), _nRows));
            sampleOrder.Slice(0, Math.Min(_nRows, sampleOrder.Length))
                .CopyTo(new Span<int>((void*)_rt.GetBufferContents(_bufOrder), _nRows));
        }

        public void BuildHistogram(int featureIndex, int offset, int count, Span<float> outBinG, Span<float> outBinH, Span<int> outBinC)
        {
            _backend.EnsureReadyOrThrow();
            new Span<float>((void*)_rt.GetBufferContents(_bufOutG), 256).Clear();
            new Span<float>((void*)_rt.GetBufferContents(_bufOutH), 256).Clear();
            new Span<int>((void*)_rt.GetBufferContents(_bufOutC), 256).Clear();

            if (count <= 0)
            {
                outBinG.Slice(0, 256).Clear();
                outBinH.Slice(0, 256).Clear();
                outBinC.Slice(0, 256).Clear();
                return;
            }

            IntPtr cmdBuf = 0, enc = 0;
            try
            {
                var p = new GbdtHistParams((uint)offset, (uint)count);
                cmdBuf = _rt.CreateCommandBuffer(_backend._queue);
                enc = _rt.CreateComputeCommandEncoder(cmdBuf);
                _rt.SetComputePipelineState(enc, _backend._psoGbdtHist);
                _rt.SetBuffer(enc, _bufBins[featureIndex], 0, 0);
                _rt.SetBuffer(enc, _bufGrad, 0, 1);
                _rt.SetBuffer(enc, _bufHess, 0, 2);
                _rt.SetBuffer(enc, _bufOrder, 0, 3);
                _rt.SetBuffer(enc, _bufOutG, 0, 4);
                _rt.SetBuffer(enc, _bufOutH, 0, 5);
                _rt.SetBuffer(enc, _bufOutC, 0, 6);
                _rt.SetBytes(enc, AsBytes(in p), 7);

                uint gridGroups = (uint)Math.Clamp((count + DefaultBlock1D - 1) / DefaultBlock1D, 1, Math.Max(1, _backend.MultiprocessorCount * 8));
                _rt.DispatchThreadgroups(enc, MTLSize.Create1D(gridGroups), MTLSize.Create1D(DefaultBlock1D));
                _rt.EndEncoding(enc);
                _rt.ReleaseObject(enc); enc = 0;

                _rt.Commit(cmdBuf);
                _rt.WaitUntilCompleted(cmdBuf);

                new ReadOnlySpan<float>((void*)_rt.GetBufferContents(_bufOutG), 256).CopyTo(outBinG);
                new ReadOnlySpan<float>((void*)_rt.GetBufferContents(_bufOutH), 256).CopyTo(outBinH);
                new ReadOnlySpan<int>((void*)_rt.GetBufferContents(_bufOutC), 256).CopyTo(outBinC);
            }
            finally
            {
                if (enc != 0) _rt.ReleaseObject(enc);
                if (cmdBuf != 0) _rt.ReleaseObject(cmdBuf);
            }
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            for (int f = 0; f < _bufBins.Length; f++)
            {
                if (_bufBins[f] != 0) _rt.ReleaseObject(_bufBins[f]);
            }
            if (_bufGrad != 0) _rt.ReleaseObject(_bufGrad);
            if (_bufHess != 0) _rt.ReleaseObject(_bufHess);
            if (_bufOrder != 0) _rt.ReleaseObject(_bufOrder);
            if (_bufOutG != 0) _rt.ReleaseObject(_bufOutG);
            if (_bufOutH != 0) _rt.ReleaseObject(_bufOutH);
            if (_bufOutC != 0) _rt.ReleaseObject(_bufOutC);
        }
    }
}
