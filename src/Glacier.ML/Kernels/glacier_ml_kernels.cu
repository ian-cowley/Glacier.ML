#include "hip_compat.cuh"
#include <math.h>
#include <stddef.h>

#define TREESHAP_MAX_PATH_FEATS 32

extern "C" __global__ void vector_add_fp32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    uint64_t count)
{
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < count)
    {
        c[tid] = a[tid] + b[tid];
    }
}

extern "C" __global__ void vector_fma_fp32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    float scalar,
    uint64_t count)
{
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < count)
    {
        c[tid] = fmaf(a[tid], scalar, b[tid]);
    }
}

extern "C" __global__ void kmeans_assign_fp32(
    const float* __restrict__ samples,
    const float* __restrict__ centroids,
    int32_t* __restrict__ assignments,
    uint64_t n,
    uint32_t k,
    uint32_t d)
{
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n || k == 0)
    {
        return;
    }

    const float* x = samples + (size_t)tid * d;
    int32_t bestCluster = 0;
    float bestDist = 3.402823466e+38f;

    for (uint32_t c = 0; c < k; c++)
    {
        const float* cent = centroids + (size_t)c * d;
        float dist = 0.0f;
        uint32_t j = 0;
        for (; j + 3 < d; j += 4)
        {
            float d0 = x[j + 0] - cent[j + 0];
            float d1 = x[j + 1] - cent[j + 1];
            float d2 = x[j + 2] - cent[j + 2];
            float d3 = x[j + 3] - cent[j + 3];
            dist = fmaf(d0, d0, dist);
            dist = fmaf(d1, d1, dist);
            dist = fmaf(d2, d2, dist);
            dist = fmaf(d3, d3, dist);
        }
        for (; j < d; j++)
        {
            float dj = x[j] - cent[j];
            dist = fmaf(dj, dj, dist);
        }
        if (dist < bestDist)
        {
            bestDist = dist;
            bestCluster = (int32_t)c;
        }
    }

    assignments[tid] = bestCluster;
}

extern "C" __global__ void kmeans_reduce_fp32(
    const float* __restrict__ samples,
    const int32_t* __restrict__ assignments,
    float* __restrict__ centroidSums,
    int32_t* __restrict__ clusterCounts,
    uint64_t n,
    uint32_t k,
    uint32_t d)
{
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;

    for (uint64_t r = tid; r < n; r += stride)
    {
        int32_t c = assignments[r];
        if ((uint32_t)c < k)
        {
            atomicAdd(&clusterCounts[c], 1);
            const float* x = samples + (size_t)r * d;
            float* dst = centroidSums + (size_t)c * d;
            for (uint32_t j = 0; j < d; j++)
            {
                atomicAdd(&dst[j], x[j]);
            }
        }
    }
}

extern "C" __global__ void gbdt_hist_fp32(
    const uint8_t* __restrict__ colBins,
    const float* __restrict__ grad,
    const float* __restrict__ hess,
    const int32_t* __restrict__ sampleOrder,
    uint32_t offset,
    uint32_t count,
    float* __restrict__ outBinG,
    float* __restrict__ outBinH,
    int32_t* __restrict__ outBinC)
{
    __shared__ float s_g[256];
    __shared__ float s_h[256];
    __shared__ int32_t s_c[256];

    uint32_t tid = threadIdx.x;
    if (tid < 256)
    {
        s_g[tid] = 0.0f;
        s_h[tid] = 0.0f;
        s_c[tid] = 0;
    }
    __syncthreads();

    uint64_t globalIdx = (uint64_t)blockIdx.x * blockDim.x + tid;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;

    for (uint64_t i = globalIdx; i < count; i += stride)
    {
        int32_t row = sampleOrder[offset + (uint32_t)i];
        uint8_t b = colBins[row];
        atomicAdd(&s_g[b], grad[row]);
        atomicAdd(&s_h[b], hess[row]);
        atomicAdd(&s_c[b], 1);
    }
    __syncthreads();

    if (tid < 256)
    {
        if (s_c[tid] != 0)
        {
            atomicAdd(&outBinG[tid], s_g[tid]);
            atomicAdd(&outBinH[tid], s_h[tid]);
            atomicAdd(&outBinC[tid], s_c[tid]);
        }
    }
}

extern "C" __global__ void knn_dist_sq_fp32(
    const float* __restrict__ queries,
    const float* __restrict__ corpus,
    float* __restrict__ outDistSq,
    uint32_t nQueries,
    uint32_t nCorpus,
    uint32_t d,
    uint32_t queryOffset)
{
    __shared__ float s_q[16][16];
    __shared__ float s_c[16][16];

    uint32_t tx = threadIdx.x;
    uint32_t ty = threadIdx.y;
    uint32_t qIdx = blockIdx.y * 16u + ty;
    uint32_t cIdx = blockIdx.x * 16u + tx;

    float acc = 0.0f;
    for (uint32_t baseD = 0; baseD < d; baseD += 16u)
    {
        uint32_t qCol = baseD + tx;
        uint32_t cCol = baseD + ty;
        s_q[ty][tx] = (qIdx < nQueries && qCol < d) ? queries[(size_t)(queryOffset + qIdx) * d + qCol] : 0.0f;
        s_c[ty][tx] = (cIdx < nCorpus && cCol < d) ? corpus[(size_t)cIdx * d + cCol] : 0.0f;
        __syncthreads();

        if (qIdx < nQueries && cIdx < nCorpus)
        {
            uint32_t kEnd = (d - baseD < 16u) ? (d - baseD) : 16u;
            for (uint32_t k = 0; k < kEnd; k++)
            {
                float diff = s_q[ty][k] - s_c[k][tx];
                acc = fmaf(diff, diff, acc);
            }
        }
        __syncthreads();
    }

    if (qIdx < nQueries && cIdx < nCorpus)
    {
        outDistSq[(size_t)qIdx * nCorpus + cIdx] = acc;
    }
}

// Exact Leaf-Path Linear TreeSHAP kernel.
// Each leaf l has a pre-flattened list of K unique feature conditions [condStart[l], condStart[l] + condLen[l]):
//   condFeat[c]     : feature index
//   condMin[c]      : exclusive lower bound (-inf if unbounded)
//   condMax[c]      : inclusive upper bound (+inf if unbounded)
//   condAllowNan[c] : 1 if NaN satisfies this leaf's path for condFeat[c], 0 otherwise
//   condQ[c]        : product of node cover fractions along edges testing condFeat[c]
//   leafValues[l]   : scaled leaf output value
//   shapWeights[offset(K) + m] : 1.0f / (K * C(K - 1, m)) precomputed on host
extern "C" __global__ void treeshap_leaf_fp32(
    const float* __restrict__ samples,
    uint32_t nRows,
    uint32_t nCols,
    uint32_t nLeaves,
    const int32_t* __restrict__ leafCondStart,
    const int32_t* __restrict__ leafCondLen,
    const float* __restrict__ leafValues,
    const int32_t* __restrict__ condFeat,
    const float* __restrict__ condMin,
    const float* __restrict__ condMax,
    const uint8_t* __restrict__ condAllowNan,
    const float* __restrict__ condQ,
    const float* __restrict__ shapWeights,
    float* __restrict__ outShap)
{
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t totalWork = (uint64_t)nRows * nLeaves;
    if (tid >= totalWork)
    {
        return;
    }

    uint32_t row = (uint32_t)(tid / nLeaves);
    uint32_t leaf = (uint32_t)(tid % nLeaves);

    int32_t k = leafCondLen[leaf];
    if (k <= 0 || k > TREESHAP_MAX_PATH_FEATS)
    {
        return;
    }

    int32_t cStart = leafCondStart[leaf];
    const float* x = samples + (size_t)row * nCols;

    float poly[TREESHAP_MAX_PATH_FEATS + 1];
    poly[0] = 1.0f;
    for (int32_t m = 1; m <= k; m++)
    {
        poly[m] = 0.0f;
    }

    uint32_t sMask = 0u;
    for (int32_t i = 0; i < k; i++)
    {
        int32_t idx = cStart + i;
        float v = x[condFeat[idx]];
        bool sat = isnan(v)
            ? (condAllowNan[idx] != 0)
            : (v > condMin[idx] && v <= condMax[idx]);
        float s = sat ? 1.0f : 0.0f;
        if (sat)
        {
            sMask |= (1u << i);
        }
        float q = condQ[idx];

        // poly(z) *= (q + s * z)
        for (int32_t m = i + 1; m >= 1; m--)
        {
            poly[m] = q * poly[m] + s * poly[m - 1];
        }
        poly[0] *= q;
    }

    float vLeaf = leafValues[leaf];
    int32_t wOff = (k * (k - 1)) / 2;
    float* rowOut = outShap + (size_t)row * nCols;

    for (int32_t i = 0; i < k; i++)
    {
        int32_t idx = cStart + i;
        float q = condQ[idx];
        bool sat = ((sMask >> i) & 1u) != 0u;
        float s = sat ? 1.0f : 0.0f;
        float sumW = 0.0f;

        if (sat)
        {
            // Synthetic division by (z + q) from highest degree down: no division by q
            float cNext = poly[k];
            sumW += cNext * shapWeights[wOff + (k - 1)];
            for (int32_t m = k - 2; m >= 0; m--)
            {
                cNext = poly[m + 1] - q * cNext;
                sumW += cNext * shapWeights[wOff + m];
            }
        }
        else if (q > 0.0f)
        {
            // s == 0: division by constant q (zero subtraction)
            float invQ = 1.0f / q;
            for (int32_t m = 0; m < k; m++)
            {
                sumW += (poly[m] * invQ) * shapWeights[wOff + m];
            }
        }

        float phi = vLeaf * (s - q) * sumW;
        if (phi != 0.0f)
        {
            atomicAdd(&rowOut[condFeat[idx]], phi);
        }
    }
}
