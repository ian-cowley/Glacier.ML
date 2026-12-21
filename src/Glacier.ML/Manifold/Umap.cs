using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using Glacier.ML.Clustering;
using Glacier.ML.Compute;
using Glacier.ML.Core;
using Glacier.ML.Decomposition;

namespace Glacier.ML.Manifold;

/// <summary>
/// Uniform Manifold Approximation and Projection (UMAP) non-linear dimensionality reduction
/// using NN-Descent / GPU k-NN graph construction, fuzzy simplicial set edge weights,
/// PCA-initialized layout, and negative-sampled stochastic gradient descent.
/// </summary>
public sealed class Umap
{
    private readonly int _nComponents;
    private readonly int _nNeighbors;
    private readonly float _minDist;
    private readonly int _nEpochs;
    private readonly float _learningRate;
    private readonly int _negativeSampleRate;
    private readonly int _seed;
    private readonly GpuTarget _target;

    public int NComponents => _nComponents;
    public int NNeighbors => _nNeighbors;
    public float[] Embedding { get; private set; } = Array.Empty<float>();

    public Umap(
        int nComponents = 2,
        int nNeighbors = 15,
        float minDist = 0.1f,
        int nEpochs = 200,
        float learningRate = 1.0f,
        int negativeSampleRate = 5,
        int seed = 42,
        GpuTarget target = GpuTarget.Auto)
    {
        if (nComponents <= 0) throw new ArgumentOutOfRangeException(nameof(nComponents));
        if (nNeighbors < 2) throw new ArgumentOutOfRangeException(nameof(nNeighbors));
        if (minDist < 0f || !float.IsFinite(minDist)) throw new ArgumentOutOfRangeException(nameof(minDist));
        if (nEpochs <= 0) throw new ArgumentOutOfRangeException(nameof(nEpochs));

        _nComponents = nComponents;
        _nNeighbors = nNeighbors;
        _minDist = minDist;
        _nEpochs = nEpochs;
        _learningRate = learningRate;
        _negativeSampleRate = Math.Max(1, negativeSampleRate);
        _seed = seed;
        _target = target;
    }

    public float[] FitTransform(FeatureMatrix features)
    {
        ArgumentNullException.ThrowIfNull(features);
        int n = features.Rows;
        int d = features.Columns;
        if (n < 3 || d <= 0) throw new ArgumentException("Umap requires at least 3 rows.");

        int k = Math.Min(_nNeighbors, n - 1);
        float[] data = new float[checked(n * d)];
        for (int r = 0; r < n; r++) features.CopyRowTo(r, data.AsSpan(r * d, d));

        // 1. k-NN graph (GPU tiled or NN-Descent)
        int[,] knnIdx = new int[n, k];
        float[,] knnDist = new float[n, k];
        BuildKnnGraph(data, n, d, k, knnIdx, knnDist, _target, _seed);

        // 2. Smooth k-NN distances (rho_i, sigma_i) and symmetrized fuzzy simplicial set edges
        double targetEntropy = Math.Log2(k);
        var edgeMap = new Dictionary<(int u, int v), float>();

        for (int i = 0; i < n; i++)
        {
            float rho = knnDist[i, 0];
            double lo = 1e-5, hi = 1000.0, sigma = 1.0;
            for (int iter = 0; iter < 32; iter++)
            {
                double sum = 0.0;
                for (int j = 0; j < k; j++)
                {
                    double dAdj = Math.Max(0.0, knnDist[i, j] - rho);
                    sum += Math.Exp(-dAdj / sigma);
                }
                if (Math.Abs(sum - targetEntropy) < 1e-4) break;
                if (sum > targetEntropy) hi = sigma;
                else lo = sigma;
                sigma = 0.5 * (lo + hi);
            }

            for (int j = 0; j < k; j++)
            {
                int nb = knnIdx[i, j];
                if (nb < 0 || nb == i) continue;
                float w = (float)Math.Exp(-Math.Max(0.0, knnDist[i, j] - rho) / Math.Max(1e-6, sigma));
                var key = i < nb ? (i, nb) : (nb, i);
                if (!edgeMap.TryGetValue(key, out float prev))
                {
                    edgeMap[key] = w;
                }
                else
                {
                    // Fuzzy union: a + b - a * b
                    edgeMap[key] = prev + w - prev * w;
                }
            }
        }

        // 3. Initialize embedding via RandomizedPCA scaled to [-10, 10]
        float[] emb = new float[n * _nComponents];
        var pca = new RandomizedPCA(_nComponents, oversampling: 4, powerIterations: 1, seed: _seed);
        pca.Fit(features);
        pca.Transform(features, emb);

        float maxAbs = 1e-6f;
        for (int i = 0; i < emb.Length; i++) maxAbs = MathF.Max(maxAbs, MathF.Abs(emb[i]));
        float initScale = 10.0f / maxAbs;
        for (int i = 0; i < emb.Length; i++) emb[i] *= initScale;

        // 4. Optimize layout via negative-sampled SGD (standard UMAP a,b curve approximation)
        float a = 1.5769f;
        float b = 0.8951f - 0.1f * _minDist;

        int edgeCount = edgeMap.Count;
        int[] srcArr = new int[edgeCount];
        int[] dstArr = new int[edgeCount];
        float[] epochsPerSample = new float[edgeCount];
        float[] epochNext = new float[edgeCount];

        float maxW = 1e-6f;
        foreach (var kv in edgeMap) if (kv.Value > maxW) maxW = kv.Value;

        int eIdx = 0;
        foreach (var kv in edgeMap)
        {
            srcArr[eIdx] = kv.Key.u;
            dstArr[eIdx] = kv.Key.v;
            float eps = kv.Value > 0f ? maxW / kv.Value : _nEpochs;
            epochsPerSample[eIdx] = eps;
            epochNext[eIdx] = eps;
            eIdx++;
        }

        var rng = new Random(_seed);
        for (int epoch = 0; epoch < _nEpochs; epoch++)
        {
            float alpha = _learningRate * (1.0f - (float)epoch / _nEpochs);
            if (alpha <= 0f) break;

            for (int e = 0; e < edgeCount; e++)
            {
                if (epochNext[e] > epoch) continue;

                int u = srcArr[e];
                int v = dstArr[e];
                int uOff = u * _nComponents;
                int vOff = v * _nComponents;

                float distSq = 0f;
                for (int c = 0; c < _nComponents; c++)
                {
                    float diff = emb[uOff + c] - emb[vOff + c];
                    distSq += diff * diff;
                }

                if (distSq > 0f)
                {
                    float gradCoeff = (-2.0f * a * b * MathF.Pow(distSq, b - 1.0f)) / (1.0f + a * MathF.Pow(distSq, b));
                    for (int c = 0; c < _nComponents; c++)
                    {
                        float grad = Math.Clamp(gradCoeff * (emb[uOff + c] - emb[vOff + c]), -4f, 4f);
                        emb[uOff + c] += alpha * grad;
                        emb[vOff + c] -= alpha * grad;
                    }
                }

                // Negative samples
                for (int neg = 0; neg < _negativeSampleRate; neg++)
                {
                    int w = rng.Next(n);
                    if (w == u) continue;
                    int wOff = w * _nComponents;
                    float nDistSq = 0f;
                    for (int c = 0; c < _nComponents; c++)
                    {
                        float diff = emb[uOff + c] - emb[wOff + c];
                        nDistSq += diff * diff;
                    }
                    float repGrad = (2.0f * b) / ((0.001f + nDistSq) * (1.0f + a * MathF.Pow(MathF.Max(nDistSq, 1e-6f), b)));
                    for (int c = 0; c < _nComponents; c++)
                    {
                        float grad = Math.Clamp(repGrad * (emb[uOff + c] - emb[wOff + c]), -4f, 4f);
                        emb[uOff + c] += alpha * grad;
                    }
                }

                epochNext[e] += epochsPerSample[e];
            }
        }

        Embedding = emb;
        return emb;
    }

    private static void BuildKnnGraph(
        float[] data,
        int n,
        int d,
        int k,
        int[,] knnIdx,
        float[,] knnDist,
        GpuTarget target,
        int seed)
    {
        if (target is GpuTarget.Nvidia or GpuTarget.Amd or GpuTarget.Metal or GpuTarget.DualGpu ||
            (target == GpuTarget.Auto && (long)n * n * d >= 8_000_000 && n <= 16384 && GpuMlAccelerator.IsGpuAvailable))
        {
            int batch = Math.Min(n, 2048);
            float[] distSqBlock = new float[batch * n];
            float[] dBuf = new float[n];
            int[] idxBuf = new int[n];
            for (int start = 0; start < n; start += batch)
            {
                int qCnt = Math.Min(batch, n - start);
                GpuMlAccelerator.TryComputeKnnDistSq(data, data, distSqBlock, qCnt, n, d, start, target);
                for (int q = 0; q < qCnt; q++)
                {
                    int row = start + q;
                    for (int j = 0; j < n; j++)
                    {
                        dBuf[j] = j == row ? float.PositiveInfinity : distSqBlock[q * n + j];
                        idxBuf[j] = j;
                    }
                    Array.Sort(dBuf, idxBuf);
                    for (int nb = 0; nb < k; nb++)
                    {
                        knnIdx[row, nb] = idxBuf[nb];
                        knnDist[row, nb] = MathF.Sqrt(Math.Max(0f, dBuf[nb]));
                    }
                }
            }
            return;
        }

        // Exact parallel SIMD k-NN for moderate N, or NN-Descent for N > 2500
        if (n <= 2500)
        {
            Parallel.For(0, n, i =>
            {
                float[] dBuf = new float[n];
                int[] idxBuf = new int[n];
                var xi = data.AsSpan(i * d, d);
                for (int j = 0; j < n; j++)
                {
                    dBuf[j] = i == j ? float.PositiveInfinity : KMeansKernels.EuclideanDistanceSquared(xi, data.AsSpan(j * d, d));
                    idxBuf[j] = j;
                }
                Array.Sort(dBuf, idxBuf);
                for (int nb = 0; nb < k; nb++)
                {
                    knnIdx[i, nb] = idxBuf[nb];
                    knnDist[i, nb] = MathF.Sqrt(Math.Max(0f, dBuf[nb]));
                }
            });
            return;
        }

        // NN-Descent (Dong et al.): O(N^1.14) approximate k-NN
        var rng = new Random(seed);
        for (int i = 0; i < n; i++)
        {
            var xi = data.AsSpan(i * d, d);
            for (int nb = 0; nb < k; nb++)
            {
                int cand = rng.Next(n);
                if (cand == i) cand = (cand + 1) % n;
                knnIdx[i, nb] = cand;
                knnDist[i, nb] = KMeansKernels.EuclideanDistanceSquared(xi, data.AsSpan(cand * d, d));
            }
            SortRowHeap(knnIdx, knnDist, i, k);
        }

        var reverse = new List<int>[n];
        for (int iter = 0; iter < 10; iter++)
        {
            for (int i = 0; i < n; i++) reverse[i] = new List<int>(k);
            for (int i = 0; i < n; i++)
                for (int nb = 0; nb < k; nb++) reverse[knnIdx[i, nb]].Add(i);

            int updates = 0;
            for (int i = 0; i < n; i++)
            {
                var pool = new HashSet<int>();
                for (int nb = 0; nb < k; nb++)
                {
                    int u = knnIdx[i, nb];
                    for (int nb2 = 0; nb2 < k; nb2++) pool.Add(knnIdx[u, nb2]);
                    foreach (int r in reverse[u]) pool.Add(r);
                }

                var xi = data.AsSpan(i * d, d);
                foreach (int cand in pool)
                {
                    if (cand == i) continue;
                    float distSq = KMeansKernels.EuclideanDistanceSquared(xi, data.AsSpan(cand * d, d));
                    if (distSq < knnDist[i, k - 1])
                    {
                        bool dup = false;
                        for (int nb = 0; nb < k; nb++) if (knnIdx[i, nb] == cand) { dup = true; break; }
                        if (!dup)
                        {
                            knnIdx[i, k - 1] = cand;
                            knnDist[i, k - 1] = distSq;
                            SortRowHeap(knnIdx, knnDist, i, k);
                            updates++;
                        }
                    }
                }
            }
            if (updates < Math.Max(1, n / 100)) break;
        }

        for (int i = 0; i < n; i++)
            for (int nb = 0; nb < k; nb++) knnDist[i, nb] = MathF.Sqrt(Math.Max(0f, knnDist[i, nb]));
    }

    private static void SortRowHeap(int[,] idx, float[,] dist, int row, int k)
    {
        for (int i = 1; i < k; i++)
        {
            float kd = dist[row, i];
            int ki = idx[row, i];
            int j = i - 1;
            while (j >= 0 && dist[row, j] > kd)
            {
                dist[row, j + 1] = dist[row, j];
                idx[row, j + 1] = idx[row, j];
                j--;
            }
            dist[row, j + 1] = kd;
            idx[row, j + 1] = ki;
        }
    }
}
