using System;
using System.Threading.Tasks;
using Glacier.ML.Clustering;
using Glacier.ML.Compute;
using Glacier.ML.Core;

namespace Glacier.ML.Manifold;

/// <summary>
/// t-Distributed Stochastic Neighbor Embedding (t-SNE) with perplexity calibration,
/// early exaggeration, and momentum gradient descent.
/// </summary>
public sealed class TSne
{
    private readonly int _nComponents;
    private readonly double _perplexity;
    private readonly int _nIterations;
    private readonly double _learningRate;
    private readonly int _seed;
    private readonly GpuTarget _target;

    public float[] Embedding { get; private set; } = Array.Empty<float>();

    public TSne(
        int nComponents = 2,
        double perplexity = 30.0,
        int nIterations = 500,
        double learningRate = 200.0,
        int seed = 42,
        GpuTarget target = GpuTarget.Auto)
    {
        if (nComponents <= 0) throw new ArgumentOutOfRangeException(nameof(nComponents));
        if (perplexity <= 1.0) throw new ArgumentOutOfRangeException(nameof(perplexity));
        if (nIterations <= 0) throw new ArgumentOutOfRangeException(nameof(nIterations));

        _nComponents = nComponents;
        _perplexity = perplexity;
        _nIterations = nIterations;
        _learningRate = learningRate;
        _seed = seed;
        _target = target;
    }

    public float[] FitTransform(FeatureMatrix features)
    {
        ArgumentNullException.ThrowIfNull(features);
        int n = features.Rows;
        int d = features.Columns;
        if (n < 4 || d <= 0) throw new ArgumentException("TSne requires at least 4 rows.");

        float[] data = new float[checked(n * d)];
        for (int r = 0; r < n; r++) features.CopyRowTo(r, data.AsSpan(r * d, d));

        // 1. Pairwise squared distances
        float[] distSq = new float[checked(n * n)];
        if (!GpuMlAccelerator.TryComputeKnnDistSq(data, data, distSq, n, n, d, 0, _target))
        {
            Parallel.For(0, n, i =>
            {
                var xi = data.AsSpan(i * d, d);
                for (int j = i + 1; j < n; j++)
                {
                    float d2 = KMeansKernels.EuclideanDistanceSquared(xi, data.AsSpan(j * d, d));
                    distSq[i * n + j] = d2;
                    distSq[j * n + i] = d2;
                }
            });
        }

        // 2. Compute joint probabilities P_ij with binary search for perplexity
        double targetLogPerp = Math.Log(Math.Min(_perplexity, n - 1));
        double[] pMat = new double[n * n];

        for (int i = 0; i < n; i++)
        {
            double betaMin = 0.0, betaMax = double.PositiveInfinity, beta = 1.0;
            int rowOff = i * n;
            for (int iter = 0; iter < 50; iter++)
            {
                double sumP = 0.0;
                double h = 0.0;
                for (int j = 0; j < n; j++)
                {
                    if (i == j) { pMat[rowOff + j] = 0.0; continue; }
                    double pj = Math.Exp(-distSq[rowOff + j] * beta);
                    pMat[rowOff + j] = pj;
                    sumP += pj;
                }
                if (sumP <= 1e-12) sumP = 1e-12;
                for (int j = 0; j < n; j++)
                {
                    if (i == j) continue;
                    double pj = pMat[rowOff + j] / sumP;
                    pMat[rowOff + j] = pj;
                    if (pj > 1e-12) h -= pj * Math.Log(pj);
                }

                double diff = h - targetLogPerp;
                if (Math.Abs(diff) < 1e-4) break;
                if (diff > 0)
                {
                    betaMin = beta;
                    beta = double.IsInfinity(betaMax) ? beta * 2.0 : 0.5 * (beta + betaMax);
                }
                else
                {
                    betaMax = beta;
                    beta = 0.5 * (beta + betaMin);
                }
            }
        }

        double inv2N = 1.0 / (2.0 * n);
        for (int i = 0; i < n; i++)
        {
            for (int j = i + 1; j < n; j++)
            {
                double sym = Math.Max(1e-12, (pMat[i * n + j] + pMat[j * n + i]) * inv2N);
                pMat[i * n + j] = sym;
                pMat[j * n + i] = sym;
            }
        }

        // 3. Optimize Student-t embedding
        var rng = new Random(_seed);
        double[] y = new double[n * _nComponents];
        double[] dy = new double[n * _nComponents];
        double[] iy = new double[n * _nComponents];
        for (int i = 0; i < y.Length; i++)
        {
            double u1 = Math.Max(1e-12, rng.NextDouble());
            double u2 = rng.NextDouble();
            y[i] = 1e-4 * Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
        }

        double[] qNum = new double[n * n];
        int exagIters = Math.Min(100, _nIterations / 4);

        for (int iter = 0; iter < _nIterations; iter++)
        {
            double exag = iter < exagIters ? 4.0 : 1.0;
            double momentum = iter < exagIters ? 0.5 : 0.8;

            double sumQ = 0.0;
            for (int i = 0; i < n; i++)
            {
                for (int j = i + 1; j < n; j++)
                {
                    double d2 = 0.0;
                    for (int c = 0; c < _nComponents; c++)
                    {
                        double diff = y[i * _nComponents + c] - y[j * _nComponents + c];
                        d2 += diff * diff;
                    }
                    double q = 1.0 / (1.0 + d2);
                    qNum[i * n + j] = q;
                    qNum[j * n + i] = q;
                    sumQ += 2.0 * q;
                }
            }
            if (sumQ <= 1e-12) sumQ = 1e-12;

            Array.Clear(dy);
            for (int i = 0; i < n; i++)
            {
                int iOff = i * _nComponents;
                for (int j = 0; j < n; j++)
                {
                    if (i == j) continue;
                    double qij = qNum[i * n + j] / sumQ;
                    double mult = 4.0 * (exag * pMat[i * n + j] - qij) * qNum[i * n + j];
                    int jOff = j * _nComponents;
                    for (int c = 0; c < _nComponents; c++)
                    {
                        dy[iOff + c] += mult * (y[iOff + c] - y[jOff + c]);
                    }
                }
            }

            for (int i = 0; i < y.Length; i++)
            {
                iy[i] = momentum * iy[i] - _learningRate * dy[i];
                y[i] += iy[i];
            }
        }

        float[] result = new float[y.Length];
        for (int i = 0; i < y.Length; i++) result[i] = (float)y[i];
        Embedding = result;
        return result;
    }
}
