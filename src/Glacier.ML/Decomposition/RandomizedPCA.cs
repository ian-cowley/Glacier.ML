using System;
using System.Threading.Tasks;
using Glacier.ML.Core;

namespace Glacier.ML.Decomposition;

/// <summary>
/// Randomized Principal Component Analysis (Halko-Martinsson-Tropp randomized range finder with subspace power iterations)
/// for fast low-rank projection of high-dimensional feature matrices (<c>D &gt;= 256</c>) without <c>O(D^3)</c> covariance eigendecomposition.
/// </summary>
public sealed class RandomizedPCA : IUnsupervisedEstimator<RandomizedPCA>
{
    private readonly int _nComponents;
    private readonly int _oversampling;
    private readonly int _powerIterations;
    private readonly int _seed;

    private float[] _mean = Array.Empty<float>();
    private float[] _components = Array.Empty<float>(); // [k, d]
    private float[] _explainedVariance = Array.Empty<float>();
    private float[] _explainedVarianceRatio = Array.Empty<float>();
    private int _nFeatures;
    private int _fittedComponents;

    public int NComponents => _fittedComponents > 0 ? _fittedComponents : _nComponents;
    public int NFeatures => _nFeatures;
    public float[] Mean => _mean;
    public float[] Components => _components;
    public float[] ExplainedVariance => _explainedVariance;
    public float[] ExplainedVarianceRatio => _explainedVarianceRatio;

    public RandomizedPCA(int nComponents = 2, int oversampling = 10, int powerIterations = 2, int seed = 42)
    {
        if (nComponents <= 0) throw new ArgumentOutOfRangeException(nameof(nComponents));
        if (oversampling < 0) throw new ArgumentOutOfRangeException(nameof(oversampling));
        if (powerIterations < 0) throw new ArgumentOutOfRangeException(nameof(powerIterations));

        _nComponents = nComponents;
        _oversampling = oversampling;
        _powerIterations = powerIterations;
        _seed = seed;
    }

    RandomizedPCA IUnsupervisedEstimator<RandomizedPCA>.Fit(FeatureMatrix features)
    {
        Fit(features);
        return this;
    }

    public void Fit(FeatureMatrix features)
    {
        ArgumentNullException.ThrowIfNull(features);
        int n = features.Rows;
        int d = features.Columns;
        if (n <= 0 || d <= 0) throw new ArgumentException("FeatureMatrix must be non-empty.");

        _nFeatures = d;
        int k = Math.Min(_nComponents, Math.Min(n, d));
        _fittedComponents = k;
        int qDim = Math.Min(d, k + _oversampling);

        double[] centered = new double[checked(n * d)];
        double[] meanD = new double[d];
        _mean = new float[d];

        float[] rowBuf = new float[d];
        for (int r = 0; r < n; r++)
        {
            features.CopyRowTo(r, rowBuf);
            for (int c = 0; c < d; c++)
            {
                centered[r * d + c] = rowBuf[c];
                meanD[c] += rowBuf[c];
            }
        }
        for (int c = 0; c < d; c++)
        {
            meanD[c] /= n;
            _mean[c] = (float)meanD[c];
        }

        double totalVar = 0.0;
        double invNm1 = 1.0 / Math.Max(1, n - 1);
        for (int r = 0; r < n; r++)
        {
            int off = r * d;
            for (int c = 0; c < d; c++)
            {
                double v = centered[off + c] - meanD[c];
                centered[off + c] = v;
                totalVar += v * v;
            }
        }
        totalVar *= invNm1;

        // Random Gaussian projection matrix Omega [d x qDim] -> subspace Q [d x qDim]
        // Note: operating in feature space (X^T X * Q) keeps Q size D x qDim instead of N x qDim!
        var rng = new Random(_seed);
        double[] q = new double[d * qDim];
        for (int i = 0; i < q.Length; i++)
        {
            double u1 = Math.Max(1e-12, rng.NextDouble());
            double u2 = rng.NextDouble();
            q[i] = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
        }
        OrthonormalizeColumns(q, d, qDim);

        double[] y = new double[n * qDim]; // Y = X * Q
        double[] z = new double[d * qDim]; // Z = X^T * Y

        for (int pIter = 0; pIter <= _powerIterations; pIter++)
        {
            // Y = X * Q [n x qDim]
            Parallel.For(0, n, r =>
            {
                int xOff = r * d;
                int yOff = r * qDim;
                for (int j = 0; j < qDim; j++)
                {
                    double sum = 0.0;
                    for (int c = 0; c < d; c++) sum += centered[xOff + c] * q[c * qDim + j];
                    y[yOff + j] = sum;
                }
            });

            // Z = X^T * Y [d x qDim]
            Parallel.For(0, d, c =>
            {
                int zOff = c * qDim;
                for (int j = 0; j < qDim; j++)
                {
                    double sum = 0.0;
                    for (int r = 0; r < n; r++) sum += centered[r * d + c] * y[r * qDim + j];
                    z[zOff + j] = sum;
                }
            });

            Array.Copy(z, q, z.Length);
            OrthonormalizeColumns(q, d, qDim);
        }

        // Project B = X * Q [n x qDim], then small covariance C_B = (B^T * B) / (n - 1) [qDim x qDim]
        Parallel.For(0, n, r =>
        {
            int xOff = r * d;
            int yOff = r * qDim;
            for (int j = 0; j < qDim; j++)
            {
                double sum = 0.0;
                for (int c = 0; c < d; c++) sum += centered[xOff + c] * q[c * qDim + j];
                y[yOff + j] = sum;
            }
        });

        double[] smallCov = new double[qDim * qDim];
        for (int i = 0; i < qDim; i++)
        {
            for (int j = i; j < qDim; j++)
            {
                double dot = 0.0;
                for (int r = 0; r < n; r++) dot += y[r * qDim + i] * y[r * qDim + j];
                double val = dot * invNm1;
                smallCov[i * qDim + j] = val;
                smallCov[j * qDim + i] = val;
            }
        }

        SymmetricEigenSolver.SolveDescending(smallCov, qDim, out double[] eigVals, out double[] eigVecs);

        _components = new float[k * d];
        _explainedVariance = new float[k];
        _explainedVarianceRatio = new float[k];

        for (int c = 0; c < k; c++)
        {
            double ev = Math.Max(0.0, eigVals[c]);
            _explainedVariance[c] = (float)ev;
            _explainedVarianceRatio[c] = totalVar > 0.0 ? (float)(ev / totalVar) : 0f;

            int vOff = c * qDim;
            int compOff = c * d;
            for (int feat = 0; feat < d; feat++)
            {
                double val = 0.0;
                for (int j = 0; j < qDim; j++) val += q[feat * qDim + j] * eigVecs[vOff + j];
                _components[compOff + feat] = (float)val;
            }
        }
    }

    public void Transform(FeatureMatrix features, Span<float> destination)
    {
        ArgumentNullException.ThrowIfNull(features);
        if (_nFeatures <= 0 || _components.Length == 0)
            throw new InvalidOperationException("RandomizedPCA must be fit first.");
        int n = features.Rows;
        int k = _fittedComponents;
        if (features.Columns != _nFeatures) throw new ArgumentException("Feature mismatch.");
        if (destination.Length < (long)n * k) throw new ArgumentException("Destination span too small.");

        float[] rowBuf = new float[_nFeatures];
        for (int r = 0; r < n; r++)
        {
            features.CopyRowTo(r, rowBuf);
            int dOff = r * k;
            for (int c = 0; c < k; c++)
            {
                int compOff = c * _nFeatures;
                float sum = 0f;
                for (int j = 0; j < _nFeatures; j++) sum += (rowBuf[j] - _mean[j]) * _components[compOff + j];
                destination[dOff + c] = sum;
            }
        }
    }

    private static void OrthonormalizeColumns(double[] mat, int rows, int cols)
    {
        // Modified Gram-Schmidt twice for numerical stability
        for (int pass = 0; pass < 2; pass++)
        {
            for (int j = 0; j < cols; j++)
            {
                for (int i = 0; i < j; i++)
                {
                    double dot = 0.0;
                    for (int r = 0; r < rows; r++) dot += mat[r * cols + i] * mat[r * cols + j];
                    for (int r = 0; r < rows; r++) mat[r * cols + j] -= dot * mat[r * cols + i];
                }
                double normSq = 0.0;
                for (int r = 0; r < rows; r++) { double v = mat[r * cols + j]; normSq += v * v; }
                double norm = Math.Sqrt(normSq);
                if (norm > 1e-12)
                {
                    double inv = 1.0 / norm;
                    for (int r = 0; r < rows; r++) mat[r * cols + j] *= inv;
                }
            }
        }
    }
}
