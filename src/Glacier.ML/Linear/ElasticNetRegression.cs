using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using Glacier.ML.Core;

namespace Glacier.ML.Linear;

/// <summary>
/// Ridge, Lasso (<c>l1Ratio = 1</c>), and ElasticNet (<c>0 &lt; l1Ratio &lt; 1</c>) regression solver
/// using cyclic coordinate descent with incremental residual updates and exact GAP Safe Screening Rules.
/// </summary>
public sealed class ElasticNetRegression : IPredictor, IEstimator<ElasticNetRegression>
{
    private readonly float _alpha;
    private readonly float _l1Ratio;
    private readonly int _maxIterations;
    private readonly float _tolerance;
    private readonly bool _fitIntercept;
    private readonly bool _useSafeScreening;

    private float[] _weights = Array.Empty<float>();
    private float _intercept;
    private int _nFeatures;

    public float[] Weights => _weights;
    public float Intercept => _intercept;
    public float Alpha => _alpha;
    public float L1Ratio => _l1Ratio;
    public int NFeatures => _nFeatures;
    public int ActiveFeatureCount { get; private set; }
    public int ScreenedFeatureCount { get; private set; }
    public int Iterations { get; private set; }

    public ElasticNetRegression(
        float alpha = 1.0f,
        float l1Ratio = 0.5f,
        int maxIterations = 1000,
        float tolerance = 1e-4f,
        bool fitIntercept = true,
        bool useSafeScreening = true)
    {
        if (!float.IsFinite(alpha) || alpha < 0f)
            throw new ArgumentOutOfRangeException(nameof(alpha), "Alpha must be finite and non-negative.");
        if (!float.IsFinite(l1Ratio) || l1Ratio < 0f || l1Ratio > 1f)
            throw new ArgumentOutOfRangeException(nameof(l1Ratio), "L1Ratio must be in [0, 1].");
        if (maxIterations <= 0)
            throw new ArgumentOutOfRangeException(nameof(maxIterations));
        if (!float.IsFinite(tolerance) || tolerance <= 0f)
            throw new ArgumentOutOfRangeException(nameof(tolerance));

        _alpha = alpha;
        _l1Ratio = l1Ratio;
        _maxIterations = maxIterations;
        _tolerance = tolerance;
        _fitIntercept = fitIntercept;
        _useSafeScreening = useSafeScreening;
    }

    ElasticNetRegression IEstimator<ElasticNetRegression>.Fit(FeatureMatrix features, ReadOnlySpan<float> targets)
    {
        Fit(features, targets);
        return this;
    }

    public void Fit(FeatureMatrix features, ReadOnlySpan<float> targets)
    {
        ArgumentNullException.ThrowIfNull(features);
        int n = features.Rows;
        int p = features.Columns;
        if (n <= 0 || p <= 0) throw new ArgumentException("FeatureMatrix must be non-empty.");
        if (targets.Length < n) throw new ArgumentException("Targets length smaller than feature rows.", nameof(targets));

        _nFeatures = p;
        _weights = new float[p];

        // Extract centered columns once for cache-friendly O(N) coordinate descent
        double[][] cols = new double[p][];
        double[] colMeans = new double[p];
        double[] colNormSq = new double[p];
        double[] colNorm = new double[p];
        double[] yCentered = new double[n];
        double yMean = 0.0;

        if (_fitIntercept)
        {
            for (int r = 0; r < n; r++) yMean += targets[r];
            yMean /= n;
        }
        for (int r = 0; r < n; r++) yCentered[r] = targets[r] - yMean;

        float[] tmpCol = new float[n];
        for (int j = 0; j < p; j++)
        {
            cols[j] = new double[n];
            if (features.IsColumnar)
            {
                ReadOnlySpan<float> src = features.GetColumn(j);
                double mean = 0.0;
                if (_fitIntercept)
                {
                    for (int r = 0; r < n; r++) mean += src[r];
                    mean /= n;
                }
                colMeans[j] = mean;
                double sq = 0.0;
                double[] dst = cols[j];
                for (int r = 0; r < n; r++)
                {
                    double v = src[r] - mean;
                    dst[r] = v;
                    sq += v * v;
                }
                colNormSq[j] = sq;
                colNorm[j] = Math.Sqrt(sq);
            }
            else
            {
                features.CopyColumn(j, tmpCol);
                double mean = 0.0;
                if (_fitIntercept)
                {
                    for (int r = 0; r < n; r++) mean += tmpCol[r];
                    mean /= n;
                }
                colMeans[j] = mean;
                double sq = 0.0;
                double[] dst = cols[j];
                for (int r = 0; r < n; r++)
                {
                    double v = tmpCol[r] - mean;
                    dst[r] = v;
                    sq += v * v;
                }
                colNormSq[j] = sq;
                colNorm[j] = Math.Sqrt(sq);
            }
        }

        double[] w = new double[p];
        double[] residual = (double[])yCentered.Clone(); // r = y_c - X_c * w
        bool[] active = new bool[p];
        Array.Fill(active, true);

        double l1Penalty = n * (double)_alpha * _l1Ratio;
        double l2Penalty = n * (double)_alpha * (1.0 - _l1Ratio);
        double tolScaled = _tolerance * Math.Sqrt(n);

        double yNormSq = DotDouble(yCentered, yCentered);
        int screened = 0;
        Iterations = 0;

        for (int iter = 0; iter < _maxIterations; iter++)
        {
            Iterations = iter + 1;

            // Periodic GAP Safe Screening (every 5 iterations when L1 > 0)
            if (_useSafeScreening && l1Penalty > 0.0 && (iter == 0 || iter % 5 == 0))
            {
                double maxCorr = 0.0;
                double[] corr = new double[p];
                for (int j = 0; j < p; j++)
                {
                    if (!active[j]) continue;
                    double c = Math.Abs(DotDouble(cols[j], residual));
                    corr[j] = c;
                    if (c > maxCorr) maxCorr = c;
                }

                double gap;
                double dualScale = 1.0;
                if (l2Penalty == 0.0)
                {
                    // Pure Lasso dual feasible scaling: ||X^T theta||_inf <= l1Penalty
                    if (maxCorr > l1Penalty) dualScale = l1Penalty / maxCorr;
                    // Compute primal and dual on unscreened objective: 0.5*||r||^2 + l1*||w||_1
                    double primal = 0.5 * DotDouble(residual, residual);
                    for (int j = 0; j < p; j++) if (active[j]) primal += l1Penalty * Math.Abs(w[j]);

                    double dualDiffSq = 0.0;
                    for (int r = 0; r < n; r++)
                    {
                        double d = yCentered[r] - residual[r] * dualScale;
                        dualDiffSq += d * d;
                    }
                    double dual = 0.5 * yNormSq - 0.5 * dualDiffSq;
                    gap = Math.Max(0.0, primal - dual);
                }
                else
                {
                    // ElasticNet (mu = l2Penalty > 0): theta = residual is always dual feasible
                    double primal = 0.5 * DotDouble(residual, residual);
                    double wSq = 0.0, wL1 = 0.0;
                    for (int j = 0; j < p; j++)
                    {
                        if (!active[j]) continue;
                        wL1 += Math.Abs(w[j]);
                        wSq += w[j] * w[j];
                    }
                    primal += l1Penalty * wL1 + 0.5 * l2Penalty * wSq;

                    double dualDiffSq = 0.0;
                    for (int r = 0; r < n; r++)
                    {
                        double d = yCentered[r] - residual[r];
                        dualDiffSq += d * d;
                    }
                    double dualConj = 0.0;
                    for (int j = 0; j < p; j++)
                    {
                        double xt = active[j] ? corr[j] : Math.Abs(DotDouble(cols[j], residual));
                        double st = Math.Max(0.0, xt - l1Penalty);
                        dualConj += st * st;
                    }
                    double dual = 0.5 * yNormSq - 0.5 * dualDiffSq - 0.5 * dualConj / l2Penalty;
                    gap = Math.Max(0.0, primal - dual);
                }

                double radius = Math.Sqrt(2.0 * gap);
                for (int j = 0; j < p; j++)
                {
                    if (!active[j]) continue;
                    double xtScaled = (l2Penalty == 0.0 ? corr[j] * dualScale : corr[j]);
                    if (xtScaled + colNorm[j] * radius < l1Penalty)
                    {
                        if (w[j] != 0.0)
                        {
                            AddScaledDouble(residual, cols[j], w[j]);
                            w[j] = 0.0;
                        }
                        active[j] = false;
                        screened++;
                    }
                }
            }

            double maxDelta = 0.0;
            for (int j = 0; j < p; j++)
            {
                if (!active[j] || colNormSq[j] <= 1e-18) continue;

                double oldW = w[j];
                double[] xj = cols[j];
                double rho = DotDouble(xj, residual) + oldW * colNormSq[j];
                double newW = SoftThreshold(rho, l1Penalty) / (colNormSq[j] + l2Penalty);

                double dw = newW - oldW;
                if (dw != 0.0)
                {
                    AddScaledDouble(residual, xj, -dw);
                    w[j] = newW;
                    double absDw = Math.Abs(dw);
                    if (absDw > maxDelta) maxDelta = absDw;
                }
            }

            if (maxDelta < tolScaled)
            {
                // KKT verification across any screened variables
                bool kktViolated = false;
                for (int j = 0; j < p; j++)
                {
                    if (active[j]) continue;
                    double xt = Math.Abs(DotDouble(cols[j], residual));
                    if (xt > l1Penalty + 1e-9)
                    {
                        active[j] = true;
                        kktViolated = true;
                    }
                }
                if (!kktViolated) break;
            }
        }

        int actCount = 0;
        int scrCount = 0;
        for (int j = 0; j < p; j++)
        {
            _weights[j] = (float)w[j];
            if (Math.Abs(w[j]) > 1e-8) actCount++;
            if (!active[j]) scrCount++;
        }
        ActiveFeatureCount = actCount;
        ScreenedFeatureCount = scrCount;

        if (_fitIntercept)
        {
            double dotMean = 0.0;
            for (int j = 0; j < p; j++) dotMean += w[j] * colMeans[j];
            _intercept = (float)(yMean - dotMean);
        }
        else
        {
            _intercept = 0f;
        }
    }

    public void Predict(FeatureMatrix features, Span<float> predictions)
    {
        ArgumentNullException.ThrowIfNull(features);
        if (_nFeatures <= 0) throw new InvalidOperationException("ElasticNetRegression must be fit first.");
        int rows = features.Rows;
        if (features.Columns != _nFeatures) throw new ArgumentException($"Expected {_nFeatures} features.", nameof(features));
        if (predictions.Length < rows) throw new ArgumentException("Predictions span too small.", nameof(predictions));

        if (features.IsColumnar)
        {
            predictions.Slice(0, rows).Fill(_intercept);
            for (int c = 0; c < _nFeatures; c++)
            {
                float wc = _weights[c];
                if (wc == 0f) continue;
                ReadOnlySpan<float> col = features.GetColumn(c);
                for (int r = 0; r < rows; r++) predictions[r] += col[r] * wc;
            }
            return;
        }

        ReadOnlySpan<float> data = features.Span;
        for (int r = 0; r < rows; r++)
        {
            predictions[r] = PredictRow(data.Slice((int)((long)r * _nFeatures), _nFeatures));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float PredictRow(ReadOnlySpan<float> row)
    {
        if (_nFeatures <= 0) throw new InvalidOperationException("ElasticNetRegression must be fit first.");
        if (row.Length != _nFeatures) throw new ArgumentException($"Expected {_nFeatures} features.", nameof(row));
        return LinearKernels.DotProduct(row, _weights) + _intercept;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double SoftThreshold(double rho, double lambda)
    {
        if (rho > lambda) return rho - lambda;
        if (rho < -lambda) return rho + lambda;
        return 0.0;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static double DotDouble(ReadOnlySpan<double> a, ReadOnlySpan<double> b)
    {
        int n = a.Length;
        int i = 0;
        double sum = 0.0;
        ref double rA = ref MemoryMarshal.GetReference(a);
        ref double rB = ref MemoryMarshal.GetReference(b);

        if (Vector512.IsHardwareAccelerated && n >= Vector512<double>.Count)
        {
            var acc = Vector512<double>.Zero;
            int step = Vector512<double>.Count;
            for (; i <= n - step; i += step)
            {
                acc = Vector512.FusedMultiplyAdd(Vector512.LoadUnsafe(ref rA, (nuint)i), Vector512.LoadUnsafe(ref rB, (nuint)i), acc);
            }
            sum += Vector512.Sum(acc);
        }
        else if (Vector256.IsHardwareAccelerated && n >= Vector256<double>.Count)
        {
            var acc = Vector256<double>.Zero;
            int step = Vector256<double>.Count;
            for (; i <= n - step; i += step)
            {
                acc = Vector256.FusedMultiplyAdd(Vector256.LoadUnsafe(ref rA, (nuint)i), Vector256.LoadUnsafe(ref rB, (nuint)i), acc);
            }
            sum += Vector256.Sum(acc);
        }
        for (; i < n; i++) sum += a[i] * b[i];
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void AddScaledDouble(Span<double> dst, ReadOnlySpan<double> src, double scale)
    {
        int n = dst.Length;
        int i = 0;
        ref double rD = ref MemoryMarshal.GetReference(dst);
        ref double rS = ref MemoryMarshal.GetReference(src);

        if (Vector512.IsHardwareAccelerated && n >= Vector512<double>.Count)
        {
            var vs = Vector512.Create(scale);
            int step = Vector512<double>.Count;
            for (; i <= n - step; i += step)
            {
                var vd = Vector512.LoadUnsafe(ref rD, (nuint)i);
                var vx = Vector512.LoadUnsafe(ref rS, (nuint)i);
                Vector512.FusedMultiplyAdd(vx, vs, vd).StoreUnsafe(ref rD, (nuint)i);
            }
        }
        else if (Vector256.IsHardwareAccelerated && n >= Vector256<double>.Count)
        {
            var vs = Vector256.Create(scale);
            int step = Vector256<double>.Count;
            for (; i <= n - step; i += step)
            {
                var vd = Vector256.LoadUnsafe(ref rD, (nuint)i);
                var vx = Vector256.LoadUnsafe(ref rS, (nuint)i);
                Vector256.FusedMultiplyAdd(vx, vs, vd).StoreUnsafe(ref rD, (nuint)i);
            }
        }
        for (; i < n; i++) dst[i] += src[i] * scale;
    }
}
