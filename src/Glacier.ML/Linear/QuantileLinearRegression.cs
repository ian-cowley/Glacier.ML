using System;
using System.Runtime.CompilerServices;
using Glacier.ML.Core;

namespace Glacier.ML.Linear;

/// <summary>
/// Robust linear regression supporting Quantile (Pinball) and Huber losses solved via smoothed L-BFGS.
/// </summary>
public sealed class QuantileLinearRegression : IPredictor, IEstimator<QuantileLinearRegression>
{
    private readonly double _quantile;
    private readonly double _l2Regularization;
    private readonly bool _useHuberLoss;
    private readonly double _huberDelta;
    private readonly int _maxIterations;

    private float[] _weights = Array.Empty<float>();
    private float _intercept;
    private int _nFeatures;

    public float[] Weights => _weights;
    public float Intercept => _intercept;
    public int NFeatures => _nFeatures;

    public QuantileLinearRegression(
        double quantile = 0.5,
        double l2Regularization = 1e-4,
        bool useHuberLoss = false,
        double huberDelta = 1.0,
        int maxIterations = 300)
    {
        if (quantile <= 0.0 || quantile >= 1.0 || !double.IsFinite(quantile))
            throw new ArgumentOutOfRangeException(nameof(quantile));
        if (l2Regularization < 0.0 || !double.IsFinite(l2Regularization))
            throw new ArgumentOutOfRangeException(nameof(l2Regularization));
        if (huberDelta <= 0.0 || !double.IsFinite(huberDelta))
            throw new ArgumentOutOfRangeException(nameof(huberDelta));

        _quantile = quantile;
        _l2Regularization = l2Regularization;
        _useHuberLoss = useHuberLoss;
        _huberDelta = huberDelta;
        _maxIterations = maxIterations;
    }

    QuantileLinearRegression IEstimator<QuantileLinearRegression>.Fit(FeatureMatrix features, ReadOnlySpan<float> targets)
    {
        Fit(features, targets);
        return this;
    }

    public void Fit(FeatureMatrix features, ReadOnlySpan<float> targets)
    {
        ArgumentNullException.ThrowIfNull(features);
        int n = features.Rows;
        int d = features.Columns;
        if (n <= 0 || d <= 0) throw new ArgumentException("FeatureMatrix must be non-empty.");
        if (targets.Length < n) throw new ArgumentException("Targets span too small.", nameof(targets));

        _nFeatures = d;
        float[] xFlat = new float[checked(n * d)];
        for (int r = 0; r < n; r++) features.CopyRowTo(r, xFlat.AsSpan(r * d, d));

        float[] yArr = targets.Slice(0, n).ToArray();
        double[] param = new double[d + 1];
        double invN = 1.0 / n;
        const double eps = 1e-3;

        LbfgsSolver.Minimize(
            param,
            (ReadOnlySpan<double> p, Span<double> g) =>
            {
                g.Clear();
                double bias = p[0];
                double loss = 0.0;

                for (int i = 0; i < n; i++)
                {
                    int off = i * d;
                    double yHat = bias;
                    for (int j = 0; j < d; j++) yHat += p[j + 1] * xFlat[off + j];
                    double r = yHat - yArr[i];
                    double gradR;

                    if (_useHuberLoss)
                    {
                        double ar = Math.Abs(r);
                        if (ar <= _huberDelta)
                        {
                            loss += 0.5 * r * r;
                            gradR = r;
                        }
                        else
                        {
                            loss += _huberDelta * (ar - 0.5 * _huberDelta);
                            gradR = r > 0 ? _huberDelta : -_huberDelta;
                        }
                    }
                    else
                    {
                        // Smooth Huberized pinball loss (C^1 differentiable) for fast L-BFGS convergence
                        double negR = -r; // y - yHat
                        double ar = Math.Abs(negR);
                        double huberVal = ar <= eps ? (0.5 * negR * negR / eps) : (ar - 0.5 * eps);
                        double sign = ar <= eps ? (negR / eps) : (negR > 0 ? 1.0 : -1.0);
                        loss += (_quantile - 0.5) * negR + 0.5 * huberVal;
                        gradR = -((_quantile - 0.5) + 0.5 * sign);
                    }

                    g[0] += gradR;
                    for (int j = 0; j < d; j++) g[j + 1] += gradR * xFlat[off + j];
                }

                double regLoss = 0.0;
                g[0] *= invN;
                for (int j = 0; j < d; j++)
                {
                    double w = p[j + 1];
                    regLoss += w * w;
                    g[j + 1] = g[j + 1] * invN + _l2Regularization * w;
                }

                return loss * invN + 0.5 * _l2Regularization * regLoss;
            },
            _maxIterations,
            1e-6);

        _intercept = (float)param[0];
        _weights = new float[d];
        for (int j = 0; j < d; j++) _weights[j] = (float)param[j + 1];
    }

    public void Predict(FeatureMatrix features, Span<float> predictions)
    {
        ArgumentNullException.ThrowIfNull(features);
        if (_nFeatures <= 0) throw new InvalidOperationException("QuantileLinearRegression must be fit first.");
        int rows = features.Rows;
        if (features.Columns != _nFeatures) throw new ArgumentException("Feature mismatch.", nameof(features));
        if (predictions.Length < rows) throw new ArgumentException("Predictions span too small.");

        float[] rowBuf = new float[_nFeatures];
        for (int r = 0; r < rows; r++)
        {
            features.CopyRowTo(r, rowBuf);
            predictions[r] = PredictRow(rowBuf);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float PredictRow(ReadOnlySpan<float> row)
    {
        if (_nFeatures <= 0) throw new InvalidOperationException("QuantileLinearRegression must be fit first.");
        if (row.Length != _nFeatures) throw new ArgumentException("Feature mismatch.", nameof(row));
        return LinearKernels.DotProduct(row, _weights) + _intercept;
    }
}
