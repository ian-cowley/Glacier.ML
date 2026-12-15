using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using Glacier.ML.Core;

namespace Glacier.ML.Linear;

/// <summary>
/// L2-regularized Multinomial Softmax Logistic Regression trained via two-loop L-BFGS.
/// </summary>
public sealed class MultiClassLogisticRegression : IPredictor, IEstimator<MultiClassLogisticRegression>
{
    private readonly int _numClasses;
    private readonly double _l2Regularization;
    private readonly int _maxIterations;
    private readonly double _tolerance;

    private double[] _weights = Array.Empty<double>(); // [numClasses * nFeatures]
    private double[] _biases = Array.Empty<double>();  // [numClasses]
    private int _nFeatures;

    public int NumClasses => _numClasses;
    public int NFeatures => _nFeatures;
    public double[] Weights => _weights;
    public double[] Biases => _biases;
    public int Iterations { get; private set; }
    public bool Converged { get; private set; }

    public MultiClassLogisticRegression(
        int numClasses,
        double l2Regularization = 1.0,
        int maxIterations = 300,
        double tolerance = 1e-6)
    {
        if (numClasses < 2) throw new ArgumentOutOfRangeException(nameof(numClasses));
        if (l2Regularization < 0.0 || !double.IsFinite(l2Regularization)) throw new ArgumentOutOfRangeException(nameof(l2Regularization));
        if (maxIterations <= 0) throw new ArgumentOutOfRangeException(nameof(maxIterations));
        if (tolerance <= 0.0 || !double.IsFinite(tolerance)) throw new ArgumentOutOfRangeException(nameof(tolerance));

        _numClasses = numClasses;
        _l2Regularization = l2Regularization;
        _maxIterations = maxIterations;
        _tolerance = tolerance;
    }

    MultiClassLogisticRegression IEstimator<MultiClassLogisticRegression>.Fit(FeatureMatrix features, ReadOnlySpan<float> targets)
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
        int k = _numClasses;
        int[] y = new int[n];
        for (int i = 0; i < n; i++)
        {
            int cls = (int)MathF.Round(targets[i]);
            if ((uint)cls >= (uint)k)
                throw new ArgumentOutOfRangeException(nameof(targets), $"Target class {cls} out of bounds [0, {k}).");
            y[i] = cls;
        }

        float[] xFlat = new float[checked(n * d)];
        for (int r = 0; r < n; r++) features.CopyRowTo(r, xFlat.AsSpan(r * d, d));

        int stride = d + 1;
        double[] param = new double[k * stride];
        double invN = 1.0 / n;
        double regCoef = _l2Regularization * invN;

        var (iters, conv, _) = LbfgsSolver.Minimize(
            param,
            (ReadOnlySpan<double> p, Span<double> g) =>
            {
                g.Clear();
                double totalNll = 0.0;
                double[] logits = new double[k];

                for (int i = 0; i < n; i++)
                {
                    int xOff = i * d;
                    double maxL = double.NegativeInfinity;
                    for (int c = 0; c < k; c++)
                    {
                        int pOff = c * stride;
                        double z = p[pOff];
                        for (int j = 0; j < d; j++) z += p[pOff + 1 + j] * xFlat[xOff + j];
                        logits[c] = z;
                        if (z > maxL) maxL = z;
                    }

                    double sumExp = 0.0;
                    for (int c = 0; c < k; c++)
                    {
                        logits[c] = Math.Exp(logits[c] - maxL);
                        sumExp += logits[c];
                    }

                    int trueC = y[i];
                    totalNll += Math.Log(sumExp) - Math.Log(Math.Max(logits[trueC], 1e-300));

                    double invSum = 1.0 / sumExp;
                    for (int c = 0; c < k; c++)
                    {
                        double prob = logits[c] * invSum;
                        double diff = prob - (c == trueC ? 1.0 : 0.0);
                        int gOff = c * stride;
                        g[gOff] += diff;
                        for (int j = 0; j < d; j++) g[gOff + 1 + j] += diff * xFlat[xOff + j];
                    }
                }

                double regLoss = 0.0;
                for (int c = 0; c < k; c++)
                {
                    int off = c * stride;
                    g[off] *= invN;
                    for (int j = 0; j < d; j++)
                    {
                        double w = p[off + 1 + j];
                        regLoss += w * w;
                        g[off + 1 + j] = g[off + 1 + j] * invN + regCoef * w;
                    }
                }

                return totalNll * invN + 0.5 * regCoef * regLoss;
            },
            _maxIterations,
            _tolerance);

        Iterations = iters;
        Converged = conv;
        _biases = new double[k];
        _weights = new double[k * d];
        for (int c = 0; c < k; c++)
        {
            int off = c * stride;
            _biases[c] = param[off];
            for (int j = 0; j < d; j++) _weights[c * d + j] = param[off + 1 + j];
        }
    }

    public void PredictProbabilities(FeatureMatrix features, Span<float> probabilities)
    {
        ArgumentNullException.ThrowIfNull(features);
        if (_nFeatures <= 0) throw new InvalidOperationException("MultiClassLogisticRegression must be fit first.");
        int rows = features.Rows;
        if (features.Columns != _nFeatures) throw new ArgumentException($"Expected {_nFeatures} features.", nameof(features));
        if (probabilities.Length < rows * _numClasses) throw new ArgumentException("Probabilities span too small.");

        float[] rowBuf = new float[_nFeatures];
        for (int r = 0; r < rows; r++)
        {
            features.CopyRowTo(r, rowBuf);
            PredictProbabilitiesRow(rowBuf, probabilities.Slice(r * _numClasses, _numClasses));
        }
    }

    public void PredictProbabilitiesRow(ReadOnlySpan<float> row, Span<float> probs)
    {
        if (row.Length != _nFeatures) throw new ArgumentException($"Expected {_nFeatures} features.", nameof(row));
        if (probs.Length < _numClasses) throw new ArgumentException("Probs span too small.", nameof(probs));

        double maxL = double.NegativeInfinity;
        Span<double> z = _numClasses <= 64 ? stackalloc double[_numClasses] : new double[_numClasses];
        for (int c = 0; c < _numClasses; c++)
        {
            double s = _biases[c];
            int wOff = c * _nFeatures;
            for (int j = 0; j < _nFeatures; j++) s += _weights[wOff + j] * row[j];
            z[c] = s;
            if (s > maxL) maxL = s;
        }

        double sum = 0.0;
        for (int c = 0; c < _numClasses; c++)
        {
            z[c] = Math.Exp(z[c] - maxL);
            sum += z[c];
        }
        double inv = 1.0 / sum;
        for (int c = 0; c < _numClasses; c++) probs[c] = (float)(z[c] * inv);
    }

    public void Predict(FeatureMatrix features, Span<float> predictions)
    {
        ArgumentNullException.ThrowIfNull(features);
        if (_nFeatures <= 0) throw new InvalidOperationException("MultiClassLogisticRegression must be fit first.");
        int rows = features.Rows;
        if (predictions.Length < rows) throw new ArgumentException("Predictions span too small.", nameof(predictions));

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
        if (_nFeatures <= 0) throw new InvalidOperationException("MultiClassLogisticRegression must be fit first.");
        if (row.Length != _nFeatures) throw new ArgumentException($"Expected {_nFeatures} features.", nameof(row));

        int bestCls = 0;
        double bestZ = double.NegativeInfinity;
        for (int c = 0; c < _numClasses; c++)
        {
            double s = _biases[c];
            int wOff = c * _nFeatures;
            for (int j = 0; j < _nFeatures; j++) s += _weights[wOff + j] * row[j];
            if (s > bestZ) { bestZ = s; bestCls = c; }
        }
        return bestCls;
    }
}
