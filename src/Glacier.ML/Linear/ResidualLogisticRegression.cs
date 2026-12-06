using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using Glacier.ML.Core;

namespace Glacier.ML.Linear;

/// <summary>
/// L2-regularized binary logistic regression trained on top of a fixed per-sample base logit offset:
/// <c>P(y=1 | x, baseLogit) = sigmoid(baseLogit + Bias + sum_j(Weights[j] * (x_j - Means[j]) / Stds[j]))</c>.
/// Solved via L-BFGS with Armijo backtracking line search.
/// </summary>
public sealed class ResidualLogisticRegression
{
    private readonly double _l2Regularization;
    private readonly int _maxIterations;
    private readonly double _tolerance;
    private readonly int _historySize;
    private readonly bool _standardize;

    private double _bias;
    private double[] _weights = Array.Empty<double>();
    private double[] _featureMeans = Array.Empty<double>();
    private double[] _featureStds = Array.Empty<double>();
    private int _featureCount;
    private int _iterations;
    private bool _converged;

    public double Bias => _bias;
    public double[] Weights => _weights;
    public double[] FeatureMeans => _featureMeans;
    public double[] FeatureStds => _featureStds;
    public int FeatureCount => _featureCount;
    public int Iterations => _iterations;
    public bool Converged => _converged;

    public ResidualLogisticRegression(
        double l2Regularization = 25.0,
        int maxIterations = 300,
        double tolerance = 1e-6,
        int historySize = 10,
        bool standardize = true)
    {
        if (l2Regularization < 0.0 || !double.IsFinite(l2Regularization))
            throw new ArgumentOutOfRangeException(nameof(l2Regularization), "L2 regularization must be finite and non-negative.");
        if (maxIterations <= 0)
            throw new ArgumentOutOfRangeException(nameof(maxIterations), "MaxIterations must be positive.");
        if (tolerance <= 0.0 || !double.IsFinite(tolerance))
            throw new ArgumentOutOfRangeException(nameof(tolerance), "Tolerance must be positive.");
        if (historySize <= 0)
            throw new ArgumentOutOfRangeException(nameof(historySize), "HistorySize must be positive.");

        _l2Regularization = l2Regularization;
        _maxIterations = maxIterations;
        _tolerance = tolerance;
        _historySize = historySize;
        _standardize = standardize;
    }

    public void Fit(
        FeatureMatrix features,
        ReadOnlySpan<float> targets,
        ReadOnlySpan<float> baseLogits = default,
        ReadOnlySpan<int> sampleIndices = default)
    {
        ArgumentNullException.ThrowIfNull(features);
        int totalRows = features.Rows;
        int nFeat = features.Columns;
        if (totalRows <= 0 || nFeat <= 0)
            throw new ArgumentException("FeatureMatrix must be non-empty.");
        if (targets.Length < totalRows)
            throw new ArgumentException("Targets length must cover FeatureMatrix rows.", nameof(targets));
        if (!baseLogits.IsEmpty && baseLogits.Length < totalRows)
            throw new ArgumentException("BaseLogits length must cover FeatureMatrix rows.", nameof(baseLogits));

        int n = sampleIndices.IsEmpty ? totalRows : sampleIndices.Length;
        if (n <= 0)
            throw new ArgumentException("Training sample set must be non-empty.", nameof(sampleIndices));

        _featureCount = nFeat;
        _weights = new double[nFeat];
        _featureMeans = new double[nFeat];
        _featureStds = new double[nFeat];
        _bias = 0.0;
        _iterations = 0;
        _converged = true;

        int[] idxArray = sampleIndices.IsEmpty ? Array.Empty<int>() : sampleIndices.ToArray();
        double[] yTrain = new double[n];
        double[] baseTrain = new double[n];

        int posCount = 0;
        for (int i = 0; i < n; i++)
        {
            int row = sampleIndices.IsEmpty ? i : idxArray[i];
            if ((uint)row >= (uint)totalRows)
                throw new ArgumentOutOfRangeException(nameof(sampleIndices), "Sample index out of range.");

            double y = targets[row] > 0.5f ? 1.0 : 0.0;
            if (y > 0.5) posCount++;
            yTrain[i] = y;
            baseTrain[i] = baseLogits.IsEmpty ? 0.0 : baseLogits[row];
        }

        // Compute feature means and population standard deviations (ddof=0) on training subset
        ComputeStandardizationStats(features, idxArray, n, nFeat);

        if (posCount == 0 || posCount == n)
        {
            // Guard degenerate single-class splits cleanly
            return;
        }

        // Materialize contiguous standardized training matrix Z [n x nFeat]
        float[] zFlat = GC.AllocateUninitializedArray<float>(checked(n * nFeat));
        MaterializeStandardizedRows(features, idxArray, n, nFeat, zFlat);

        int dim = nFeat + 1;
        double[] x = new double[dim];
        double[] grad = new double[dim];
        double[] nextX = new double[dim];
        double[] nextGrad = new double[dim];
        double[] dir = new double[dim];

        double loss = EvaluateObjectiveAndGradient(zFlat, yTrain, baseTrain, n, nFeat, x, grad);
        if (MaxAbs(grad) <= _tolerance)
        {
            ApplySolution(x);
            return;
        }

        var sHist = new double[_historySize][];
        var yHist = new double[_historySize][];
        var rhoHist = new double[_historySize];
        double[] q = new double[dim];
        double[] alpha = new double[_historySize];
        int histCount = 0;
        int histHead = 0;
        double hDiag = 1.0;

        _converged = false;
        for (int iter = 0; iter < _maxIterations; iter++)
        {
            _iterations = iter + 1;

            // L-BFGS two-loop recursion: dir = -H_k * grad
            Array.Copy(grad, q, dim);
            for (int k = 0; k < histCount; k++)
            {
                int slot = (histHead - 1 - k + _historySize) % _historySize;
                alpha[k] = rhoHist[slot] * Dot(sHist[slot], q);
                AddScaled(q, yHist[slot], -alpha[k]);
            }

            for (int j = 0; j < dim; j++)
            {
                dir[j] = hDiag * q[j];
            }

            for (int k = histCount - 1; k >= 0; k--)
            {
                int slot = (histHead - 1 - k + _historySize) % _historySize;
                double beta = rhoHist[slot] * Dot(yHist[slot], dir);
                AddScaled(dir, sHist[slot], alpha[k] - beta);
            }

            for (int j = 0; j < dim; j++)
            {
                dir[j] = -dir[j];
            }

            double dirDeriv = Dot(grad, dir);
            if (dirDeriv >= 0.0 || !double.IsFinite(dirDeriv))
            {
                // Reset to steepest descent
                for (int j = 0; j < dim; j++) dir[j] = -grad[j];
                histCount = 0;
                hDiag = 1.0;
                dirDeriv = Dot(grad, dir);
                if (dirDeriv >= 0.0)
                {
                    break;
                }
            }

            // Armijo backtracking line search
            double step = 1.0;
            bool accepted = false;
            double nextLoss = loss;
            for (int ls = 0; ls < 32; ls++)
            {
                for (int j = 0; j < dim; j++)
                {
                    nextX[j] = x[j] + step * dir[j];
                }

                nextLoss = EvaluateObjectiveAndGradient(zFlat, yTrain, baseTrain, n, nFeat, nextX, nextGrad);
                if (double.IsFinite(nextLoss) && nextLoss <= loss + 1e-4 * step * dirDeriv)
                {
                    accepted = true;
                    break;
                }
                step *= 0.5;
            }

            if (!accepted)
            {
                break;
            }

            double[] sVec = new double[dim];
            double[] yVec = new double[dim];
            double sy = 0.0;
            double yy = 0.0;
            double maxStepMove = 0.0;
            for (int j = 0; j < dim; j++)
            {
                double sj = nextX[j] - x[j];
                double yj = nextGrad[j] - grad[j];
                sVec[j] = sj;
                yVec[j] = yj;
                sy += sj * yj;
                yy += yj * yj;
                double absMove = Math.Abs(sj);
                if (absMove > maxStepMove) maxStepMove = absMove;
            }

            Array.Copy(nextX, x, dim);
            Array.Copy(nextGrad, grad, dim);
            double relLossDrop = Math.Abs(loss - nextLoss) / Math.Max(1.0, Math.Abs(loss));
            loss = nextLoss;

            if (MaxAbs(grad) <= _tolerance || (maxStepMove < 1e-12 && relLossDrop < 1e-12))
            {
                _converged = true;
                break;
            }

            if (sy > 1e-12 * Math.Sqrt(Dot(sVec, sVec) * yy) && yy > 1e-24)
            {
                sHist[histHead] = sVec;
                yHist[histHead] = yVec;
                rhoHist[histHead] = 1.0 / sy;
                hDiag = sy / yy;
                histHead = (histHead + 1) % _historySize;
                if (histCount < _historySize) histCount++;
            }
        }

        ApplySolution(x);
    }

    public void PredictProbabilities(FeatureMatrix features, ReadOnlySpan<float> baseLogits, Span<float> destination)
    {
        ArgumentNullException.ThrowIfNull(features);
        int rows = features.Rows;
        if (features.Columns != _featureCount)
            throw new ArgumentException($"Feature count mismatch: expected {_featureCount}, got {features.Columns}.", nameof(features));
        if (destination.Length < rows)
            throw new ArgumentException("Destination span is shorter than FeatureMatrix rows.", nameof(destination));
        if (!baseLogits.IsEmpty && baseLogits.Length < rows)
            throw new ArgumentException("BaseLogits length is shorter than FeatureMatrix rows.", nameof(baseLogits));

        double[] rowBuf = new double[_featureCount];
        for (int r = 0; r < rows; r++)
        {
            CopyFeatureRow(features, r, rowBuf);
            double baseL = baseLogits.IsEmpty ? 0.0 : baseLogits[r];
            destination[r] = (float)PredictProbability(rowBuf, baseL);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public double PredictLogitDelta(ReadOnlySpan<double> rawFeatures)
    {
        if (rawFeatures.Length != _featureCount)
            throw new ArgumentException($"Expected {_featureCount} features, got {rawFeatures.Length}.", nameof(rawFeatures));

        double z = _bias;
        for (int c = 0; c < _featureCount; c++)
        {
            double val = rawFeatures[c];
            double norm = _standardize ? (val - _featureMeans[c]) / _featureStds[c] : val;
            z += _weights[c] * norm;
        }
        return z;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public double PredictProbability(ReadOnlySpan<double> rawFeatures, double baseLogit = 0.0)
    {
        return Sigmoid(baseLogit + PredictLogitDelta(rawFeatures));
    }

    private void ApplySolution(double[] x)
    {
        _bias = x[0];
        for (int c = 0; c < _featureCount; c++)
        {
            _weights[c] = x[c + 1];
        }
    }

    private void ComputeStandardizationStats(FeatureMatrix features, int[] idxArray, int n, int nFeat)
    {
        if (!_standardize)
        {
            Array.Clear(_featureMeans);
            Array.Fill(_featureStds, 1.0);
            return;
        }

        double[] sum = new double[nFeat];
        double[] sumSq = new double[nFeat];
        bool useAll = idxArray.Length == 0;

        if (!features.IsColumnar && !features.IsNative)
        {
            ReadOnlySpan<float> span = features.Span;
            for (int i = 0; i < n; i++)
            {
                int rowOff = (useAll ? i : idxArray[i]) * nFeat;
                for (int c = 0; c < nFeat; c++)
                {
                    double v = span[rowOff + c];
                    sum[c] += v;
                    sumSq[c] += v * v;
                }
            }
        }
        else if (features.IsColumnar)
        {
            for (int c = 0; c < nFeat; c++)
            {
                ReadOnlySpan<float> col = features.GetColumn(c);
                double s = 0.0;
                double sq = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double v = col[useAll ? i : idxArray[i]];
                    s += v;
                    sq += v * v;
                }
                sum[c] = s;
                sumSq[c] = sq;
            }
        }
        else
        {
            float[] colBuf = new float[features.Rows];
            for (int c = 0; c < nFeat; c++)
            {
                features.CopyColumn(c, colBuf);
                double s = 0.0;
                double sq = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double v = colBuf[useAll ? i : idxArray[i]];
                    s += v;
                    sq += v * v;
                }
                sum[c] = s;
                sumSq[c] = sq;
            }
        }

        for (int c = 0; c < nFeat; c++)
        {
            double mean = sum[c] / n;
            double var = Math.Max(0.0, sumSq[c] / n - mean * mean);
            double std = Math.Sqrt(var);
            _featureMeans[c] = mean;
            _featureStds[c] = std > 1e-8 ? std : 1.0;
        }
    }

    private void MaterializeStandardizedRows(FeatureMatrix features, int[] idxArray, int n, int nFeat, float[] zFlat)
    {
        bool useAll = idxArray.Length == 0;
        if (!features.IsColumnar && !features.IsNative)
        {
            ReadOnlySpan<float> src = features.Span;
            for (int i = 0; i < n; i++)
            {
                int srcOff = (useAll ? i : idxArray[i]) * nFeat;
                int dstOff = i * nFeat;
                for (int c = 0; c < nFeat; c++)
                {
                    double v = src[srcOff + c];
                    zFlat[dstOff + c] = _standardize ? (float)((v - _featureMeans[c]) / _featureStds[c]) : (float)v;
                }
            }
        }
        else if (features.IsColumnar)
        {
            for (int c = 0; c < nFeat; c++)
            {
                ReadOnlySpan<float> col = features.GetColumn(c);
                double mean = _featureMeans[c];
                double invStd = 1.0 / _featureStds[c];
                for (int i = 0; i < n; i++)
                {
                    double v = col[useAll ? i : idxArray[i]];
                    zFlat[i * nFeat + c] = _standardize ? (float)((v - mean) * invStd) : (float)v;
                }
            }
        }
        else
        {
            float[] colBuf = new float[features.Rows];
            for (int c = 0; c < nFeat; c++)
            {
                features.CopyColumn(c, colBuf);
                double mean = _featureMeans[c];
                double invStd = 1.0 / _featureStds[c];
                for (int i = 0; i < n; i++)
                {
                    double v = colBuf[useAll ? i : idxArray[i]];
                    zFlat[i * nFeat + c] = _standardize ? (float)((v - mean) * invStd) : (float)v;
                }
            }
        }
    }

    private double EvaluateObjectiveAndGradient(
        float[] zFlat,
        double[] yTrain,
        double[] baseTrain,
        int n,
        int nFeat,
        double[] parameters,
        double[] gradOut)
    {
        double bias = parameters[0];
        int dim = nFeat + 1;
        double invN = 1.0 / n;
        double totalNll;
        double gb;

        if (n >= 16384)
        {
            int workers = Math.Clamp(Environment.ProcessorCount, 2, 16);
            int chunk = (n + workers - 1) / workers;
            double[] partialLoss = new double[workers];
            double[] partialGb = new double[workers];
            double[][] partialGw = new double[workers][];
            for (int w = 0; w < workers; w++) partialGw[w] = new double[nFeat];

            Parallel.For(0, workers, w =>
            {
                int start = w * chunk;
                if (start >= n) return;
                int end = Math.Min(n, start + chunk);
                double[] gw = partialGw[w];
                double locLoss = 0.0;
                double locGb = 0.0;

                for (int i = start; i < end; i++)
                {
                    int off = i * nFeat;
                    double z = baseTrain[i] + bias;
                    for (int c = 0; c < nFeat; c++)
                    {
                        z += zFlat[off + c] * parameters[c + 1];
                    }

                    double y = yTrain[i];
                    locLoss += Math.Max(z, 0.0) - z * y + Math.Log(1.0 + Math.Exp(-Math.Abs(z)));
                    double diff = Sigmoid(z) - y;
                    locGb += diff;
                    for (int c = 0; c < nFeat; c++)
                    {
                        gw[c] += diff * zFlat[off + c];
                    }
                }

                partialLoss[w] = locLoss;
                partialGb[w] = locGb;
            });

            totalNll = 0.0;
            gb = 0.0;
            Array.Clear(gradOut, 0, dim);
            for (int w = 0; w < workers; w++)
            {
                totalNll += partialLoss[w];
                gb += partialGb[w];
                double[] gw = partialGw[w];
                for (int c = 0; c < nFeat; c++)
                {
                    gradOut[c + 1] += gw[c];
                }
            }
        }
        else
        {
            totalNll = 0.0;
            gb = 0.0;
            Array.Clear(gradOut, 0, dim);
            for (int i = 0; i < n; i++)
            {
                int off = i * nFeat;
                double z = baseTrain[i] + bias;
                for (int c = 0; c < nFeat; c++)
                {
                    z += zFlat[off + c] * parameters[c + 1];
                }

                double y = yTrain[i];
                totalNll += Math.Max(z, 0.0) - z * y + Math.Log(1.0 + Math.Exp(-Math.Abs(z)));
                double diff = Sigmoid(z) - y;
                gb += diff;
                for (int c = 0; c < nFeat; c++)
                {
                    gradOut[c + 1] += diff * zFlat[off + c];
                }
            }
        }

        double regCoef = _l2Regularization * invN;
        double regLoss = 0.0;
        gradOut[0] = gb * invN;
        for (int c = 0; c < nFeat; c++)
        {
            double wc = parameters[c + 1];
            regLoss += wc * wc;
            gradOut[c + 1] = gradOut[c + 1] * invN + regCoef * wc;
        }

        return totalNll * invN + 0.5 * regCoef * regLoss;
    }

    private static void CopyFeatureRow(FeatureMatrix features, int row, double[] dst)
    {
        int nFeat = features.Columns;
        if (features.IsColumnar)
        {
            for (int c = 0; c < nFeat; c++)
            {
                dst[c] = features.GetColumn(c)[row];
            }
        }
        else if (!features.IsNative)
        {
            ReadOnlySpan<float> src = features.Span;
            int off = row * nFeat;
            for (int c = 0; c < nFeat; c++)
            {
                dst[c] = src[off + c];
            }
        }
        else
        {
            float[] tmp = ArrayPool<float>.Shared.Rent(nFeat);
            try
            {
                features.CopyRowTo(row, tmp.AsSpan(0, nFeat));
                for (int c = 0; c < nFeat; c++) dst[c] = tmp[c];
            }
            finally
            {
                ArrayPool<float>.Shared.Return(tmp);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double Sigmoid(double z)
    {
        if (z >= 0.0)
        {
            return 1.0 / (1.0 + Math.Exp(-z));
        }
        double ez = Math.Exp(z);
        return ez / (1.0 + ez);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double Dot(double[] a, double[] b)
    {
        double sum = 0.0;
        for (int i = 0; i < a.Length; i++) sum += a[i] * b[i];
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddScaled(double[] target, double[] addend, double scale)
    {
        for (int i = 0; i < target.Length; i++) target[i] += scale * addend[i];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double MaxAbs(double[] v)
    {
        double best = 0.0;
        for (int i = 0; i < v.Length; i++)
        {
            double a = Math.Abs(v[i]);
            if (a > best) best = a;
        }
        return best;
    }
}
