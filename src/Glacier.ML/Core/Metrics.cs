using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace Glacier.ML.Core;

/// <summary>
/// Hardware-accelerated evaluation metrics for classification and regression.
/// </summary>
public static class Metrics
{
    /// <summary>
    /// Computes classification accuracy: (correct predictions) / (total predictions).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float Accuracy(ReadOnlySpan<float> actual, ReadOnlySpan<float> predicted)
    {
        if (actual.Length != predicted.Length)
            throw new ArgumentException("Actual and predicted spans must have equal length.");
        if (actual.Length == 0) return 0f;

        int count = actual.Length;
        int correct = 0;

        for (int i = 0; i < count; i++)
        {
            if (MathF.Round(actual[i]) == MathF.Round(predicted[i]))
            {
                correct++;
            }
        }

        return (float)correct / count;
    }

    /// <summary>
    /// Computes Mean Squared Error (MSE) using SIMD vectorization.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe float MeanSquaredError(ReadOnlySpan<float> actual, ReadOnlySpan<float> predicted)
    {
        if (actual.Length != predicted.Length)
            throw new ArgumentException("Actual and predicted spans must have equal length.");
        if (actual.Length == 0) return 0f;

        int length = actual.Length;
        float sumSquaredError = 0f;

        fixed (float* pAct = actual)
        fixed (float* pPred = predicted)
        {
            int i = 0;

            if (Vector512.IsHardwareAccelerated && length >= 16)
            {
                var vAcc = Vector512<float>.Zero;
                for (; i <= length - 16; i += 16)
                {
                    var diff = Vector512.Subtract(Vector512.Load(pAct + i), Vector512.Load(pPred + i));
                    vAcc = Vector512.Add(vAcc, Vector512.Multiply(diff, diff));
                }
                sumSquaredError += Vector512.Sum(vAcc);
            }
            else if (Vector256.IsHardwareAccelerated && length >= 8)
            {
                var vAcc = Vector256<float>.Zero;
                for (; i <= length - 8; i += 8)
                {
                    var diff = Vector256.Subtract(Vector256.Load(pAct + i), Vector256.Load(pPred + i));
                    vAcc = Vector256.Add(vAcc, Vector256.Multiply(diff, diff));
                }
                sumSquaredError += Vector256.Sum(vAcc);
            }

            for (; i < length; i++)
            {
                float diff = pAct[i] - pPred[i];
                sumSquaredError += diff * diff;
            }
        }

        return sumSquaredError / length;
    }

    /// <summary>
    /// Computes R2 (Coefficient of Determination) regression score.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float R2Score(ReadOnlySpan<float> actual, ReadOnlySpan<float> predicted)
    {
        if (actual.Length != predicted.Length || actual.Length == 0)
            throw new ArgumentException("Actual and predicted spans must have equal non-zero length.");

        float sum = 0f;
        for (int i = 0; i < actual.Length; i++) sum += actual[i];
        float mean = sum / actual.Length;

        float ssTot = 0f;
        float ssRes = 0f;

        for (int i = 0; i < actual.Length; i++)
        {
            float diffTot = actual[i] - mean;
            ssTot += diffTot * diffTot;

            float diffRes = actual[i] - predicted[i];
            ssRes += diffRes * diffRes;
        }

        if (ssTot == 0f) return 1f;
        return 1f - (ssRes / ssTot);
    }

    /// <summary>Computes binary cross-entropy log loss.</summary>
    public static float LogLoss(ReadOnlySpan<int> actual, ReadOnlySpan<float> predictedProbabilities, float epsilon = 1e-7f)
    {
        if (actual.Length != predictedProbabilities.Length)
            throw new ArgumentException("Spans must have equal length.");
        if (actual.IsEmpty)
            return 0f;

        double sum = 0.0;
        for (int i = 0; i < actual.Length; i++)
        {
            double p = Math.Clamp(predictedProbabilities[i], epsilon, 1f - epsilon);
            sum += actual[i] == 1 ? -Math.Log(p) : -Math.Log(1.0 - p);
        }

        return (float)(sum / actual.Length);
    }

    /// <summary>Computes multi-class cross-entropy log loss from row-major probabilities [n * numClasses].</summary>
    public static float MultiClassLogLoss(ReadOnlySpan<int> actualClasses, ReadOnlySpan<float> probabilities, int numClasses, float epsilon = 1e-7f)
    {
        if (numClasses <= 0) throw new ArgumentOutOfRangeException(nameof(numClasses));
        if (probabilities.Length != actualClasses.Length * numClasses)
            throw new ArgumentException("Probability span length must match actualClasses.Length * numClasses.");
        if (actualClasses.IsEmpty) return 0f;

        double sum = 0.0;
        for (int i = 0; i < actualClasses.Length; i++)
        {
            int c = actualClasses[i];
            if ((uint)c >= (uint)numClasses)
                throw new ArgumentOutOfRangeException(nameof(actualClasses), $"Class index {c} out of range [0, {numClasses}).");
            double p = Math.Clamp(probabilities[i * numClasses + c], epsilon, 1f - epsilon);
            sum -= Math.Log(p);
        }

        return (float)(sum / actualClasses.Length);
    }

    /// <summary>Computes binary ROC-AUC using rank-averaged Mann-Whitney U statistic.</summary>
    public static float RocAuc(ReadOnlySpan<int> actual, ReadOnlySpan<float> scores)
    {
        if (actual.Length != scores.Length)
            throw new ArgumentException("Spans must have equal length.");
        if (actual.IsEmpty) return 0f;

        int n = actual.Length;
        int pos = 0;
        int neg = 0;
        int[] indices = new int[n];
        for (int i = 0; i < n; i++)
        {
            indices[i] = i;
            if (actual[i] == 1) pos++;
            else neg++;
        }

        if (pos == 0 || neg == 0)
            return 0.5f;

        float[] scoreArr = scores.ToArray();
        Array.Sort(scoreArr, indices);

        double rankSumPos = 0.0;
        int iIdx = 0;
        while (iIdx < n)
        {
            int j = iIdx + 1;
            while (j < n && scoreArr[j] == scoreArr[iIdx])
                j++;

            double avgRank = 0.5 * (iIdx + 1 + j);
            for (int k = iIdx; k < j; k++)
            {
                if (actual[indices[k]] == 1)
                    rankSumPos += avgRank;
            }
            iIdx = j;
        }

        double u = rankSumPos - (pos * (pos + 1.0)) * 0.5;
        return (float)(u / ((double)pos * neg));
    }

    /// <summary>Computes binary Precision-Recall AUC via step-wise integration.</summary>
    public static float PrAuc(ReadOnlySpan<int> actual, ReadOnlySpan<float> scores)
    {
        if (actual.Length != scores.Length)
            throw new ArgumentException("Spans must have equal length.");
        int n = actual.Length;
        if (n == 0) return 0f;

        int totalPos = 0;
        int[] indices = new int[n];
        float[] scoreArr = new float[n];
        for (int i = 0; i < n; i++)
        {
            indices[i] = i;
            scoreArr[i] = scores[i];
            if (actual[i] == 1) totalPos++;
        }
        if (totalPos == 0) return 0f;

        Array.Sort(scoreArr, indices);
        double area = 0.0;
        int tp = 0;
        int fp = 0;
        double prevRecall = 0.0;

        for (int i = n - 1; i >= 0; i--)
        {
            if (actual[indices[i]] == 1) tp++;
            else fp++;

            if (i == 0 || scoreArr[i - 1] != scoreArr[i])
            {
                double precision = (double)tp / (tp + fp);
                double recall = (double)tp / totalPos;
                area += (recall - prevRecall) * precision;
                prevRecall = recall;
            }
        }

        return (float)area;
    }

    /// <summary>Computes binary precision for positive class == 1.</summary>
    public static float Precision(ReadOnlySpan<int> actual, ReadOnlySpan<int> predicted, int positiveClass = 1)
    {
        if (actual.Length != predicted.Length)
            throw new ArgumentException("Spans must have equal length.");
        int tp = 0, fp = 0;
        for (int i = 0; i < actual.Length; i++)
        {
            if (predicted[i] == positiveClass)
            {
                if (actual[i] == positiveClass) tp++;
                else fp++;
            }
        }
        return tp + fp == 0 ? 0f : (float)tp / (tp + fp);
    }

    /// <summary>Computes binary recall for positive class == 1.</summary>
    public static float Recall(ReadOnlySpan<int> actual, ReadOnlySpan<int> predicted, int positiveClass = 1)
    {
        if (actual.Length != predicted.Length)
            throw new ArgumentException("Spans must have equal length.");
        int tp = 0, fn = 0;
        for (int i = 0; i < actual.Length; i++)
        {
            if (actual[i] == positiveClass)
            {
                if (predicted[i] == positiveClass) tp++;
                else fn++;
            }
        }
        return tp + fn == 0 ? 0f : (float)tp / (tp + fn);
    }

    /// <summary>Computes binary F1 score.</summary>
    public static float F1Score(ReadOnlySpan<int> actual, ReadOnlySpan<int> predicted, int positiveClass = 1)
    {
        float p = Precision(actual, predicted, positiveClass);
        float r = Recall(actual, predicted, positiveClass);
        return (p + r) == 0f ? 0f : (2f * p * r) / (p + r);
    }

    /// <summary>Computes Mean Absolute Error (MAE).</summary>
    public static float Mae(ReadOnlySpan<float> actual, ReadOnlySpan<float> predicted)
    {
        if (actual.Length != predicted.Length)
            throw new ArgumentException("Spans must have equal length.");
        if (actual.IsEmpty) return 0f;

        double sum = 0.0;
        for (int i = 0; i < actual.Length; i++)
            sum += Math.Abs(actual[i] - predicted[i]);
        return (float)(sum / actual.Length);
    }

    /// <summary>Computes Root Mean Squared Error (RMSE).</summary>
    public static float Rmse(ReadOnlySpan<float> actual, ReadOnlySpan<float> predicted) =>
        MathF.Sqrt(MeanSquaredError(actual, predicted));

    /// <summary>Computes Quantile / Pinball loss for quantile alpha in (0, 1).</summary>
    public static float PinballLoss(ReadOnlySpan<float> actual, ReadOnlySpan<float> predicted, float alpha)
    {
        if (actual.Length != predicted.Length)
            throw new ArgumentException("Spans must have equal length.");
        if (alpha <= 0f || alpha >= 1f)
            throw new ArgumentOutOfRangeException(nameof(alpha));
        if (actual.IsEmpty) return 0f;

        double sum = 0.0;
        for (int i = 0; i < actual.Length; i++)
        {
            double diff = actual[i] - predicted[i];
            sum += diff >= 0.0 ? alpha * diff : (alpha - 1.0) * diff;
        }
        return (float)(sum / actual.Length);
    }

    /// <summary>Computes mean Huber loss with threshold delta &gt; 0.</summary>
    public static float HuberLoss(ReadOnlySpan<float> actual, ReadOnlySpan<float> predicted, float delta = 1.0f)
    {
        if (actual.Length != predicted.Length)
            throw new ArgumentException("Spans must have equal length.");
        if (delta <= 0f)
            throw new ArgumentOutOfRangeException(nameof(delta));
        if (actual.IsEmpty) return 0f;

        double sum = 0.0;
        for (int i = 0; i < actual.Length; i++)
        {
            double absErr = Math.Abs(actual[i] - predicted[i]);
            sum += absErr <= delta
                ? 0.5 * absErr * absErr
                : delta * (absErr - 0.5 * delta);
        }
        return (float)(sum / actual.Length);
    }

    /// <summary>Computes confusion matrix [numClasses, numClasses] indexed as [actual, predicted].</summary>
    public static int[,] ConfusionMatrix(ReadOnlySpan<int> actual, ReadOnlySpan<int> predicted, int numClasses)
    {
        if (actual.Length != predicted.Length)
            throw new ArgumentException("Spans must have equal length.");
        if (numClasses <= 0)
            throw new ArgumentOutOfRangeException(nameof(numClasses));

        var matrix = new int[numClasses, numClasses];
        for (int i = 0; i < actual.Length; i++)
        {
            int a = actual[i];
            int p = predicted[i];
            if ((uint)a < (uint)numClasses && (uint)p < (uint)numClasses)
                matrix[a, p]++;
        }
        return matrix;
    }

    /// <summary>Computes mean Silhouette Coefficient over cluster labels (ignoring noise label &lt; 0).</summary>
    public static float SilhouetteScore(FeatureMatrix features, ReadOnlySpan<int> labels)
    {
        if (features.Rows != labels.Length)
            throw new ArgumentException("Label count must match row count.");
        int n = features.Rows;
        int d = features.Columns;
        if (n < 2) return 0f;

        var clusters = new Dictionary<int, List<int>>();
        for (int i = 0; i < n; i++)
        {
            int lbl = labels[i];
            if (lbl < 0) continue;
            if (!clusters.TryGetValue(lbl, out var list))
            {
                list = new List<int>();
                clusters[lbl] = list;
            }
            list.Add(i);
        }

        if (clusters.Count < 2)
            return 0f;

        double total = 0.0;
        int validCount = 0;
        float[] rowI = new float[d];
        float[] rowJ = new float[d];

        for (int i = 0; i < n; i++)
        {
            int lblI = labels[i];
            if (lblI < 0) continue;
            var ownCluster = clusters[lblI];
            if (ownCluster.Count <= 1)
            {
                validCount++;
                continue;
            }

            features.CopyRowTo(i, rowI);

            double sumA = 0.0;
            for (int k = 0; k < ownCluster.Count; k++)
            {
                int j = ownCluster[k];
                if (j == i) continue;
                features.CopyRowTo(j, rowJ);
                sumA += EuclideanDistance(rowI, rowJ);
            }
            double a = sumA / (ownCluster.Count - 1);

            double b = double.PositiveInfinity;
            foreach (var kv in clusters)
            {
                if (kv.Key == lblI) continue;
                double sumOther = 0.0;
                var other = kv.Value;
                for (int k = 0; k < other.Count; k++)
                {
                    features.CopyRowTo(other[k], rowJ);
                    sumOther += EuclideanDistance(rowI, rowJ);
                }
                double meanOther = sumOther / other.Count;
                if (meanOther < b) b = meanOther;
            }

            double denom = Math.Max(a, b);
            if (denom > 0.0)
                total += (b - a) / denom;
            validCount++;
        }

        return validCount == 0 ? 0f : (float)(total / validCount);
    }

    private static double EuclideanDistance(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double sum = 0.0;
        for (int i = 0; i < a.Length; i++)
        {
            double diff = a[i] - b[i];
            sum += diff * diff;
        }
        return Math.Sqrt(sum);
    }
}
