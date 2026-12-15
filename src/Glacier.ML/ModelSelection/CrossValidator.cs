using System;
using System.Collections.Generic;
using Glacier.ML.Core;

namespace Glacier.ML.ModelSelection;

public readonly record struct DataSplit(int[] TrainIndices, int[] ValidationIndices);

public sealed record CrossValidationResult(
    double[] FoldScores,
    double MeanScore,
    double StdScore,
    float[] OutOfFoldPredictions);

/// <summary>
/// Cross-validation splitters (<see cref="KFold"/>, <see cref="StratifiedKFold"/>, <see cref="TimeSeriesSplit"/>)
/// and reflection-free <see cref="CrossValidate{TModel}"/> runner.
/// </summary>
public static class CrossValidator
{
    public static DataSplit[] KFold(int numRows, int nSplits = 5, bool shuffle = true, int seed = 42)
    {
        if (numRows < nSplits || nSplits < 2)
            throw new ArgumentOutOfRangeException(nameof(nSplits), "Need at least 2 splits and numRows >= nSplits.");

        int[] indices = new int[numRows];
        for (int i = 0; i < numRows; i++) indices[i] = i;

        if (shuffle)
        {
            var rng = new Random(seed);
            for (int i = numRows - 1; i > 0; i--)
            {
                int j = rng.Next(i + 1);
                (indices[i], indices[j]) = (indices[j], indices[i]);
            }
        }

        var splits = new DataSplit[nSplits];
        int baseSize = numRows / nSplits;
        int rem = numRows % nSplits;
        int start = 0;

        for (int f = 0; f < nSplits; f++)
        {
            int valLen = baseSize + (f < rem ? 1 : 0);
            int[] val = new int[valLen];
            int[] tr = new int[numRows - valLen];
            Array.Copy(indices, start, val, 0, valLen);
            if (start > 0) Array.Copy(indices, 0, tr, 0, start);
            if (start + valLen < numRows) Array.Copy(indices, start + valLen, tr, start, numRows - start - valLen);
            splits[f] = new DataSplit(tr, val);
            start += valLen;
        }
        return splits;
    }

    public static DataSplit[] StratifiedKFold(ReadOnlySpan<float> targets, int nSplits = 5, bool shuffle = true, int seed = 42)
    {
        int n = targets.Length;
        if (n < nSplits || nSplits < 2)
            throw new ArgumentOutOfRangeException(nameof(nSplits));

        var byClass = new Dictionary<int, List<int>>();
        for (int i = 0; i < n; i++)
        {
            int cls = (int)MathF.Round(targets[i]);
            if (!byClass.TryGetValue(cls, out var list))
            {
                list = new List<int>();
                byClass[cls] = list;
            }
            list.Add(i);
        }

        var rng = new Random(seed);
        var foldValLists = new List<int>[nSplits];
        for (int f = 0; f < nSplits; f++) foldValLists[f] = new List<int>();

        foreach (var list in byClass.Values)
        {
            if (shuffle)
            {
                for (int i = list.Count - 1; i > 0; i--)
                {
                    int j = rng.Next(i + 1);
                    (list[i], list[j]) = (list[j], list[i]);
                }
            }
            for (int i = 0; i < list.Count; i++)
            {
                foldValLists[i % nSplits].Add(list[i]);
            }
        }

        var splits = new DataSplit[nSplits];
        bool[] isVal = new bool[n];
        for (int f = 0; f < nSplits; f++)
        {
            Array.Clear(isVal);
            int[] val = foldValLists[f].ToArray();
            for (int i = 0; i < val.Length; i++) isVal[val[i]] = true;
            int[] tr = new int[n - val.Length];
            int k = 0;
            for (int i = 0; i < n; i++) if (!isVal[i]) tr[k++] = i;
            splits[f] = new DataSplit(tr, val);
        }
        return splits;
    }

    public static DataSplit[] TimeSeriesSplit(int numRows, int nSplits = 5, int gap = 0)
    {
        if (nSplits < 2 || numRows < nSplits + 1 + gap)
            throw new ArgumentOutOfRangeException(nameof(nSplits));

        int usable = numRows - gap;
        int foldSize = usable / (nSplits + 1);
        if (foldSize <= 0) throw new ArgumentException("Insufficient rows for TimeSeriesSplit.");

        var splits = new DataSplit[nSplits];
        int firstTrainEnd = usable - nSplits * foldSize;
        for (int f = 0; f < nSplits; f++)
        {
            int trLen = firstTrainEnd + f * foldSize;
            int valStart = trLen + gap;
            int valLen = foldSize;
            int[] tr = new int[trLen];
            int[] val = new int[valLen];
            for (int i = 0; i < trLen; i++) tr[i] = i;
            for (int i = 0; i < valLen; i++) val[i] = valStart + i;
            splits[f] = new DataSplit(tr, val);
        }
        return splits;
    }

    public static CrossValidationResult CrossValidate<TModel>(
        FeatureMatrix features,
        ReadOnlySpan<float> targets,
        DataSplit[] splits,
        Func<TModel> estimatorFactory,
        Func<ReadOnlySpan<float>, ReadOnlySpan<float>, float> scoreFn)
        where TModel : class, IEstimator<TModel>, IPredictor
    {
        ArgumentNullException.ThrowIfNull(features);
        ArgumentNullException.ThrowIfNull(splits);
        ArgumentNullException.ThrowIfNull(estimatorFactory);
        ArgumentNullException.ThrowIfNull(scoreFn);

        int cols = features.Columns;
        int n = features.Rows;
        double[] foldScores = new double[splits.Length];
        float[] oof = new float[n];
        Array.Fill(oof, float.NaN);

        for (int f = 0; f < splits.Length; f++)
        {
            int[] trIdx = splits[f].TrainIndices;
            int[] vaIdx = splits[f].ValidationIndices;

            using var trMat = SliceRows(features, trIdx);
            using var vaMat = SliceRows(features, vaIdx);
            float[] trY = new float[trIdx.Length];
            float[] vaY = new float[vaIdx.Length];
            for (int i = 0; i < trIdx.Length; i++) trY[i] = targets[trIdx[i]];
            for (int i = 0; i < vaIdx.Length; i++) vaY[i] = targets[vaIdx[i]];

            TModel model = estimatorFactory().Fit(trMat, trY);
            float[] vaPred = new float[vaIdx.Length];
            model.Predict(vaMat, vaPred);
            foldScores[f] = scoreFn(vaY, vaPred);

            for (int i = 0; i < vaIdx.Length; i++) oof[vaIdx[i]] = vaPred[i];
        }

        double sum = 0.0;
        for (int f = 0; f < foldScores.Length; f++) sum += foldScores[f];
        double mean = sum / foldScores.Length;
        double sq = 0.0;
        for (int f = 0; f < foldScores.Length; f++) { double d = foldScores[f] - mean; sq += d * d; }
        double std = Math.Sqrt(sq / foldScores.Length);

        return new CrossValidationResult(foldScores, mean, std, oof);
    }

    internal static FeatureMatrix SliceRows(FeatureMatrix src, int[] rowIndices)
    {
        int cols = src.Columns;
        var dst = new FeatureMatrix(rowIndices.Length, cols, src.FeatureNames);
        for (int i = 0; i < rowIndices.Length; i++)
        {
            src.CopyRowTo(rowIndices[i], dst.GetRowSpan(i));
        }
        return dst;
    }
}
