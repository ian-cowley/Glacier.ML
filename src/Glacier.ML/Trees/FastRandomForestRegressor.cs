using System;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using Glacier.ML.Core;

namespace Glacier.ML.Trees;

/// <summary>
/// Multi-threaded Random Forest / ExtraTrees Regressor supporting parallel bootstrap training,
/// Out-of-Bag (OOB) R2 scoring, and zero-allocation single-row inference.
/// </summary>
public sealed class FastRandomForestRegressor : IPredictor, IEstimator<FastRandomForestRegressor>
{
    private readonly int _numTrees;
    private readonly int _maxDepth;
    private readonly int _minSamplesSplit;
    private readonly float _subsampleRatio;
    private readonly bool _useExtraTrees;
    private readonly int _seed;
    private readonly bool _computeOobScore;

    private FastDecisionTreeRegressor[] _trees = Array.Empty<FastDecisionTreeRegressor>();
    private int _nFeatures;

    public int NumTrees => _numTrees;
    public int MaxDepth => _maxDepth;
    public int NFeatures => _nFeatures;
    public FastDecisionTreeRegressor[] Trees => _trees;
    public float OutOfBagR2Score { get; private set; } = float.NaN;

    public FastRandomForestRegressor(
        int numTrees = 100,
        int maxDepth = 8,
        int minSamplesSplit = 2,
        float subsampleRatio = 0.8f,
        bool useExtraTrees = false,
        int seed = 42,
        bool computeOobScore = false)
    {
        if (numTrees <= 0) throw new ArgumentOutOfRangeException(nameof(numTrees));
        if (maxDepth <= 0) throw new ArgumentOutOfRangeException(nameof(maxDepth));
        if (minSamplesSplit < 2) throw new ArgumentOutOfRangeException(nameof(minSamplesSplit));
        if (!float.IsFinite(subsampleRatio) || subsampleRatio <= 0f || subsampleRatio > 1.0f)
            throw new ArgumentOutOfRangeException(nameof(subsampleRatio));

        _numTrees = numTrees;
        _maxDepth = maxDepth;
        _minSamplesSplit = minSamplesSplit;
        _subsampleRatio = subsampleRatio;
        _useExtraTrees = useExtraTrees;
        _seed = seed;
        _computeOobScore = computeOobScore;
    }

    FastRandomForestRegressor IEstimator<FastRandomForestRegressor>.Fit(FeatureMatrix features, ReadOnlySpan<float> targets)
    {
        Fit(features, targets);
        return this;
    }

    public unsafe void Fit(FeatureMatrix features, ReadOnlySpan<float> targets)
    {
        ArgumentNullException.ThrowIfNull(features);
        int totalRows = features.Rows;
        int totalCols = features.Columns;
        if (totalRows <= 0) throw new ArgumentException("FeatureMatrix must contain at least one row.", nameof(features));
        if (targets.Length < totalRows) throw new ArgumentException("Targets length must cover feature rows.", nameof(targets));

        _nFeatures = totalCols;
        int sampleSize = Math.Max(1, (int)(totalRows * _subsampleRatio));
        int maxFeatures = totalCols <= 4 ? totalCols : Math.Max(1, (int)MathF.Ceiling(totalCols / 3.0f));

        _trees = new FastDecisionTreeRegressor[_numTrees];
        bool[][]? oobMasks = _computeOobScore ? new bool[_numTrees][] : null;

        fixed (float* pTargets = targets)
        {
            nint targetsPtr = (nint)pTargets;
            Parallel.For(0, _numTrees, t =>
            {
                var rng = new Random(_seed + t * 31);
                int[] bootstrapIndices = new int[sampleSize];
                bool[]? inBag = oobMasks != null ? new bool[totalRows] : null;
                for (int s = 0; s < sampleSize; s++)
                {
                    int idx = rng.Next(0, totalRows);
                    bootstrapIndices[s] = idx;
                    if (inBag != null) inBag[idx] = true;
                }
                if (oobMasks != null) oobMasks[t] = inBag!;

                int[]? selectedFeatures = null;
                if (totalCols > 1 && maxFeatures < totalCols)
                {
                    int[] allCols = new int[totalCols];
                    for (int c = 0; c < totalCols; c++) allCols[c] = c;
                    for (int c = 0; c < maxFeatures; c++)
                    {
                        int swapIdx = rng.Next(c, totalCols);
                        (allCols[c], allCols[swapIdx]) = (allCols[swapIdx], allCols[c]);
                    }
                    selectedFeatures = new int[maxFeatures];
                    Array.Copy(allCols, selectedFeatures, maxFeatures);
                }

                var tree = new FastDecisionTreeRegressor(_maxDepth, _minSamplesSplit, _useExtraTrees, _seed + t * 97);
                tree.Fit(features, new ReadOnlySpan<float>((float*)targetsPtr, totalRows), selectedFeatures, bootstrapIndices);
                _trees[t] = tree;
            });
        }

        if (oobMasks != null)
        {
            double[] oobSum = new double[totalRows];
            int[] oobCount = new int[totalRows];
            float[] rowBuf = new float[totalCols];
            for (int r = 0; r < totalRows; r++)
            {
                features.CopyRowTo(r, rowBuf);
                for (int t = 0; t < _numTrees; t++)
                {
                    if (!oobMasks[t][r])
                    {
                        oobSum[r] += _trees[t].PredictRow(rowBuf);
                        oobCount[r]++;
                    }
                }
            }

            var validActual = new System.Collections.Generic.List<float>(totalRows);
            var validPred = new System.Collections.Generic.List<float>(totalRows);
            for (int r = 0; r < totalRows; r++)
            {
                if (oobCount[r] > 0)
                {
                    validActual.Add(targets[r]);
                    validPred.Add((float)(oobSum[r] / oobCount[r]));
                }
            }
            OutOfBagR2Score = validActual.Count >= 2
                ? Metrics.R2Score(validActual.ToArray(), validPred.ToArray())
                : float.NaN;
        }
        else
        {
            OutOfBagR2Score = float.NaN;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void Predict(FeatureMatrix features, Span<float> predictions)
    {
        ArgumentNullException.ThrowIfNull(features);
        if (_trees.Length == 0 || _nFeatures <= 0)
            throw new InvalidOperationException("FastRandomForestRegressor must be fit before calling Predict.");
        int rows = features.Rows;
        if (features.Columns != _nFeatures)
            throw new ArgumentException($"Expected {_nFeatures} features but got {features.Columns}.", nameof(features));
        if (predictions.Length < rows)
            throw new ArgumentException("Predictions span is smaller than feature rows.", nameof(predictions));

        if (features.IsColumnar)
        {
            for (int r = 0; r < rows; r++)
            {
                float sum = 0f;
                for (int t = 0; t < _trees.Length; t++) sum += _trees[t].PredictRowColumnar(features, r);
                predictions[r] = sum / _trees.Length;
            }
        }
        else
        {
            ReadOnlySpan<float> data = features.Span;
            int cols = _nFeatures;
            for (int r = 0; r < rows; r++) predictions[r] = PredictRow(data.Slice((int)((long)r * cols), cols));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float PredictRow(ReadOnlySpan<float> row)
    {
        if (_trees.Length == 0 || _nFeatures <= 0)
            throw new InvalidOperationException("FastRandomForestRegressor must be fit before calling PredictRow.");
        if (row.Length != _nFeatures)
            throw new ArgumentException($"Expected {_nFeatures} features but got {row.Length}.", nameof(row));

        float sum = 0f;
        for (int t = 0; t < _trees.Length; t++) sum += _trees[t].PredictRow(row);
        return sum / _trees.Length;
    }
}
