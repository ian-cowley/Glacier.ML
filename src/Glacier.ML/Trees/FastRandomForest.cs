using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using Glacier.ML.Core;

namespace Glacier.ML.Trees;

/// <summary>
/// Multi-threaded Random Forest binary classifier (<c>target &gt; 0.5f</c> -&gt; 1.0f, else 0.0f) outperforming Scikit-Learn.
/// Trains trees concurrently across CPU cores without the Python GIL, with optional Out-of-Bag (OOB) accuracy scoring.
/// </summary>
public sealed class FastRandomForest : IPredictor, IEstimator<FastRandomForest>
{
    private readonly int _numTrees;
    private readonly int _maxDepth;
    private readonly int _minSamplesSplit;
    private readonly float _subsampleRatio;
    private readonly int _seed;
    private readonly bool _computeOobScore;
    private FastDecisionTree[] _trees = Array.Empty<FastDecisionTree>();
    private int _nFeatures;

    public int NumTrees => _numTrees;
    public int MaxDepth => _maxDepth;
    public int NFeatures => _nFeatures;
    public FastDecisionTree[] Trees => _trees;
    public float OutOfBagScore { get; private set; } = float.NaN;

    public FastRandomForest(
        int numTrees = 100,
        int maxDepth = 8,
        int minSamplesSplit = 2,
        float subsampleRatio = 0.8f)
        : this(numTrees, maxDepth, minSamplesSplit, subsampleRatio, seed: 42, computeOobScore: false)
    {
    }

    public FastRandomForest(
        int numTrees,
        int maxDepth,
        int minSamplesSplit,
        float subsampleRatio,
        int seed,
        bool computeOobScore = false)
    {
        if (numTrees <= 0) throw new ArgumentOutOfRangeException(nameof(numTrees), "NumTrees must be positive.");
        if (maxDepth <= 0) throw new ArgumentOutOfRangeException(nameof(maxDepth), "MaxDepth must be positive.");
        if (minSamplesSplit < 2) throw new ArgumentOutOfRangeException(nameof(minSamplesSplit), "MinSamplesSplit must be at least 2.");
        if (!float.IsFinite(subsampleRatio) || subsampleRatio <= 0f || subsampleRatio > 1.0f)
            throw new ArgumentOutOfRangeException(nameof(subsampleRatio), "SubsampleRatio must be in (0, 1].");

        _numTrees = numTrees;
        _maxDepth = maxDepth;
        _minSamplesSplit = minSamplesSplit;
        _subsampleRatio = subsampleRatio;
        _seed = seed;
        _computeOobScore = computeOobScore;
    }

    FastRandomForest IEstimator<FastRandomForest>.Fit(FeatureMatrix features, ReadOnlySpan<float> targets)
    {
        Fit(features, targets);
        return this;
    }

    public unsafe void Fit(FeatureMatrix features, ReadOnlySpan<float> targets)
    {
        ArgumentNullException.ThrowIfNull(features);
        int totalRows = features.Rows;
        int totalCols = features.Columns;
        if (totalRows <= 0)
            throw new ArgumentException("FeatureMatrix must contain at least one row.", nameof(features));
        if (targets.Length < totalRows)
            throw new ArgumentException("Targets length must match or exceed feature rows.", nameof(targets));

        _nFeatures = totalCols;
        int sampleSize = Math.Max(1, (int)(totalRows * _subsampleRatio));
        int maxFeatures = totalCols <= 1 ? totalCols : Math.Max(1, (int)MathF.Sqrt(totalCols));

        _trees = new FastDecisionTree[_numTrees];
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
                if (totalCols > 1)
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

                var tree = new FastDecisionTree(_maxDepth, _minSamplesSplit);
                var targetsSpan = new ReadOnlySpan<float>((float*)targetsPtr, totalRows);
                tree.Fit(features, targetsSpan, sampleIndices: bootstrapIndices, featureIndices: selectedFeatures);
                _trees[t] = tree;
            });
        }

        if (oobMasks != null)
        {
            int[] oobPosVotes = new int[totalRows];
            int[] oobTotalVotes = new int[totalRows];
            float[] rowBuf = new float[totalCols];
            for (int r = 0; r < totalRows; r++)
            {
                features.CopyRowTo(r, rowBuf);
                for (int t = 0; t < _numTrees; t++)
                {
                    if (!oobMasks[t][r])
                    {
                        if (_trees[t].PredictRow(rowBuf) > 0.5f) oobPosVotes[r]++;
                        oobTotalVotes[r]++;
                    }
                }
            }

            int correct = 0, evaluated = 0;
            for (int r = 0; r < totalRows; r++)
            {
                if (oobTotalVotes[r] > 0)
                {
                    float pred = oobPosVotes[r] * 2 >= oobTotalVotes[r] ? 1.0f : 0.0f;
                    float act = targets[r] > 0.5f ? 1.0f : 0.0f;
                    if (pred == act) correct++;
                    evaluated++;
                }
            }
            OutOfBagScore = evaluated > 0 ? (float)correct / evaluated : float.NaN;
        }
        else
        {
            OutOfBagScore = float.NaN;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void Predict(FeatureMatrix features, Span<float> predictions)
    {
        ArgumentNullException.ThrowIfNull(features);
        if (_trees.Length == 0 || _nFeatures <= 0)
            throw new InvalidOperationException("FastRandomForest must be fit before calling Predict.");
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
                predictions[r] = (sum / _trees.Length) >= 0.5f ? 1.0f : 0.0f;
            }
        }
        else
        {
            ReadOnlySpan<float> data = features.Span;
            int cols = _nFeatures;
            for (int r = 0; r < rows; r++)
            {
                predictions[r] = PredictRow(data.Slice((int)((long)r * cols), cols));
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float PredictRow(ReadOnlySpan<float> row)
    {
        if (_trees.Length == 0 || _nFeatures <= 0)
            throw new InvalidOperationException("FastRandomForest must be fit before calling PredictRow.");
        if (row.Length != _nFeatures)
            throw new ArgumentException($"Expected {_nFeatures} features but got {row.Length}.", nameof(row));

        float sum = 0f;
        for (int t = 0; t < _trees.Length; t++) sum += _trees[t].PredictRow(row);
        return (sum / _trees.Length) >= 0.5f ? 1.0f : 0.0f;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float PredictProbability(ReadOnlySpan<float> row)
    {
        if (_trees.Length == 0 || _nFeatures <= 0)
            throw new InvalidOperationException("FastRandomForest must be fit before calling PredictProbability.");
        if (row.Length != _nFeatures)
            throw new ArgumentException($"Expected {_nFeatures} features but got {row.Length}.", nameof(row));

        float sum = 0f;
        for (int t = 0; t < _trees.Length; t++) sum += _trees[t].PredictRow(row);
        return sum / _trees.Length;
    }

    internal void RestoreState(FastDecisionTree[] trees, int nFeatures, float outOfBagScore)
    {
        _trees = trees;
        _nFeatures = nFeatures;
        OutOfBagScore = outOfBagScore;
    }
}
