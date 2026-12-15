using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using Glacier.ML.Core;

namespace Glacier.ML.Trees;

/// <summary>
/// Fast, zero-allocation regression decision tree using variance (MSE) splitting
/// and flat contiguous <see cref="DecisionTreeNode"/> storage.
/// </summary>
public sealed class FastDecisionTreeRegressor : IPredictor, IEstimator<FastDecisionTreeRegressor>
{
    private DecisionTreeNode[] _nodes = Array.Empty<DecisionTreeNode>();
    private readonly int _maxDepth;
    private readonly int _minSamplesSplit;
    private readonly bool _extraTreesRandom;
    private readonly int _seed;
    private int _nFeatures;

    public int MaxDepth => _maxDepth;
    public int MinSamplesSplit => _minSamplesSplit;
    public int NFeatures => _nFeatures;
    public DecisionTreeNode[] Nodes => _nodes;

    public FastDecisionTreeRegressor(
        int maxDepth = 8,
        int minSamplesSplit = 2,
        bool extraTreesRandom = false,
        int seed = 42)
    {
        if (maxDepth <= 0) throw new ArgumentOutOfRangeException(nameof(maxDepth));
        if (minSamplesSplit < 2) throw new ArgumentOutOfRangeException(nameof(minSamplesSplit));
        _maxDepth = maxDepth;
        _minSamplesSplit = minSamplesSplit;
        _extraTreesRandom = extraTreesRandom;
        _seed = seed;
    }

    FastDecisionTreeRegressor IEstimator<FastDecisionTreeRegressor>.Fit(FeatureMatrix features, ReadOnlySpan<float> targets)
    {
        Fit(features, targets);
        return this;
    }

    public void Fit(
        FeatureMatrix features,
        ReadOnlySpan<float> targets,
        int[]? featureIndices = null,
        int[]? sampleIndices = null)
    {
        ArgumentNullException.ThrowIfNull(features);
        int numRows = features.Rows;
        int numCols = features.Columns;
        if (numRows <= 0) throw new ArgumentException("FeatureMatrix must contain at least one row.", nameof(features));
        if (targets.Length < numRows) throw new ArgumentException("Targets length must cover feature rows.", nameof(targets));
        if (sampleIndices != null && sampleIndices.Length == 0) throw new ArgumentException("Sample indices cannot be empty.", nameof(sampleIndices));

        _nFeatures = numCols;
        int[] activeFeatures = featureIndices ?? new int[numCols];
        if (featureIndices == null) for (int c = 0; c < numCols; c++) activeFeatures[c] = c;

        int[] samples = sampleIndices != null ? (int[])sampleIndices.Clone() : new int[numRows];
        if (sampleIndices == null) for (int i = 0; i < numRows; i++) samples[i] = i;

        var nodeList = new List<DecisionTreeNode>(128);
        var rng = _extraTreesRandom ? new Random(_seed) : null;

        if (features.IsColumnar)
        {
            BuildTreeColumnar(nodeList, features, targets, activeFeatures, samples, 0, samples.Length, 0, rng);
        }
        else
        {
            float[][] colData = new float[numCols][];
            for (int c = 0; c < numCols; c++)
            {
                colData[c] = new float[numRows];
                features.CopyColumn(c, colData[c]);
            }
            BuildTreeCols(nodeList, colData, targets, activeFeatures, samples, 0, samples.Length, 0, rng);
        }

        _nodes = nodeList.ToArray();
    }

    private int BuildTreeColumnar(
        List<DecisionTreeNode> nodeList,
        FeatureMatrix features,
        ReadOnlySpan<float> targets,
        int[] activeFeatures,
        int[] samples,
        int offset,
        int count,
        int depth,
        Random? rng)
    {
        ReadOnlySpan<int> slice = samples.AsSpan(offset, count);
        double sum = 0.0;
        for (int i = 0; i < count; i++) sum += targets[slice[i]];
        float mean = (float)(sum / count);

        if (depth >= _maxDepth || count < _minSamplesSplit)
        {
            int idx = nodeList.Count;
            nodeList.Add(DecisionTreeNode.CreateLeaf(mean));
            return idx;
        }

        int bestFeat = -1;
        float bestThresh = 0f;
        float bestGain = 0f;
        for (int fi = 0; fi < activeFeatures.Length; fi++)
        {
            int f = activeFeatures[fi];
            var (t, g) = SplitFinder.FindBestSplitRegression(features.GetColumn(f), targets, slice, _extraTreesRandom, rng);
            if (g > bestGain) { bestGain = g; bestFeat = f; bestThresh = t; }
        }

        if (bestGain <= 1e-9f || bestFeat == -1)
        {
            int idx = nodeList.Count;
            nodeList.Add(DecisionTreeNode.CreateLeaf(mean));
            return idx;
        }

        ReadOnlySpan<float> col = features.GetColumn(bestFeat);
        int left = offset, right = offset + count - 1;
        while (left <= right)
        {
            if (col[samples[left]] <= bestThresh) left++;
            else { (samples[left], samples[right]) = (samples[right], samples[left]); right--; }
        }
        int lc = left - offset, rc = count - lc;
        if (lc == 0 || rc == 0)
        {
            int idx = nodeList.Count;
            nodeList.Add(DecisionTreeNode.CreateLeaf(mean));
            return idx;
        }

        int nodeIdx = nodeList.Count;
        nodeList.Add(default);
        int lChild = BuildTreeColumnar(nodeList, features, targets, activeFeatures, samples, offset, lc, depth + 1, rng);
        int rChild = BuildTreeColumnar(nodeList, features, targets, activeFeatures, samples, left, rc, depth + 1, rng);
        nodeList[nodeIdx] = DecisionTreeNode.CreateBranch(bestFeat, bestThresh, lChild, rChild);
        return nodeIdx;
    }

    private int BuildTreeCols(
        List<DecisionTreeNode> nodeList,
        float[][] colData,
        ReadOnlySpan<float> targets,
        int[] activeFeatures,
        int[] samples,
        int offset,
        int count,
        int depth,
        Random? rng)
    {
        ReadOnlySpan<int> slice = samples.AsSpan(offset, count);
        double sum = 0.0;
        for (int i = 0; i < count; i++) sum += targets[slice[i]];
        float mean = (float)(sum / count);

        if (depth >= _maxDepth || count < _minSamplesSplit)
        {
            int idx = nodeList.Count;
            nodeList.Add(DecisionTreeNode.CreateLeaf(mean));
            return idx;
        }

        int bestFeat = -1;
        float bestThresh = 0f;
        float bestGain = 0f;
        for (int fi = 0; fi < activeFeatures.Length; fi++)
        {
            int f = activeFeatures[fi];
            var (t, g) = SplitFinder.FindBestSplitRegression(colData[f], targets, slice, _extraTreesRandom, rng);
            if (g > bestGain) { bestGain = g; bestFeat = f; bestThresh = t; }
        }

        if (bestGain <= 1e-9f || bestFeat == -1)
        {
            int idx = nodeList.Count;
            nodeList.Add(DecisionTreeNode.CreateLeaf(mean));
            return idx;
        }

        float[] col = colData[bestFeat];
        int left = offset, right = offset + count - 1;
        while (left <= right)
        {
            if (col[samples[left]] <= bestThresh) left++;
            else { (samples[left], samples[right]) = (samples[right], samples[left]); right--; }
        }
        int lc = left - offset, rc = count - lc;
        if (lc == 0 || rc == 0)
        {
            int idx = nodeList.Count;
            nodeList.Add(DecisionTreeNode.CreateLeaf(mean));
            return idx;
        }

        int nodeIdx = nodeList.Count;
        nodeList.Add(default);
        int lChild = BuildTreeCols(nodeList, colData, targets, activeFeatures, samples, offset, lc, depth + 1, rng);
        int rChild = BuildTreeCols(nodeList, colData, targets, activeFeatures, samples, left, rc, depth + 1, rng);
        nodeList[nodeIdx] = DecisionTreeNode.CreateBranch(bestFeat, bestThresh, lChild, rChild);
        return nodeIdx;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void Predict(FeatureMatrix features, Span<float> predictions)
    {
        ArgumentNullException.ThrowIfNull(features);
        if (_nodes.Length == 0 || _nFeatures <= 0)
            throw new InvalidOperationException("FastDecisionTreeRegressor must be fit before calling Predict.");
        int rows = features.Rows;
        if (features.Columns != _nFeatures)
            throw new ArgumentException($"Expected {_nFeatures} features but got {features.Columns}.", nameof(features));
        if (predictions.Length < rows)
            throw new ArgumentException("Predictions span is smaller than feature rows.", nameof(predictions));

        if (features.IsColumnar)
        {
            for (int r = 0; r < rows; r++) predictions[r] = PredictRowColumnar(features, r);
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
        if (_nodes.Length == 0 || _nFeatures <= 0)
            throw new InvalidOperationException("FastDecisionTreeRegressor must be fit before calling PredictRow.");
        if (row.Length != _nFeatures)
            throw new ArgumentException($"Expected {_nFeatures} features but got {row.Length}.", nameof(row));

        int curr = 0;
        while (!_nodes[curr].IsLeaf)
        {
            int feat = _nodes[curr].FeatureIndex;
            curr = row[feat] <= _nodes[curr].Threshold ? _nodes[curr].LeftChild : _nodes[curr].RightChild;
        }
        return _nodes[curr].LeafValue;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float PredictRowColumnar(FeatureMatrix features, int rowIndex)
    {
        if (_nodes.Length == 0 || _nFeatures <= 0)
            throw new InvalidOperationException("FastDecisionTreeRegressor must be fit before calling PredictRowColumnar.");
        int curr = 0;
        while (!_nodes[curr].IsLeaf)
        {
            int feat = _nodes[curr].FeatureIndex;
            curr = features.GetColumn(feat)[rowIndex] <= _nodes[curr].Threshold ? _nodes[curr].LeftChild : _nodes[curr].RightChild;
        }
        return _nodes[curr].LeafValue;
    }
}
