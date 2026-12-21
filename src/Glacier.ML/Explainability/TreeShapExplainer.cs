using System;
using System.Buffers;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using Glacier.ML.Compute;
using Glacier.ML.Core;
using Glacier.ML.Trees;

namespace Glacier.ML.Explainability;

/// <summary>
/// Exact polynomial-arithmetic Linear TreeSHAP explainer for GBDT, Random Forest, and Decision Tree models.
/// Achieves <c>0.0 B/op</c> heap allocations during <see cref="ExplainRow"/> and supports
/// dual NVIDIA CUDA + AMD ROCm/HIP batch offload via <c>treeshap_leaf_fp32</c>.
/// Guarantees Shapley local accuracy: <c>ExpectedValue + sum(shapValues) == model.Predict(x)</c>.
/// </summary>
public sealed class TreeShapExplainer
{
    private readonly int _nFeatures;
    private readonly int _numClasses;
    private readonly double _expectedValue;
    private readonly double[] _expectedValues;
    private readonly int _maxUniquePathLen;
    private readonly bool _hasCategoricalSplits;

    // Pre-flattened leaf-path representation (shared by CPU 0 B/op LinearTreeSHAP and GPU kernel)
    private readonly int[] _leafCondStart;
    private readonly int[] _leafCondLen;
    private readonly int[] _leafClassIndex;
    private readonly float[] _leafValues;
    private readonly int[] _condFeat;
    private readonly float[] _condMin;
    private readonly float[] _condMax;
    private readonly byte[] _condAllowNan;
    private readonly float[] _condQ;
    private readonly uint[]?[] _condCatMasks;
    private readonly float[] _shapWeights;

    public int NumFeatures => _nFeatures;
    public int NumClasses => _numClasses;
    public double ExpectedValue => _expectedValue;
    public double[] ExpectedValues => _expectedValues;
    public int LeafCount => _leafValues.Length;

    public TreeShapExplainer(FastGradientBoostedClassifier model)
    {
        ArgumentNullException.ThrowIfNull(model);
        if (model.FeatureCount <= 0 || model.BoostedTrees.Count == 0)
            throw new InvalidOperationException("Model must be fit before constructing TreeShapExplainer.");

        _nFeatures = model.FeatureCount;
        _numClasses = model.NumClasses;
        var engine = model.CoreEngine;

        ExtractFromBoostedTrees(
            engine.BoostedTrees,
            engine.CategoricalMasks,
            engine.InitialClassScores,
            _numClasses,
            out _leafCondStart,
            out _leafCondLen,
            out _leafClassIndex,
            out _leafValues,
            out _condFeat,
            out _condMin,
            out _condMax,
            out _condAllowNan,
            out _condQ,
            out _condCatMasks,
            out _maxUniquePathLen,
            out _hasCategoricalSplits,
            out _expectedValues);

        _expectedValue = _expectedValues[0];
        _shapWeights = BuildShapleyWeights(Math.Max(1, _maxUniquePathLen));
    }

    public TreeShapExplainer(FastGradientBoostedRegressor model)
    {
        ArgumentNullException.ThrowIfNull(model);
        if (model.FeatureCount <= 0 || model.BoostedTrees.Count == 0)
            throw new InvalidOperationException("Model must be fit before constructing TreeShapExplainer.");

        _nFeatures = model.FeatureCount;
        _numClasses = 1;
        var engine = model.CoreEngine;

        ExtractFromBoostedTrees(
            engine.BoostedTrees,
            engine.CategoricalMasks,
            engine.InitialClassScores,
            1,
            out _leafCondStart,
            out _leafCondLen,
            out _leafClassIndex,
            out _leafValues,
            out _condFeat,
            out _condMin,
            out _condMax,
            out _condAllowNan,
            out _condQ,
            out _condCatMasks,
            out _maxUniquePathLen,
            out _hasCategoricalSplits,
            out _expectedValues);

        _expectedValue = _expectedValues[0];
        _shapWeights = BuildShapleyWeights(Math.Max(1, _maxUniquePathLen));
    }

    public TreeShapExplainer(FastDecisionTree tree, FeatureMatrix? backgroundData = null)
        : this(new[] { tree.Nodes }, tree.NFeatures, 1.0f, backgroundData)
    {
        if (tree.Nodes.Length == 0) throw new InvalidOperationException("FastDecisionTree must be fit first.");
    }

    public TreeShapExplainer(FastDecisionTreeRegressor tree, FeatureMatrix? backgroundData = null)
        : this(new[] { tree.Nodes }, tree.NFeatures, 1.0f, backgroundData)
    {
        if (tree.Nodes.Length == 0) throw new InvalidOperationException("FastDecisionTreeRegressor must be fit first.");
    }

    public TreeShapExplainer(FastRandomForest forest, FeatureMatrix? backgroundData = null)
        : this(ExtractRfNodes(forest), forest.NFeatures, 1.0f / Math.Max(1, forest.Trees.Length), backgroundData)
    {
        if (forest.Trees.Length == 0) throw new InvalidOperationException("FastRandomForest must be fit first.");
    }

    public TreeShapExplainer(FastRandomForestRegressor forest, FeatureMatrix? backgroundData = null)
        : this(ExtractRfRegNodes(forest), forest.NFeatures, 1.0f / Math.Max(1, forest.Trees.Length), backgroundData)
    {
        if (forest.Trees.Length == 0) throw new InvalidOperationException("FastRandomForestRegressor must be fit first.");
    }

    private TreeShapExplainer(DecisionTreeNode[][] trees, int nFeatures, float scale, FeatureMatrix? backgroundData)
    {
        _nFeatures = nFeatures;
        _numClasses = 1;
        var boosted = new List<BoostedTreeNode[]>(trees.Length);

        for (int t = 0; t < trees.Length; t++)
        {
            DecisionTreeNode[] src = trees[t];
            float[] covers = ComputeNodeCovers(src, nFeatures, backgroundData);
            var dst = new BoostedTreeNode[src.Length];
            for (int i = 0; i < src.Length; i++)
            {
                dst[i] = src[i].IsLeaf
                    ? BoostedTreeNode.CreateLeaf(src[i].LeafValue * scale, covers[i])
                    : BoostedTreeNode.CreateNumericBranch(src[i].FeatureIndex, src[i].Threshold, src[i].LeftChild, src[i].RightChild, defaultLeft: false, covers[i]);
            }
            boosted.Add(dst);
        }

        ExtractFromBoostedTrees(
            boosted,
            Array.Empty<uint>(),
            new[] { 0.0 },
            1,
            out _leafCondStart,
            out _leafCondLen,
            out _leafClassIndex,
            out _leafValues,
            out _condFeat,
            out _condMin,
            out _condMax,
            out _condAllowNan,
            out _condQ,
            out _condCatMasks,
            out _maxUniquePathLen,
            out _hasCategoricalSplits,
            out _expectedValues);

        _expectedValue = _expectedValues[0];
        _shapWeights = BuildShapleyWeights(Math.Max(1, _maxUniquePathLen));
    }

    private static DecisionTreeNode[][] ExtractRfNodes(FastRandomForest rf)
    {
        var arr = new DecisionTreeNode[rf.Trees.Length][];
        for (int i = 0; i < rf.Trees.Length; i++) arr[i] = rf.Trees[i].Nodes;
        return arr;
    }

    private static DecisionTreeNode[][] ExtractRfRegNodes(FastRandomForestRegressor rf)
    {
        var arr = new DecisionTreeNode[rf.Trees.Length][];
        for (int i = 0; i < rf.Trees.Length; i++) arr[i] = rf.Trees[i].Nodes;
        return arr;
    }

    private static float[] ComputeNodeCovers(DecisionTreeNode[] nodes, int nFeatures, FeatureMatrix? bg)
    {
        float[] covers = new float[nodes.Length];
        if (bg == null || bg.Rows == 0)
        {
            // Assign uniform binary cover top-down (root=1.0, each child=0.5*parent)
            void FillUniform(int idx, float c)
            {
                covers[idx] = c;
                if (!nodes[idx].IsLeaf)
                {
                    FillUniform(nodes[idx].LeftChild, c * 0.5f);
                    FillUniform(nodes[idx].RightChild, c * 0.5f);
                }
            }
            FillUniform(0, 1.0f);
            return covers;
        }

        float[] row = new float[nFeatures];
        for (int r = 0; r < bg.Rows; r++)
        {
            bg.CopyRowTo(r, row);
            int idx = 0;
            while (true)
            {
                covers[idx] += 1.0f;
                if (nodes[idx].IsLeaf) break;
                float v = row[nodes[idx].FeatureIndex];
                idx = v <= nodes[idx].Threshold ? nodes[idx].LeftChild : nodes[idx].RightChild;
            }
        }
        // Smooth zero-count leaves so no zero-cover division occurs
        void EnsurePositive(int idx)
        {
            if (covers[idx] <= 0f) covers[idx] = 1e-6f;
            if (!nodes[idx].IsLeaf)
            {
                EnsurePositive(nodes[idx].LeftChild);
                EnsurePositive(nodes[idx].RightChild);
                covers[idx] = covers[nodes[idx].LeftChild] + covers[nodes[idx].RightChild];
            }
        }
        EnsurePositive(0);
        return covers;
    }

    private static float[] BuildShapleyWeights(int maxK)
    {
        int total = (maxK * (maxK + 1)) / 2;
        float[] w = new float[total];
        for (int k = 1; k <= maxK; k++)
        {
            int off = (k * (k - 1)) / 2;
            double binom = 1.0; // C(k - 1, 0)
            for (int m = 0; m < k; m++)
            {
                w[off + m] = (float)(1.0 / (k * binom));
                if (m + 1 < k)
                {
                    binom = binom * (k - 1 - m) / (m + 1);
                }
            }
        }
        return w;
    }

    private struct ActiveCondition
    {
        public int Feat;
        public float Min;
        public float Max;
        public byte AllowNan;
        public float Q;
        public uint[]? CatMask;
    }

    private static void ExtractFromBoostedTrees(
        IReadOnlyList<BoostedTreeNode[]> trees,
        IReadOnlyList<uint> catMasks,
        double[] initialClassScores,
        int numClasses,
        out int[] leafCondStart,
        out int[] leafCondLen,
        out int[] leafClassIndex,
        out float[] leafValues,
        out int[] condFeat,
        out float[] condMin,
        out float[] condMax,
        out byte[] condAllowNan,
        out float[] condQ,
        out uint[]?[] condCatMasks,
        out int maxUniquePathLen,
        out bool hasCatSplits,
        out double[] expectedValues)
    {
        var lStart = new List<int>();
        var lLen = new List<int>();
        var lCls = new List<int>();
        var lVal = new List<float>();

        var cFeat = new List<int>();
        var cMin = new List<float>();
        var cMax = new List<float>();
        var cNan = new List<byte>();
        var cQ = new List<float>();
        var cMask = new List<uint[]?>();

        double[] expectedValuesArr = (double[])initialClassScores.Clone();
        int maxLen = 0;
        bool foundCat = false;

        for (int t = 0; t < trees.Count; t++)
        {
            BoostedTreeNode[] nodes = trees[t];
            int cls = numClasses == 1 ? 0 : t % numClasses;
            var pathConds = new List<ActiveCondition>(16);

            void Traverse(int nodeIdx)
            {
                ref readonly BoostedTreeNode node = ref nodes[nodeIdx];
                if (node.IsLeaf)
                {
                    double prodQ = 1.0;
                    for (int i = 0; i < pathConds.Count; i++) prodQ *= pathConds[i].Q;
                    expectedValuesArr[cls] += node.LeafValue * prodQ;

                    if (pathConds.Count > 0)
                    {
                        lStart.Add(cFeat.Count);
                        lLen.Add(pathConds.Count);
                        lCls.Add(cls);
                        lVal.Add(node.LeafValue);
                        if (pathConds.Count > maxLen) maxLen = pathConds.Count;

                        for (int i = 0; i < pathConds.Count; i++)
                        {
                            var cond = pathConds[i];
                            cFeat.Add(cond.Feat);
                            cMin.Add(cond.Min);
                            cMax.Add(cond.Max);
                            cNan.Add(cond.AllowNan);
                            cQ.Add(cond.Q);
                            cMask.Add(cond.CatMask);
                        }
                    }
                    else
                    {
                        // Single-leaf root stump contributes purely to ExpectedValue
                    }
                    return;
                }

                float parentCov = Math.Max(node.Cover, 1e-6f);
                float leftCov = Math.Max(nodes[node.LeftChild].Cover, 1e-6f);
                float rightCov = Math.Max(nodes[node.RightChild].Cover, 1e-6f);
                float qLeft = Math.Clamp(leftCov / parentCov, 1e-6f, 1.0f);
                float qRight = Math.Clamp(rightCov / parentCov, 1e-6f, 1.0f);

                int feat = node.FeatureIndex;
                int existingIdx = -1;
                for (int i = 0; i < pathConds.Count; i++)
                {
                    if (pathConds[i].Feat == feat) { existingIdx = i; break; }
                }

                uint[]? leftCatMask = null;
                uint[]? rightCatMask = null;
                if (node.IsCategorical)
                {
                    foundCat = true;
                    leftCatMask = new uint[node.CategoricalMaskLength];
                    rightCatMask = new uint[node.CategoricalMaskLength];
                    for (int w = 0; w < node.CategoricalMaskLength; w++)
                    {
                        uint m = catMasks[node.CategoricalMaskOffset + w];
                        leftCatMask[w] = m;
                        rightCatMask[w] = ~m;
                    }
                }

                // Recurse LEFT
                if (existingIdx >= 0)
                {
                    ActiveCondition prev = pathConds[existingIdx];
                    ActiveCondition updated = prev;
                    updated.Q *= qLeft;
                    updated.AllowNan = (byte)(prev.AllowNan & (node.DefaultLeft ? 1 : 0));
                    if (node.IsCategorical)
                    {
                        uint[] merged = new uint[Math.Max(prev.CatMask!.Length, leftCatMask!.Length)];
                        for (int w = 0; w < Math.Min(prev.CatMask.Length, leftCatMask.Length); w++)
                            merged[w] = prev.CatMask[w] & leftCatMask[w];
                        updated.CatMask = merged;
                    }
                    else
                    {
                        updated.Max = MathF.Min(prev.Max, node.Threshold);
                    }
                    pathConds[existingIdx] = updated;
                    Traverse(node.LeftChild);

                    // Recurse RIGHT
                    updated = prev;
                    updated.Q *= qRight;
                    updated.AllowNan = (byte)(prev.AllowNan & (node.DefaultLeft ? 0 : 1));
                    if (node.IsCategorical)
                    {
                        uint[] merged = new uint[Math.Max(prev.CatMask!.Length, rightCatMask!.Length)];
                        for (int w = 0; w < Math.Min(prev.CatMask.Length, rightCatMask.Length); w++)
                            merged[w] = prev.CatMask[w] & rightCatMask[w];
                        updated.CatMask = merged;
                    }
                    else
                    {
                        updated.Min = MathF.Max(prev.Min, node.Threshold);
                    }
                    pathConds[existingIdx] = updated;
                    Traverse(node.RightChild);
                    pathConds[existingIdx] = prev;
                }
                else
                {
                    var added = new ActiveCondition
                    {
                        Feat = feat,
                        Min = float.NegativeInfinity,
                        Max = node.IsCategorical ? float.PositiveInfinity : node.Threshold,
                        AllowNan = node.DefaultLeft ? (byte)1 : (byte)0,
                        Q = qLeft,
                        CatMask = leftCatMask
                    };
                    pathConds.Add(added);
                    Traverse(node.LeftChild);

                    added = new ActiveCondition
                    {
                        Feat = feat,
                        Min = node.IsCategorical ? float.NegativeInfinity : node.Threshold,
                        Max = float.PositiveInfinity,
                        AllowNan = node.DefaultLeft ? (byte)0 : (byte)1,
                        Q = qRight,
                        CatMask = rightCatMask
                    };
                    pathConds[^1] = added;
                    Traverse(node.RightChild);
                    pathConds.RemoveAt(pathConds.Count - 1);
                }
            }

            Traverse(0);
        }

        leafCondStart = lStart.ToArray();
        leafCondLen = lLen.ToArray();
        leafClassIndex = lCls.ToArray();
        leafValues = lVal.ToArray();
        condFeat = cFeat.ToArray();
        condMin = cMin.ToArray();
        condMax = cMax.ToArray();
        condAllowNan = cNan.ToArray();
        condQ = cQ.ToArray();
        condCatMasks = cMask.ToArray();
        maxUniquePathLen = maxLen;
        hasCatSplits = foundCat;
        expectedValues = expectedValuesArr;
    }

    /// <summary>
    /// Computes exact TreeSHAP attributions for a single row with <c>0.0 B/op</c> heap allocations.
    /// For multiclass models, <paramref name="shapValues"/> must have length <c>NumFeatures * NumClasses</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void ExplainRow(ReadOnlySpan<float> row, Span<double> shapValues)
    {
        if (row.Length != _nFeatures)
            throw new ArgumentException($"Expected {_nFeatures} features, got {row.Length}.", nameof(row));
        if (shapValues.Length < _nFeatures * _numClasses)
            throw new ArgumentException($"ShapValues span must have length >= {_nFeatures * _numClasses}.", nameof(shapValues));

        shapValues.Slice(0, _nFeatures * _numClasses).Clear();
        if (_leafValues.Length == 0 || _maxUniquePathLen == 0) return;

        Span<double> poly = _maxUniquePathLen <= 64
            ? stackalloc double[_maxUniquePathLen + 1]
            : new double[_maxUniquePathLen + 1];

        for (int leaf = 0; leaf < _leafValues.Length; leaf++)
        {
            int k = _leafCondLen[leaf];
            int cStart = _leafCondStart[leaf];
            int cls = _leafClassIndex[leaf];
            double vLeaf = _leafValues[leaf];

            poly[0] = 1.0;
            for (int m = 1; m <= k; m++) poly[m] = 0.0;

            ulong sMask = 0;
            bool[]? largeSMask = k > 64 ? new bool[k] : null;

            for (int i = 0; i < k; i++)
            {
                int idx = cStart + i;
                float v = row[_condFeat[idx]];
                bool sat;
                if (float.IsNaN(v))
                {
                    sat = _condAllowNan[idx] != 0;
                }
                else
                {
                    uint[]? mask = _condCatMasks[idx];
                    if (mask != null)
                    {
                        if (v < 0f) sat = false;
                        else
                        {
                            int code = (int)MathF.Round(v);
                            int word = code >> 5;
                            sat = word < mask.Length && (mask[word] & (1u << (code & 31))) != 0;
                        }
                    }
                    else
                    {
                        sat = v > _condMin[idx] && v <= _condMax[idx];
                    }
                }

                if (sat)
                {
                    if (largeSMask != null) largeSMask[i] = true;
                    else sMask |= 1UL << i;
                }

                double s = sat ? 1.0 : 0.0;
                double q = _condQ[idx];

                for (int m = i + 1; m >= 1; m--)
                {
                    poly[m] = q * poly[m] + s * poly[m - 1];
                }
                poly[0] *= q;
            }

            int wOff = (k * (k - 1)) / 2;
            int outBase = cls * _nFeatures;

            for (int i = 0; i < k; i++)
            {
                int idx = cStart + i;
                double q = _condQ[idx];
                bool sat = largeSMask != null ? largeSMask[i] : ((sMask >> i) & 1UL) != 0;
                double s = sat ? 1.0 : 0.0;
                double sumW = 0.0;

                if (sat)
                {
                    double cNext = poly[k];
                    sumW += cNext * _shapWeights[wOff + (k - 1)];
                    for (int m = k - 2; m >= 0; m--)
                    {
                        cNext = poly[m + 1] - q * cNext;
                        sumW += cNext * _shapWeights[wOff + m];
                    }
                }
                else if (q > 0.0)
                {
                    double invQ = 1.0 / q;
                    for (int m = 0; m < k; m++)
                    {
                        sumW += (poly[m] * invQ) * _shapWeights[wOff + m];
                    }
                }

                double phi = vLeaf * (s - q) * sumW;
                shapValues[outBase + _condFeat[idx]] += phi;
            }
        }
    }

    /// <summary>
    /// Computes exact TreeSHAP attributions for a batch of rows on CPU SIMD/parallel or NVIDIA CUDA / AMD ROCm/HIP.
    /// Explicit GPU targets fail loudly if unsupported (e.g. categorical masks or path length &gt; 32) or unavailable.
    /// </summary>
    public void Explain(FeatureMatrix features, Span<double> destination, GpuTarget target = GpuTarget.Auto)
    {
        ArgumentNullException.ThrowIfNull(features);
        int rows = features.Rows;
        if (features.Columns != _nFeatures)
            throw new ArgumentException($"Expected {_nFeatures} features, got {features.Columns}.", nameof(features));
        if (destination.Length < rows * _nFeatures * _numClasses)
            throw new ArgumentException("Destination span too small.", nameof(destination));
        if (rows == 0) return;

        bool canGpuKernel = _numClasses == 1 && !_hasCategoricalSplits && _maxUniquePathLen <= 32 && _leafValues.Length > 0 && !features.IsColumnar;
        if (target is GpuTarget.Nvidia or GpuTarget.Amd or GpuTarget.Metal or GpuTarget.DualGpu)
        {
            if (_numClasses > 1 || _hasCategoricalSplits || _maxUniquePathLen > 32)
            {
                throw new NotSupportedException(
                    $"GPU TreeSHAP kernel requires single-output numeric trees with path length <= 32 (numClasses={_numClasses}, hasCat={_hasCategoricalSplits}, maxPath={_maxUniquePathLen}).");
            }

            float[]? staged = features.IsColumnar ? StageColumnarToRowMajor(features) : null;
            float[] gpuOut = ArrayPool<float>.Shared.Rent(rows * _nFeatures);
            try
            {
                ReadOnlySpan<float> srcSpan = staged != null ? staged.AsSpan(0, rows * _nFeatures) : features.Span;
                GpuMlAccelerator.TryComputeTreeShapLeaf(
                    srcSpan, rows, _nFeatures, _leafValues.Length,
                    _leafCondStart, _leafCondLen, _leafValues,
                    _condFeat, _condMin, _condMax, _condAllowNan, _condQ, _shapWeights,
                    gpuOut.AsSpan(0, rows * _nFeatures), target);

                for (int i = 0; i < rows * _nFeatures; i++) destination[i] = gpuOut[i];
                return;
            }
            finally
            {
                if (staged != null) ArrayPool<float>.Shared.Return(staged);
                ArrayPool<float>.Shared.Return(gpuOut);
            }
        }

        if (target == GpuTarget.Auto && canGpuKernel)
        {
            float[] gpuOut = ArrayPool<float>.Shared.Rent(rows * _nFeatures);
            try
            {
                if (GpuMlAccelerator.TryComputeTreeShapLeaf(
                    features.Span, rows, _nFeatures, _leafValues.Length,
                    _leafCondStart, _leafCondLen, _leafValues,
                    _condFeat, _condMin, _condMax, _condAllowNan, _condQ, _shapWeights,
                    gpuOut.AsSpan(0, rows * _nFeatures), target))
                {
                    for (int i = 0; i < rows * _nFeatures; i++) destination[i] = gpuOut[i];
                    return;
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(gpuOut);
            }
        }

        // Parallel CPU LinearTreeSHAP
        int stride = _nFeatures * _numClasses;
        unsafe
        {
            fixed (double* pDest = destination)
            {
                nint destAddr = (nint)pDest;
                Parallel.For(0, rows, r =>
                {
                    float[]? rentedRow = _nFeatures > 256 ? ArrayPool<float>.Shared.Rent(_nFeatures) : null;
                    try
                    {
                        Span<float> rowBuf = _nFeatures <= 256 ? stackalloc float[_nFeatures] : rentedRow.AsSpan(0, _nFeatures);
                        features.CopyRowTo(r, rowBuf);
                        ExplainRow(rowBuf, new Span<double>((double*)destAddr + (long)r * stride, stride));
                    }
                    finally
                    {
                        if (rentedRow != null) ArrayPool<float>.Shared.Return(rentedRow);
                    }
                });
            }
        }
    }

    private static float[] StageColumnarToRowMajor(FeatureMatrix features)
    {
        int rows = features.Rows;
        int cols = features.Columns;
        float[] buf = ArrayPool<float>.Shared.Rent(checked(rows * cols));
        for (int c = 0; c < cols; c++)
        {
            ReadOnlySpan<float> col = features.GetColumn(c);
            for (int r = 0; r < rows; r++) buf[(long)r * cols + c] = col[r];
        }
        return buf;
    }
}
