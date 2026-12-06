using System;
using System.Buffers;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using Glacier.ML.Core;

namespace Glacier.ML.Trees;

/// <summary>
/// Shallow regularized histogram Newton Gradient Boosted Decision Tree binary classifier
/// supporting per-sample initial log-odds offsets (<c>initScores</c>), L1/L2 leaf regularization,
/// row/feature subsampling, quantile binning, and validation early stopping.
/// </summary>
public sealed class FastGradientBoostedClassifier
{
    private readonly int _nEstimators;
    private readonly int _maxDepth;
    private readonly int _numLeaves;
    private readonly double _learningRate;
    private readonly double _regLambda;
    private readonly double _regAlpha;
    private readonly int _minChildSamples;
    private readonly double _subsample;
    private readonly double _colsampleByTree;
    private readonly int _maxBins;
    private readonly int _earlyStoppingRounds;
    private readonly int _seed;

    private readonly List<DecisionTreeNode[]> _trees = new();
    private double[] _featureImportances = Array.Empty<double>();
    private int _featureCount;
    private int _bestIteration;
    private double _initialScore;

    public IReadOnlyList<DecisionTreeNode[]> Trees => _trees;
    public double[] FeatureImportances => _featureImportances;
    public double LearningRate => _learningRate;
    public int MaxDepth => _maxDepth;
    public int NumLeaves => _numLeaves;
    public int FeatureCount => _featureCount;
    public int BestIteration => _bestIteration;
    public double InitialScore => _initialScore;

    public FastGradientBoostedClassifier(
        int nEstimators = 40,
        int maxDepth = 3,
        int numLeaves = 7,
        double learningRate = 0.05,
        double regLambda = 10.0,
        double regAlpha = 1.0,
        int minChildSamples = 20,
        double subsample = 0.85,
        double colsampleByTree = 0.85,
        int maxBins = 64,
        int earlyStoppingRounds = 10,
        int seed = 42)
    {
        if (nEstimators <= 0) throw new ArgumentOutOfRangeException(nameof(nEstimators));
        if (maxDepth <= 0) throw new ArgumentOutOfRangeException(nameof(maxDepth));
        if (numLeaves < 2) throw new ArgumentOutOfRangeException(nameof(numLeaves));
        if (learningRate <= 0.0 || !double.IsFinite(learningRate)) throw new ArgumentOutOfRangeException(nameof(learningRate));
        if (regLambda < 0.0 || !double.IsFinite(regLambda)) throw new ArgumentOutOfRangeException(nameof(regLambda));
        if (regAlpha < 0.0 || !double.IsFinite(regAlpha)) throw new ArgumentOutOfRangeException(nameof(regAlpha));
        if (minChildSamples < 1) throw new ArgumentOutOfRangeException(nameof(minChildSamples));
        if (subsample <= 0.0 || subsample > 1.0) throw new ArgumentOutOfRangeException(nameof(subsample));
        if (colsampleByTree <= 0.0 || colsampleByTree > 1.0) throw new ArgumentOutOfRangeException(nameof(colsampleByTree));
        if (maxBins < 4 || maxBins > 255) throw new ArgumentOutOfRangeException(nameof(maxBins), "MaxBins must be in [4, 255].");

        _nEstimators = nEstimators;
        _maxDepth = maxDepth;
        _numLeaves = numLeaves;
        _learningRate = learningRate;
        _regLambda = regLambda;
        _regAlpha = regAlpha;
        _minChildSamples = minChildSamples;
        _subsample = subsample;
        _colsampleByTree = colsampleByTree;
        _maxBins = maxBins;
        _earlyStoppingRounds = earlyStoppingRounds;
        _seed = seed;
    }

    public void Fit(
        FeatureMatrix features,
        ReadOnlySpan<float> targets,
        ReadOnlySpan<float> initScores = default,
        ReadOnlySpan<int> trainIndices = default,
        ReadOnlySpan<int> valIndices = default)
    {
        ArgumentNullException.ThrowIfNull(features);
        int totalRows = features.Rows;
        int nFeat = features.Columns;
        if (totalRows <= 0 || nFeat <= 0)
            throw new ArgumentException("FeatureMatrix must be non-empty.");
        if (targets.Length < totalRows)
            throw new ArgumentException("Targets length must cover FeatureMatrix rows.", nameof(targets));
        if (!initScores.IsEmpty && initScores.Length < totalRows)
            throw new ArgumentException("InitScores length must cover FeatureMatrix rows.", nameof(initScores));

        int nTrain = trainIndices.IsEmpty ? totalRows : trainIndices.Length;
        if (nTrain <= 0)
            throw new ArgumentException("Training sample set must be non-empty.", nameof(trainIndices));

        _trees.Clear();
        _featureCount = nFeat;
        _featureImportances = new double[nFeat];
        _bestIteration = 0;
        _initialScore = 0.0;

        int[] trRows = new int[nTrain];
        for (int i = 0; i < nTrain; i++)
        {
            int r = trainIndices.IsEmpty ? i : trainIndices[i];
            if ((uint)r >= (uint)totalRows)
                throw new ArgumentOutOfRangeException(nameof(trainIndices));
            trRows[i] = r;
        }

        double[] yTr = new double[nTrain];
        double[] fTr = new double[nTrain];
        int trPos = 0;
        for (int i = 0; i < nTrain; i++)
        {
            int r = trRows[i];
            double y = targets[r] > 0.5f ? 1.0 : 0.0;
            if (y > 0.5) trPos++;
            yTr[i] = y;
            fTr[i] = initScores.IsEmpty ? 0.0 : initScores[r];
        }

        if (trPos == 0 || trPos == nTrain)
        {
            return;
        }

        int nVal = valIndices.IsEmpty ? 0 : valIndices.Length;
        int[] vaRows = nVal > 0 ? valIndices.ToArray() : Array.Empty<int>();
        double[] yVa = nVal > 0 ? new double[nVal] : Array.Empty<double>();
        double[] fVa = nVal > 0 ? new double[nVal] : Array.Empty<double>();
        int vaPos = 0;
        for (int i = 0; i < nVal; i++)
        {
            int r = vaRows[i];
            if ((uint)r >= (uint)totalRows)
                throw new ArgumentOutOfRangeException(nameof(valIndices));
            double y = targets[r] > 0.5f ? 1.0 : 0.0;
            if (y > 0.5) vaPos++;
            yVa[i] = y;
            fVa[i] = initScores.IsEmpty ? 0.0 : initScores[r];
        }
        bool hasVal = nVal >= 4 && vaPos > 0 && vaPos < nVal;

        // Quantile bin training (and validation) columns once so all boosting rounds run in O(nTrain)
        BuildQuantileBins(features, trRows, vaRows, out float[][] binThresholds, out byte[][] trBins, out byte[][] vaBins);

        double[] grad = new double[nTrain];
        double[] hess = new double[nTrain];
        int[] sampleOrder = new int[nTrain];
        for (int i = 0; i < nTrain; i++) sampleOrder[i] = i;

        int subCount = Math.Max(1, (int)Math.Round(nTrain * _subsample));
        int featSubCount = Math.Max(1, (int)Math.Round(nFeat * _colsampleByTree));
        int[] featurePerm = new int[nFeat];
        for (int c = 0; c < nFeat; c++) featurePerm[c] = c;
        int[] candFeatures = new int[featSubCount];

        var rng = new Random(_seed);
        double bestValLoss = hasVal ? ComputeLogLoss(fVa, yVa) : double.PositiveInfinity;
        int noImproveRounds = 0;

        for (int iter = 0; iter < _nEstimators; iter++)
        {
            // Gradients and Hessians on all training samples
            for (int i = 0; i < nTrain; i++)
            {
                double p = Sigmoid(fTr[i]);
                grad[i] = p - yTr[i];
                hess[i] = Math.Max(p * (1.0 - p), 1e-6);
            }

            // Row subsampling (Fisher-Yates prefix)
            int activeCount = nTrain;
            if (subCount < nTrain)
            {
                for (int i = 0; i < subCount; i++)
                {
                    int j = i + rng.Next(nTrain - i);
                    (sampleOrder[i], sampleOrder[j]) = (sampleOrder[j], sampleOrder[i]);
                }
                activeCount = subCount;
            }

            // Feature subsampling
            if (featSubCount < nFeat)
            {
                for (int i = 0; i < featSubCount; i++)
                {
                    int j = i + rng.Next(nFeat - i);
                    (featurePerm[i], featurePerm[j]) = (featurePerm[j], featurePerm[i]);
                    candFeatures[i] = featurePerm[i];
                }
            }
            else
            {
                Array.Copy(featurePerm, candFeatures, nFeat);
            }

            DecisionTreeNode[] tree = BuildSingleTree(
                trBins,
                binThresholds,
                grad,
                hess,
                sampleOrder,
                activeCount,
                candFeatures);

            _trees.Add(tree);

            // Update train margins across ALL training rows
            ApplyTreeMargins(tree, trBins, binThresholds, fTr, nTrain);

            if (hasVal)
            {
                ApplyTreeMargins(tree, vaBins, binThresholds, fVa, nVal);
                double valLoss = ComputeLogLoss(fVa, yVa);
                if (valLoss < bestValLoss - 1e-5)
                {
                    bestValLoss = valLoss;
                    _bestIteration = _trees.Count;
                    noImproveRounds = 0;
                }
                else
                {
                    noImproveRounds++;
                    if (_earlyStoppingRounds > 0 && noImproveRounds >= _earlyStoppingRounds)
                    {
                        break;
                    }
                }
            }
            else
            {
                _bestIteration = _trees.Count;
            }
        }

        if (hasVal && _bestIteration > 0 && _bestIteration < _trees.Count)
        {
            _trees.RemoveRange(_bestIteration, _trees.Count - _bestIteration);
        }
    }

    public void PredictRawMargins(FeatureMatrix features, Span<double> destination)
    {
        ArgumentNullException.ThrowIfNull(features);
        int rows = features.Rows;
        if (features.Columns != _featureCount)
            throw new ArgumentException($"Feature count mismatch: expected {_featureCount}, got {features.Columns}.", nameof(features));
        if (destination.Length < rows)
            throw new ArgumentException("Destination span is shorter than FeatureMatrix rows.", nameof(destination));

        int nTrees = _trees.Count;
        if (features.IsColumnar)
        {
            float[][] cols = new float[_featureCount][];
            for (int c = 0; c < _featureCount; c++)
            {
                cols[c] = features.GetColumn(c).ToArray();
            }

            for (int r = 0; r < rows; r++)
            {
                double sum = _initialScore;
                for (int t = 0; t < nTrees; t++)
                {
                    sum += EvaluateTreeColumnar(_trees[t], cols, r);
                }
                destination[r] = sum;
            }
        }
        else if (!features.IsNative)
        {
            ReadOnlySpan<float> src = features.Span;
            int nFeat = _featureCount;
            for (int r = 0; r < rows; r++)
            {
                ReadOnlySpan<float> rowSpan = src.Slice(r * nFeat, nFeat);
                double sum = _initialScore;
                for (int t = 0; t < nTrees; t++)
                {
                    sum += EvaluateTreeRow(_trees[t], rowSpan);
                }
                destination[r] = sum;
            }
        }
        else
        {
            float[] rowBuf = new float[_featureCount];
            for (int r = 0; r < rows; r++)
            {
                features.CopyRowTo(r, rowBuf);
                double sum = _initialScore;
                for (int t = 0; t < nTrees; t++)
                {
                    sum += EvaluateTreeRow(_trees[t], rowBuf);
                }
                destination[r] = sum;
            }
        }
    }

    public void PredictProbabilities(FeatureMatrix features, ReadOnlySpan<float> initScores, Span<double> destination)
    {
        PredictRawMargins(features, destination);
        int rows = features.Rows;
        if (!initScores.IsEmpty && initScores.Length < rows)
            throw new ArgumentException("InitScores length is shorter than FeatureMatrix rows.", nameof(initScores));

        for (int r = 0; r < rows; r++)
        {
            double baseL = initScores.IsEmpty ? 0.0 : initScores[r];
            destination[r] = Sigmoid(baseL + destination[r]);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public double PredictRawMargin(ReadOnlySpan<double> rawFeatures)
    {
        if (rawFeatures.Length != _featureCount)
            throw new ArgumentException($"Expected {_featureCount} features, got {rawFeatures.Length}.", nameof(rawFeatures));

        double sum = _initialScore;
        for (int t = 0; t < _trees.Count; t++)
        {
            DecisionTreeNode[] nodes = _trees[t];
            int idx = 0;
            while (true)
            {
                ref readonly DecisionTreeNode node = ref nodes[idx];
                if (node.IsLeaf)
                {
                    sum += node.LeafValue;
                    break;
                }
                idx = rawFeatures[node.FeatureIndex] <= node.Threshold ? node.LeftChild : node.RightChild;
            }
        }
        return sum;
    }

    private sealed class LeafBuildNode
    {
        public int TreeNodeIndex;
        public int Offset;
        public int Count;
        public int Depth;
        public double SumG;
        public double SumH;
        public int BestFeature = -1;
        public int BestSplitBin = -1;
        public double BestGain;
        public double LeftG;
        public double LeftH;
    }

    private DecisionTreeNode[] BuildSingleTree(
        byte[][] trBins,
        float[][] binThresholds,
        double[] grad,
        double[] hess,
        int[] sampleOrder,
        int activeCount,
        int[] candFeatures)
    {
        var nodes = new List<DecisionTreeNode>(_numLeaves * 2);
        var activeLeaves = new List<LeafBuildNode>(_numLeaves);

        double rootG = 0.0;
        double rootH = 0.0;
        for (int i = 0; i < activeCount; i++)
        {
            int r = sampleOrder[i];
            rootG += grad[r];
            rootH += hess[r];
        }

        double rootWeight = ComputeLeafWeight(rootG, rootH);
        nodes.Add(DecisionTreeNode.CreateLeaf((float)(_learningRate * rootWeight)));

        var root = new LeafBuildNode
        {
            TreeNodeIndex = 0,
            Offset = 0,
            Count = activeCount,
            Depth = 0,
            SumG = rootG,
            SumH = rootH
        };
        EvaluateBestSplit(root, trBins, binThresholds, grad, hess, sampleOrder, candFeatures);
        if (root.BestFeature >= 0)
        {
            activeLeaves.Add(root);
        }

        int leafCount = 1;
        while (leafCount < _numLeaves && activeLeaves.Count > 0)
        {
            // Pop highest-gain leaf
            int bestLeafPos = 0;
            double bestGain = activeLeaves[0].BestGain;
            for (int i = 1; i < activeLeaves.Count; i++)
            {
                if (activeLeaves[i].BestGain > bestGain)
                {
                    bestGain = activeLeaves[i].BestGain;
                    bestLeafPos = i;
                }
            }

            if (bestGain <= 1e-6)
            {
                break;
            }

            LeafBuildNode parent = activeLeaves[bestLeafPos];
            activeLeaves.RemoveAt(bestLeafPos);

            int feat = parent.BestFeature;
            int splitBin = parent.BestSplitBin;
            byte[] colBins = trBins[feat];

            // Partition sampleOrder[Offset .. Offset + Count) in-place by colBins[r] <= splitBin
            int left = parent.Offset;
            int right = parent.Offset + parent.Count - 1;
            while (left <= right)
            {
                if (colBins[sampleOrder[left]] <= splitBin)
                {
                    left++;
                }
                else
                {
                    (sampleOrder[left], sampleOrder[right]) = (sampleOrder[right], sampleOrder[left]);
                    right--;
                }
            }

            int leftCount = left - parent.Offset;
            int rightCount = parent.Count - leftCount;
            if (leftCount < _minChildSamples || rightCount < _minChildSamples)
            {
                continue;
            }

            _featureImportances[feat] += parent.BestGain;

            double rightG = parent.SumG - parent.LeftG;
            double rightH = parent.SumH - parent.LeftH;

            int leftIdx = nodes.Count;
            nodes.Add(DecisionTreeNode.CreateLeaf((float)(_learningRate * ComputeLeafWeight(parent.LeftG, parent.LeftH))));
            int rightIdx = nodes.Count;
            nodes.Add(DecisionTreeNode.CreateLeaf((float)(_learningRate * ComputeLeafWeight(rightG, rightH))));

            float threshold = binThresholds[feat][splitBin];
            nodes[parent.TreeNodeIndex] = DecisionTreeNode.CreateBranch(feat, threshold, leftIdx, rightIdx);
            leafCount++;

            if (parent.Depth + 1 < _maxDepth && leafCount < _numLeaves)
            {
                var leftLeaf = new LeafBuildNode
                {
                    TreeNodeIndex = leftIdx,
                    Offset = parent.Offset,
                    Count = leftCount,
                    Depth = parent.Depth + 1,
                    SumG = parent.LeftG,
                    SumH = parent.LeftH
                };
                EvaluateBestSplit(leftLeaf, trBins, binThresholds, grad, hess, sampleOrder, candFeatures);
                if (leftLeaf.BestFeature >= 0) activeLeaves.Add(leftLeaf);

                var rightLeaf = new LeafBuildNode
                {
                    TreeNodeIndex = rightIdx,
                    Offset = left,
                    Count = rightCount,
                    Depth = parent.Depth + 1,
                    SumG = rightG,
                    SumH = rightH
                };
                EvaluateBestSplit(rightLeaf, trBins, binThresholds, grad, hess, sampleOrder, candFeatures);
                if (rightLeaf.BestFeature >= 0) activeLeaves.Add(rightLeaf);
            }
        }

        return nodes.ToArray();
    }

    private void EvaluateBestSplit(
        LeafBuildNode node,
        byte[][] trBins,
        float[][] binThresholds,
        double[] grad,
        double[] hess,
        int[] sampleOrder,
        int[] candFeatures)
    {
        if (node.Depth >= _maxDepth || node.Count < _minChildSamples * 2)
        {
            return;
        }

        double parentScore = ComputeLeafScore(node.SumG, node.SumH);
        int candCount = candFeatures.Length;

        if (node.Count >= 4096 && candCount > 1)
        {
            int[] bestBins = new int[candCount];
            double[] bestGains = new double[candCount];
            double[] bestLeftGs = new double[candCount];
            double[] bestLeftHs = new double[candCount];

            Parallel.For(0, candCount, fi =>
            {
                int feat = candFeatures[fi];
                FindFeatureBestBinSplit(
                    trBins[feat],
                    binThresholds[feat].Length,
                    grad,
                    hess,
                    sampleOrder,
                    node.Offset,
                    node.Count,
                    node.SumG,
                    node.SumH,
                    parentScore,
                    out bestBins[fi],
                    out bestGains[fi],
                    out bestLeftGs[fi],
                    out bestLeftHs[fi]);
            });

            for (int fi = 0; fi < candCount; fi++)
            {
                if (bestBins[fi] >= 0 && bestGains[fi] > node.BestGain)
                {
                    node.BestGain = bestGains[fi];
                    node.BestFeature = candFeatures[fi];
                    node.BestSplitBin = bestBins[fi];
                    node.LeftG = bestLeftGs[fi];
                    node.LeftH = bestLeftHs[fi];
                }
            }
        }
        else
        {
            for (int fi = 0; fi < candCount; fi++)
            {
                int feat = candFeatures[fi];
                FindFeatureBestBinSplit(
                    trBins[feat],
                    binThresholds[feat].Length,
                    grad,
                    hess,
                    sampleOrder,
                    node.Offset,
                    node.Count,
                    node.SumG,
                    node.SumH,
                    parentScore,
                    out int splitBin,
                    out double gain,
                    out double lg,
                    out double lh);

                if (splitBin >= 0 && gain > node.BestGain)
                {
                    node.BestGain = gain;
                    node.BestFeature = feat;
                    node.BestSplitBin = splitBin;
                    node.LeftG = lg;
                    node.LeftH = lh;
                }
            }
        }
    }

    private void FindFeatureBestBinSplit(
        byte[] colBins,
        int thresholdCount,
        double[] grad,
        double[] hess,
        int[] sampleOrder,
        int offset,
        int count,
        double sumG,
        double sumH,
        double parentScore,
        out int bestBin,
        out double bestGain,
        out double bestLeftG,
        out double bestLeftH)
    {
        bestBin = -1;
        bestGain = 0.0;
        bestLeftG = 0.0;
        bestLeftH = 0.0;

        if (thresholdCount == 0)
        {
            return;
        }

        int numBins = thresholdCount + 1;
        Span<double> binG = stackalloc double[numBins];
        Span<double> binH = stackalloc double[numBins];
        Span<int> binC = stackalloc int[numBins];

        int end = offset + count;
        for (int i = offset; i < end; i++)
        {
            int r = sampleOrder[i];
            int b = colBins[r];
            binG[b] += grad[r];
            binH[b] += hess[r];
            binC[b]++;
        }

        double leftG = 0.0;
        double leftH = 0.0;
        int leftC = 0;

        for (int b = 0; b < thresholdCount; b++)
        {
            leftG += binG[b];
            leftH += binH[b];
            leftC += binC[b];

            int rightC = count - leftC;
            if (leftC < _minChildSamples) continue;
            if (rightC < _minChildSamples) break;

            double rightG = sumG - leftG;
            double rightH = sumH - leftH;
            double gain = 0.5 * (ComputeLeafScore(leftG, leftH) + ComputeLeafScore(rightG, rightH) - parentScore);
            if (gain > bestGain)
            {
                bestGain = gain;
                bestBin = b;
                bestLeftG = leftG;
                bestLeftH = leftH;
            }
        }
    }

    private void BuildQuantileBins(
        FeatureMatrix features,
        int[] trRows,
        int[] vaRows,
        out float[][] binThresholds,
        out byte[][] trBins,
        out byte[][] vaBins)
    {
        int nFeat = _featureCount;
        int nTr = trRows.Length;
        int nVa = vaRows.Length;

        binThresholds = new float[nFeat][];
        trBins = new byte[nFeat][];
        vaBins = new byte[nFeat][];

        float[]? rowMajorSnapshot = (!features.IsColumnar && !features.IsNative) ? features.Span.ToArray() : null;
        float[][]? colsSnapshot = features.IsColumnar ? new float[nFeat][] : null;
        if (colsSnapshot != null)
        {
            for (int c = 0; c < nFeat; c++) colsSnapshot[c] = features.GetColumn(c).ToArray();
        }
        else if (features.IsNative)
        {
            colsSnapshot = new float[nFeat][];
            for (int c = 0; c < nFeat; c++)
            {
                colsSnapshot[c] = new float[features.Rows];
                features.CopyColumn(c, colsSnapshot[c]);
            }
        }

        int totalRows = features.Rows;
        float[][] thresholdsLocal = binThresholds;
        byte[][] trBinsLocal = trBins;
        byte[][] vaBinsLocal = vaBins;

        Parallel.For(0, nFeat, col =>
        {
            float[] colVals = new float[nTr];
            if (colsSnapshot != null)
            {
                float[] srcCol = colsSnapshot[col];
                for (int i = 0; i < nTr; i++) colVals[i] = srcCol[trRows[i]];
            }
            else
            {
                float[] src = rowMajorSnapshot!;
                for (int i = 0; i < nTr; i++) colVals[i] = src[trRows[i] * nFeat + col];
            }

            // Sample up to 65,536 rows cleanly for fast exact-quantile threshold discovery
            float[] sampleVals;
            if (nTr <= 65536)
            {
                sampleVals = (float[])colVals.Clone();
            }
            else
            {
                int m = 65536;
                sampleVals = new float[m];
                double stride = (double)nTr / m;
                for (int i = 0; i < m; i++)
                {
                    sampleVals[i] = colVals[(int)(i * stride)];
                }
            }

            Array.Sort(sampleVals);
            var threshList = new List<float>(_maxBins);
            float prevT = float.NaN;
            for (int b = 1; b < _maxBins; b++)
            {
                int pos = (int)(((long)b * sampleVals.Length) / _maxBins);
                if (pos >= sampleVals.Length) pos = sampleVals.Length - 1;
                float t = sampleVals[pos];
                if (!float.IsFinite(t)) continue;
                if (threshList.Count == 0 || t > prevT + 1e-12f)
                {
                    threshList.Add(t);
                    prevT = t;
                }
            }

            float[] tArr = threshList.ToArray();
            thresholdsLocal[col] = tArr;

            byte[] tb = new byte[nTr];
            for (int i = 0; i < nTr; i++)
            {
                tb[i] = FindBin(tArr, colVals[i]);
            }
            trBinsLocal[col] = tb;

            if (nVa > 0)
            {
                byte[] vb = new byte[nVa];
                if (colsSnapshot != null)
                {
                    float[] srcCol = colsSnapshot[col];
                    for (int i = 0; i < nVa; i++) vb[i] = FindBin(tArr, srcCol[vaRows[i]]);
                }
                else
                {
                    float[] src = rowMajorSnapshot!;
                    for (int i = 0; i < nVa; i++) vb[i] = FindBin(tArr, src[vaRows[i] * nFeat + col]);
                }
                vaBinsLocal[col] = vb;
            }
            else
            {
                vaBinsLocal[col] = Array.Empty<byte>();
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static byte FindBin(float[] thresholds, float value)
    {
        int len = thresholds.Length;
        if (len == 0) return 0;

        int lo = 0;
        int hi = len;
        while (lo < hi)
        {
            int mid = (lo + hi) >> 1;
            if (value <= thresholds[mid])
            {
                hi = mid;
            }
            else
            {
                lo = mid + 1;
            }
        }
        return (byte)lo;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private double ComputeLeafWeight(double sumG, double sumH)
    {
        double softG = SoftThreshold(sumG, _regAlpha);
        return softG == 0.0 ? 0.0 : -softG / (sumH + _regLambda);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private double ComputeLeafScore(double sumG, double sumH)
    {
        double softG = SoftThreshold(sumG, _regAlpha);
        return softG == 0.0 ? 0.0 : (softG * softG) / (sumH + _regLambda);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double SoftThreshold(double g, double alpha)
    {
        if (g > alpha) return g - alpha;
        if (g < -alpha) return g + alpha;
        return 0.0;
    }

    private static void ApplyTreeMargins(
        DecisionTreeNode[] tree,
        byte[][] bins,
        float[][] thresholds,
        double[] margins,
        int rowCount)
    {
        // Note: threshold comparison matches binThresholds[feat][b] <= node.Threshold cleanly
        for (int r = 0; r < rowCount; r++)
        {
            int idx = 0;
            while (true)
            {
                ref readonly DecisionTreeNode node = ref tree[idx];
                if (node.IsLeaf)
                {
                    margins[r] += node.LeafValue;
                    break;
                }
                int feat = node.FeatureIndex;
                int b = bins[feat][r];
                float[] featThresh = thresholds[feat];
                bool goLeft = b < featThresh.Length && featThresh[b] <= node.Threshold;
                idx = goLeft ? node.LeftChild : node.RightChild;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double EvaluateTreeRow(DecisionTreeNode[] nodes, ReadOnlySpan<float> row)
    {
        int idx = 0;
        while (true)
        {
            ref readonly DecisionTreeNode node = ref nodes[idx];
            if (node.IsLeaf)
            {
                return node.LeafValue;
            }
            idx = row[node.FeatureIndex] <= node.Threshold ? node.LeftChild : node.RightChild;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double EvaluateTreeColumnar(DecisionTreeNode[] nodes, float[][] cols, int row)
    {
        int idx = 0;
        while (true)
        {
            ref readonly DecisionTreeNode node = ref nodes[idx];
            if (node.IsLeaf)
            {
                return node.LeafValue;
            }
            idx = cols[node.FeatureIndex][row] <= node.Threshold ? node.LeftChild : node.RightChild;
        }
    }

    private static double ComputeLogLoss(double[] logits, double[] targets)
    {
        double sum = 0.0;
        for (int i = 0; i < logits.Length; i++)
        {
            double z = logits[i];
            sum += Math.Max(z, 0.0) - z * targets[i] + Math.Log(1.0 + Math.Exp(-Math.Abs(z)));
        }
        return sum / logits.Length;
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
}
