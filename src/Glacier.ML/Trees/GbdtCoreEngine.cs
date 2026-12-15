using System;
using System.Buffers;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using Glacier.ML.Compute;
using Glacier.ML.Core;

namespace Glacier.ML.Trees;

internal sealed class GbdtCoreEngine
{
    public readonly GbdtObjective Objective;
    public readonly TreeGrowthMode GrowthMode;
    public readonly int NEstimators;
    public readonly int MaxDepth;
    public readonly int NumLeaves;
    public readonly double LearningRate;
    public readonly double RegLambda;
    public readonly double RegAlpha;
    public readonly int MinChildSamples;
    public readonly double Subsample;
    public readonly double ColsampleByTree;
    public readonly int MaxBins;
    public readonly int EarlyStoppingRounds;
    public readonly int Seed;
    public readonly bool EnableGoss;
    public readonly double GossTopRate;
    public readonly double GossOtherRate;
    public readonly bool EnableEfb;
    public readonly double HuberDelta;
    public readonly double QuantileAlpha;
    public readonly int MinDataPerGroup;
    public readonly GpuTarget Target;

    private readonly List<BoostedTreeNode[]> _boostedTrees = new();
    private readonly List<DecisionTreeNode[]> _compatTrees = new();
    private readonly List<uint> _categoricalMasks = new();
    private double[] _featureImportances = Array.Empty<double>();
    private int _featureCount;
    private int _numClasses = 1;
    private int _bestIteration;
    private double _initialScore;
    private double[] _initialClassScores = Array.Empty<double>();

    public IReadOnlyList<BoostedTreeNode[]> BoostedTrees => _boostedTrees;
    public IReadOnlyList<DecisionTreeNode[]> CompatTrees => _compatTrees;
    public IReadOnlyList<uint> CategoricalMasks => _categoricalMasks;
    public double[] FeatureImportances => _featureImportances;
    public int FeatureCount => _featureCount;
    public int NumClasses => _numClasses;
    public int BestIteration => _bestIteration;
    public double InitialScore => _initialScore;
    public double[] InitialClassScores => _initialClassScores;

    public GbdtCoreEngine(
        GbdtObjective objective,
        TreeGrowthMode growthMode,
        int nEstimators,
        int maxDepth,
        int numLeaves,
        double learningRate,
        double regLambda,
        double regAlpha,
        int minChildSamples,
        double subsample,
        double colsampleByTree,
        int maxBins,
        int earlyStoppingRounds,
        int seed,
        bool enableGoss,
        double gossTopRate,
        double gossOtherRate,
        bool enableEfb,
        double huberDelta,
        double quantileAlpha,
        int minDataPerGroup,
        GpuTarget target)
    {
        Objective = objective;
        GrowthMode = growthMode;
        NEstimators = nEstimators;
        MaxDepth = maxDepth;
        NumLeaves = numLeaves;
        LearningRate = learningRate;
        RegLambda = regLambda;
        RegAlpha = regAlpha;
        MinChildSamples = minChildSamples;
        Subsample = subsample;
        ColsampleByTree = colsampleByTree;
        MaxBins = maxBins;
        EarlyStoppingRounds = earlyStoppingRounds;
        Seed = seed;
        EnableGoss = enableGoss;
        GossTopRate = gossTopRate;
        GossOtherRate = gossOtherRate;
        EnableEfb = enableEfb;
        HuberDelta = huberDelta;
        QuantileAlpha = quantileAlpha;
        MinDataPerGroup = Math.Max(1, minDataPerGroup);
        Target = target;
    }

    public void Fit(
        FeatureMatrix features,
        ReadOnlySpan<float> targets,
        ReadOnlySpan<float> initScores,
        ReadOnlySpan<int> trainIndices,
        ReadOnlySpan<int> valIndices,
        ReadOnlySpan<int> categoricalFeatures,
        int numClasses)
    {
        ArgumentNullException.ThrowIfNull(features);
        int totalRows = features.Rows;
        int nFeat = features.Columns;
        if (totalRows <= 0 || nFeat <= 0)
            throw new ArgumentException("FeatureMatrix must be non-empty.");
        if (targets.Length < totalRows)
            throw new ArgumentException("Targets length must cover FeatureMatrix rows.", nameof(targets));
        if (!initScores.IsEmpty && initScores.Length < totalRows * (Objective == GbdtObjective.MultiClassSoftmax ? numClasses : 1))
            throw new ArgumentException("InitScores length is smaller than required.", nameof(initScores));

        int nTrain = trainIndices.IsEmpty ? totalRows : trainIndices.Length;
        if (nTrain <= 0)
            throw new ArgumentException("Training sample set must be non-empty.", nameof(trainIndices));

        _boostedTrees.Clear();
        _compatTrees.Clear();
        _categoricalMasks.Clear();
        _featureCount = nFeat;
        _featureImportances = new double[nFeat];
        _bestIteration = 0;
        _initialScore = 0.0;
        _numClasses = Objective == GbdtObjective.MultiClassSoftmax ? Math.Max(2, numClasses) : 1;
        _initialClassScores = new double[_numClasses];

        int[] trRows = new int[nTrain];
        for (int i = 0; i < nTrain; i++)
        {
            int r = trainIndices.IsEmpty ? i : trainIndices[i];
            if ((uint)r >= (uint)totalRows)
                throw new ArgumentOutOfRangeException(nameof(trainIndices));
            trRows[i] = r;
        }

        double[] yTr = new double[nTrain];
        for (int i = 0; i < nTrain; i++)
        {
            double raw = targets[trRows[i]];
            yTr[i] = Objective == GbdtObjective.BinaryLogLoss ? (raw > 0.5 ? 1.0 : 0.0) : raw;
        }

        if (Objective == GbdtObjective.BinaryLogLoss)
        {
            int pos = 0;
            for (int i = 0; i < nTrain; i++) if (yTr[i] > 0.5) pos++;
            if (pos == 0 || pos == nTrain) return;
        }

        // Compute base prediction for regression objectives when initScores is empty
        if (initScores.IsEmpty && Objective is GbdtObjective.SquaredError or GbdtObjective.Huber or GbdtObjective.QuantilePinball)
        {
            if (Objective == GbdtObjective.QuantilePinball)
            {
                double[] tmp = (double[])yTr.Clone();
                Array.Sort(tmp);
                int qIdx = Math.Clamp((int)Math.Floor(QuantileAlpha * (nTrain - 1)), 0, nTrain - 1);
                _initialScore = tmp[qIdx];
            }
            else
            {
                double sum = 0.0;
                for (int i = 0; i < nTrain; i++) sum += yTr[i];
                _initialScore = sum / nTrain;
            }
            _initialClassScores[0] = _initialScore;
        }

        int nVal = valIndices.IsEmpty ? 0 : valIndices.Length;
        int[] vaRows = nVal > 0 ? valIndices.ToArray() : Array.Empty<int>();
        double[] yVa = nVal > 0 ? new double[nVal] : Array.Empty<double>();
        for (int i = 0; i < nVal; i++)
        {
            int r = vaRows[i];
            if ((uint)r >= (uint)totalRows)
                throw new ArgumentOutOfRangeException(nameof(valIndices));
            double raw = targets[r];
            yVa[i] = Objective == GbdtObjective.BinaryLogLoss ? (raw > 0.5 ? 1.0 : 0.0) : raw;
        }

        bool hasVal = nVal >= 4;
        if (hasVal && Objective == GbdtObjective.BinaryLogLoss)
        {
            int vaPos = 0;
            for (int i = 0; i < nVal; i++) if (yVa[i] > 0.5) vaPos++;
            hasVal = vaPos > 0 && vaPos < nVal;
        }

        double[] fTr = new double[nTrain * _numClasses];
        double[] fVa = new double[nVal * _numClasses];
        if (!initScores.IsEmpty)
        {
            for (int i = 0; i < nTrain; i++)
            {
                int r = trRows[i];
                for (int c = 0; c < _numClasses; c++) fTr[i * _numClasses + c] = initScores[r * _numClasses + c];
            }
            for (int i = 0; i < nVal; i++)
            {
                int r = vaRows[i];
                for (int c = 0; c < _numClasses; c++) fVa[i * _numClasses + c] = initScores[r * _numClasses + c];
            }
        }
        else if (_initialScore != 0.0)
        {
            Array.Fill(fTr, _initialScore);
            if (nVal > 0) Array.Fill(fVa, _initialScore);
        }

        BinnedFeatureStore store = BinnedFeatureStore.Build(features, trRows, vaRows, MaxBins, EnableEfb, categoricalFeatures);
        using IGpuGbdtSession? gpuSession = GpuMlAccelerator.TryCreateGbdtSession(store.Bins, nTrain, store.NumBundles, Target);

        int nBundles = store.NumBundles;
        double[] grad = new double[nTrain];
        double[] hess = new double[nTrain];
        float[]? gpuGrad = gpuSession != null ? new float[nTrain] : null;
        float[]? gpuHess = gpuSession != null ? new float[nTrain] : null;
        double[]? multiGradMag = _numClasses > 1 ? new double[nTrain] : null;
        int[] sampleOrder = new int[nTrain];
        for (int i = 0; i < nTrain; i++) sampleOrder[i] = i;

        int subCount = Math.Max(1, (int)Math.Round(nTrain * Subsample));
        int featSubCount = Math.Max(1, (int)Math.Round(nBundles * ColsampleByTree));
        int[] bundlePerm = new int[nBundles];
        for (int c = 0; c < nBundles; c++) bundlePerm[c] = c;
        int[] candBundles = new int[featSubCount];

        var rng = new Random(Seed);
        double bestValLoss = hasVal ? ComputeValidationLoss(fVa, yVa, nVal) : double.PositiveInfinity;
        int noImproveRounds = 0;
        double[] probsScratch = _numClasses > 1 ? new double[_numClasses] : Array.Empty<double>();

        for (int iter = 0; iter < NEstimators; iter++)
        {
            // Feature subsampling per round
            if (featSubCount < nBundles)
            {
                for (int i = 0; i < featSubCount; i++)
                {
                    int j = i + rng.Next(nBundles - i);
                    (bundlePerm[i], bundlePerm[j]) = (bundlePerm[j], bundlePerm[i]);
                    candBundles[i] = bundlePerm[i];
                }
            }
            else
            {
                Array.Copy(bundlePerm, candBundles, nBundles);
            }

            for (int cls = 0; cls < _numClasses; cls++)
            {
                ComputeGradientsAndHessians(fTr, yTr, cls, nTrain, grad, hess, probsScratch);

                int activeCount = nTrain;
                if (EnableGoss && nTrain >= 64)
                {
                    activeCount = ApplyGossSampling(grad, hess, sampleOrder, nTrain, rng);
                }
                else if (subCount < nTrain)
                {
                    for (int i = 0; i < subCount; i++)
                    {
                        int j = i + rng.Next(nTrain - i);
                        (sampleOrder[i], sampleOrder[j]) = (sampleOrder[j], sampleOrder[i]);
                    }
                    activeCount = subCount;
                }
                else
                {
                    for (int i = 0; i < nTrain; i++) sampleOrder[i] = i;
                }

                if (gpuSession != null && gpuGrad != null && gpuHess != null)
                {
                    for (int i = 0; i < nTrain; i++)
                    {
                        gpuGrad[i] = (float)grad[i];
                        gpuHess[i] = (float)hess[i];
                    }
                    gpuSession.UploadIterationState(gpuGrad, gpuHess, sampleOrder.AsSpan(0, activeCount));
                }

                BoostedTreeNode[] tree = GrowthMode == TreeGrowthMode.SymmetricOblivious
                    ? BuildSymmetricTree(store, grad, hess, sampleOrder, activeCount, candBundles, gpuSession)
                    : BuildLeafWiseTree(store, grad, hess, sampleOrder, activeCount, candBundles, gpuSession);

                _boostedTrees.Add(tree);
                _compatTrees.Add(ToCompatNodes(tree));

                ApplyTreeMargins(tree, store, store.Bins, fTr, nTrain, cls, _numClasses);
                if (hasVal && store.ValBins != null)
                {
                    ApplyTreeMargins(tree, store, store.ValBins, fVa, nVal, cls, _numClasses);
                }
            }

            if (hasVal)
            {
                double valLoss = ComputeValidationLoss(fVa, yVa, nVal);
                if (valLoss < bestValLoss - 1e-5)
                {
                    bestValLoss = valLoss;
                    _bestIteration = iter + 1;
                    noImproveRounds = 0;
                }
                else
                {
                    noImproveRounds++;
                    if (EarlyStoppingRounds > 0 && noImproveRounds >= EarlyStoppingRounds)
                    {
                        break;
                    }
                }
            }
            else
            {
                _bestIteration = iter + 1;
            }
        }

        if (hasVal && _bestIteration > 0 && _bestIteration * _numClasses < _boostedTrees.Count)
        {
            int keepTrees = _bestIteration * _numClasses;
            _boostedTrees.RemoveRange(keepTrees, _boostedTrees.Count - keepTrees);
            _compatTrees.RemoveRange(keepTrees, _compatTrees.Count - keepTrees);
        }
    }

    private int ApplyGossSampling(double[] grad, double[] hess, int[] sampleOrder, int nTrain, Random rng)
    {
        for (int i = 0; i < nTrain; i++) sampleOrder[i] = i;
        Array.Sort(sampleOrder, (a, b) => Math.Abs(grad[b]).CompareTo(Math.Abs(grad[a])));

        int topN = Math.Clamp((int)Math.Round(nTrain * GossTopRate), 1, nTrain);
        int rem = nTrain - topN;
        if (rem <= 0) return nTrain;

        int otherN = Math.Clamp((int)Math.Round(nTrain * GossOtherRate), 1, rem);
        double scale = (1.0 - GossTopRate) / Math.Max(1e-9, GossOtherRate);

        for (int i = 0; i < otherN; i++)
        {
            int j = topN + i + rng.Next(rem - i);
            (sampleOrder[topN + i], sampleOrder[j]) = (sampleOrder[j], sampleOrder[topN + i]);
            int r = sampleOrder[topN + i];
            grad[r] *= scale;
            hess[r] *= scale;
        }

        return topN + otherN;
    }

    private void ComputeGradientsAndHessians(
        double[] fTr,
        double[] yTr,
        int cls,
        int nTrain,
        double[] grad,
        double[] hess,
        double[] probs)
    {
        switch (Objective)
        {
            case GbdtObjective.BinaryLogLoss:
                for (int i = 0; i < nTrain; i++)
                {
                    double p = Sigmoid(fTr[i]);
                    grad[i] = p - yTr[i];
                    hess[i] = Math.Max(p * (1.0 - p), 1e-6);
                }
                break;

            case GbdtObjective.MultiClassSoftmax:
                int k = _numClasses;
                for (int i = 0; i < nTrain; i++)
                {
                    int off = i * k;
                    double maxL = fTr[off];
                    for (int c = 1; c < k; c++) if (fTr[off + c] > maxL) maxL = fTr[off + c];
                    double sumE = 0.0;
                    for (int c = 0; c < k; c++)
                    {
                        double e = Math.Exp(fTr[off + c] - maxL);
                        probs[c] = e;
                        sumE += e;
                    }
                    double p = probs[cls] / sumE;
                    int trueCls = (int)Math.Round(yTr[i]);
                    double y = trueCls == cls ? 1.0 : 0.0;
                    grad[i] = p - y;
                    hess[i] = Math.Max(2.0 * p * (1.0 - p), 1e-6);
                }
                break;

            case GbdtObjective.SquaredError:
                for (int i = 0; i < nTrain; i++)
                {
                    grad[i] = fTr[i] - yTr[i];
                    hess[i] = 1.0;
                }
                break;

            case GbdtObjective.Huber:
                double delta = HuberDelta;
                for (int i = 0; i < nTrain; i++)
                {
                    double diff = fTr[i] - yTr[i];
                    double absDiff = Math.Abs(diff);
                    if (absDiff <= delta)
                    {
                        grad[i] = diff;
                        hess[i] = 1.0;
                    }
                    else
                    {
                        grad[i] = diff > 0 ? delta : -delta;
                        hess[i] = 1e-3;
                    }
                }
                break;

            case GbdtObjective.QuantilePinball:
                double alpha = QuantileAlpha;
                for (int i = 0; i < nTrain; i++)
                {
                    double diff = fTr[i] - yTr[i];
                    grad[i] = diff >= 0.0 ? (1.0 - alpha) : -alpha;
                    hess[i] = 1.0;
                }
                break;
        }
    }

    private sealed class LeafBuildNode
    {
        public int TreeNodeIndex;
        public int Offset;
        public int Count;
        public int Depth;
        public double SumG;
        public double SumH;

        // Cached per-candidate-bundle histograms [candIdx * 256 + bin] for Histogram Subtraction
        public double[]? HistG;
        public double[]? HistH;
        public int[]? HistC;

        public int BestBundleIdx = -1;
        public int BestOriginalFeature = -1;
        public float BestThreshold;
        public bool BestDefaultLeft;
        public bool BestIsCategorical;
        public int BestSplitBin = -1;
        public int BestBundleSubMember = -1;
        public uint[]? BestCatMaskWords;
        public int BestCatMaskLength;
        public double BestGain;
        public double LeftG;
        public double LeftH;
        public int LeftCount;
    }

    private BoostedTreeNode[] BuildLeafWiseTree(
        BinnedFeatureStore store,
        double[] grad,
        double[] hess,
        int[] sampleOrder,
        int activeCount,
        int[] candBundles,
        IGpuGbdtSession? gpuSession)
    {
        var nodes = new List<BoostedTreeNode>(NumLeaves * 2);
        var activeLeaves = new List<LeafBuildNode>(NumLeaves);
        int candCount = candBundles.Length;

        double rootG = 0.0, rootH = 0.0;
        for (int i = 0; i < activeCount; i++)
        {
            int r = sampleOrder[i];
            rootG += grad[r];
            rootH += hess[r];
        }

        double rootWeight = ComputeLeafWeight(rootG, rootH);
        nodes.Add(BoostedTreeNode.CreateLeaf((float)(LearningRate * rootWeight), (float)rootH));

        var root = new LeafBuildNode
        {
            TreeNodeIndex = 0,
            Offset = 0,
            Count = activeCount,
            Depth = 0,
            SumG = rootG,
            SumH = rootH
        };

        BuildNodeHistograms(root, store, grad, hess, sampleOrder, candBundles, gpuSession);
        FindBestSplitFromHistograms(root, store, candBundles);
        if (root.BestOriginalFeature >= 0) activeLeaves.Add(root);

        int leafCount = 1;
        while (leafCount < NumLeaves && activeLeaves.Count > 0)
        {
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

            if (bestGain <= 1e-6) break;

            LeafBuildNode parent = activeLeaves[bestLeafPos];
            activeLeaves.RemoveAt(bestLeafPos);

            int bundleIdx = parent.BestBundleIdx;
            int origFeat = parent.BestOriginalFeature;
            byte[] colBins = store.Bins[bundleIdx];

            // Partition sampleOrder[Offset .. Offset + Count) in-place
            int left = parent.Offset;
            int right = parent.Offset + parent.Count - 1;

            if (parent.BestIsCategorical)
            {
                uint[] maskWords = parent.BestCatMaskWords!;
                bool defLeft = parent.BestDefaultLeft;
                while (left <= right)
                {
                    byte b = colBins[sampleOrder[left]];
                    bool goLeft = b == BinnedFeatureStore.MissingBin
                        ? defLeft
                        : ((maskWords[b >> 5] & (1u << (b & 31))) != 0);
                    if (goLeft) left++;
                    else { (sampleOrder[left], sampleOrder[right]) = (sampleOrder[right], sampleOrder[left]); right--; }
                }
            }
            else if (store.BundleIsBundled[bundleIdx])
            {
                FeatureBundleMember mem = store.BundleMembers[bundleIdx][parent.BestBundleSubMember];
                int splitRightStart = mem.BinStart + parent.BestSplitBin;
                int splitRightEnd = mem.BinStart + mem.BinCount; // exclusive
                while (left <= right)
                {
                    byte b = colBins[sampleOrder[left]];
                    bool goRight = b >= splitRightStart && b < splitRightEnd;
                    if (!goRight) left++;
                    else { (sampleOrder[left], sampleOrder[right]) = (sampleOrder[right], sampleOrder[left]); right--; }
                }
            }
            else
            {
                int splitBin = parent.BestSplitBin;
                bool defLeft = parent.BestDefaultLeft;
                while (left <= right)
                {
                    byte b = colBins[sampleOrder[left]];
                    bool goLeft = b == BinnedFeatureStore.MissingBin ? defLeft : (b <= splitBin);
                    if (goLeft) left++;
                    else { (sampleOrder[left], sampleOrder[right]) = (sampleOrder[right], sampleOrder[left]); right--; }
                }
            }

            int leftCount = left - parent.Offset;
            int rightCount = parent.Count - leftCount;
            if (leftCount < MinChildSamples || rightCount < MinChildSamples)
            {
                ReturnHistogramBuffers(parent);
                continue;
            }

            _featureImportances[origFeat] += parent.BestGain;

            double rightG = parent.SumG - parent.LeftG;
            double rightH = parent.SumH - parent.LeftH;

            int leftIdx = nodes.Count;
            nodes.Add(BoostedTreeNode.CreateLeaf((float)(LearningRate * ComputeLeafWeight(parent.LeftG, parent.LeftH)), (float)parent.LeftH));
            int rightIdx = nodes.Count;
            nodes.Add(BoostedTreeNode.CreateLeaf((float)(LearningRate * ComputeLeafWeight(rightG, rightH)), (float)rightH));

            if (parent.BestIsCategorical)
            {
                int maskOffset = _categoricalMasks.Count;
                for (int w = 0; w < parent.BestCatMaskLength; w++) _categoricalMasks.Add(parent.BestCatMaskWords![w]);
                nodes[parent.TreeNodeIndex] = BoostedTreeNode.CreateCategoricalBranch(
                    origFeat, maskOffset, parent.BestCatMaskLength, leftIdx, rightIdx, parent.BestDefaultLeft, (float)parent.SumH);
            }
            else
            {
                nodes[parent.TreeNodeIndex] = BoostedTreeNode.CreateNumericBranch(
                    origFeat, parent.BestThreshold, leftIdx, rightIdx, parent.BestDefaultLeft, (float)parent.SumH);
            }

            leafCount++;

            if (parent.Depth + 1 < MaxDepth && leafCount < NumLeaves)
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
                var rightLeaf = new LeafBuildNode
                {
                    TreeNodeIndex = rightIdx,
                    Offset = left,
                    Count = rightCount,
                    Depth = parent.Depth + 1,
                    SumG = rightG,
                    SumH = rightH
                };

                // Histogram Subtraction: build only the smaller child, subtract for the larger sibling!
                LeafBuildNode smallChild = leftCount <= rightCount ? leftLeaf : rightLeaf;
                LeafBuildNode largeChild = leftCount <= rightCount ? rightLeaf : leftLeaf;

                if (smallChild.Count >= MinChildSamples * 2)
                {
                    BuildNodeHistograms(smallChild, store, grad, hess, sampleOrder, candBundles, gpuSession);
                    FindBestSplitFromHistograms(smallChild, store, candBundles);

                    if (largeChild.Count >= MinChildSamples * 2 && parent.HistG != null)
                    {
                        SubtractParentHistograms(parent, smallChild, largeChild, candCount);
                        FindBestSplitFromHistograms(largeChild, store, candBundles);
                    }
                }
                else if (largeChild.Count >= MinChildSamples * 2)
                {
                    BuildNodeHistograms(largeChild, store, grad, hess, sampleOrder, candBundles, gpuSession);
                    FindBestSplitFromHistograms(largeChild, store, candBundles);
                }

                if (leftLeaf.BestOriginalFeature >= 0) activeLeaves.Add(leftLeaf);
                else ReturnHistogramBuffers(leftLeaf);

                if (rightLeaf.BestOriginalFeature >= 0) activeLeaves.Add(rightLeaf);
                else ReturnHistogramBuffers(rightLeaf);
            }

            ReturnHistogramBuffers(parent);
        }

        for (int i = 0; i < activeLeaves.Count; i++) ReturnHistogramBuffers(activeLeaves[i]);
        return nodes.ToArray();
    }

    private BoostedTreeNode[] BuildSymmetricTree(
        BinnedFeatureStore store,
        double[] grad,
        double[] hess,
        int[] sampleOrder,
        int activeCount,
        int[] candBundles,
        IGpuGbdtSession? gpuSession)
    {
        int candCount = candBundles.Length;
        double rootG = 0.0, rootH = 0.0;
        for (int i = 0; i < activeCount; i++)
        {
            int r = sampleOrder[i];
            rootG += grad[r];
            rootH += hess[r];
        }

        var currentLeaves = new List<LeafBuildNode>(1 << MaxDepth)
        {
            new LeafBuildNode
            {
                TreeNodeIndex = 0,
                Offset = 0,
                Count = activeCount,
                Depth = 0,
                SumG = rootG,
                SumH = rootH
            }
        };

        var levelSplits = new List<(int origFeat, int bundleIdx, float thresh, bool defLeft, bool isCat, int splitBin, int subMember, uint[]? catWords, int catLen, double gain)>();

        for (int depth = 0; depth < MaxDepth; depth++)
        {
            // Build histograms for every current leaf (using subtraction if sibling exists!)
            for (int li = 0; li < currentLeaves.Count; li++)
            {
                if (currentLeaves[li].HistG == null && currentLeaves[li].Count >= MinChildSamples)
                {
                    BuildNodeHistograms(currentLeaves[li], store, grad, hess, sampleOrder, candBundles, gpuSession);
                }
            }

            // Evaluate global best oblivious split across all current leaves for each candidate feature/bin
            double bestLevelGain = 1e-6;
            int bestBundleIdx = -1;
            int bestOrigFeat = -1;
            float bestThresh = 0f;
            bool bestDefLeft = false;
            bool bestIsCat = false;
            int bestSplitBin = -1;
            int bestSubMember = -1;
            uint[]? bestCatWords = null;
            int bestCatLen = 0;

            for (int ci = 0; ci < candCount; ci++)
            {
                int bIdx = candBundles[ci];
                if (store.BundleIsBundled[bIdx])
                {
                    FeatureBundleMember[] members = store.BundleMembers[bIdx];
                    for (int mi = 0; mi < members.Length; mi++)
                    {
                        FeatureBundleMember mem = members[mi];
                        float[] thresh = store.Thresholds[mem.OriginalFeature];
                        for (int lb = 0; lb < mem.BinCount; lb++)
                        {
                            double totalGain = 0.0;
                            bool valid = true;
                            for (int li = 0; li < currentLeaves.Count; li++)
                            {
                                var leaf = currentLeaves[li];
                                if (leaf.HistG == null || leaf.Count < MinChildSamples * 2) continue;
                                int hOff = ci * 256;
                                double rightG = 0.0, rightH = 0.0;
                                int rightC = 0;
                                for (int q = mem.BinStart + lb; q < mem.BinStart + mem.BinCount; q++)
                                {
                                    rightG += leaf.HistG[hOff + q];
                                    rightH += leaf.HistH![hOff + q];
                                    rightC += leaf.HistC![hOff + q];
                                }
                                int leftC = leaf.Count - rightC;
                                if (leftC < MinChildSamples || rightC < MinChildSamples) continue;
                                double leftG = leaf.SumG - rightG;
                                double leftH = leaf.SumH - rightH;
                                double parentScore = ComputeLeafScore(leaf.SumG, leaf.SumH);
                                double g = 0.5 * (ComputeLeafScore(leftG, leftH) + ComputeLeafScore(rightG, rightH) - parentScore);
                                if (g > 0) totalGain += g;
                            }
                            if (valid && totalGain > bestLevelGain)
                            {
                                bestLevelGain = totalGain;
                                bestBundleIdx = bIdx;
                                bestOrigFeat = mem.OriginalFeature;
                                bestThresh = thresh[lb];
                                bestDefLeft = true;
                                bestIsCat = false;
                                bestSplitBin = lb;
                                bestSubMember = mi;
                                bestCatWords = null;
                                bestCatLen = 0;
                            }
                        }
                    }
                    continue;
                }

                int origFeat = store.BundleMembers[bIdx][0].OriginalFeature;
                if (store.IsCategorical[origFeat])
                {
                    // Evaluate aggregate category score across leaves
                    int maxCode = store.CategoricalMaxCode[origFeat];
                    double[] aggG = new double[256];
                    double[] aggH = new double[256];
                    int[] aggC = new int[256];
                    for (int li = 0; li < currentLeaves.Count; li++)
                    {
                        var leaf = currentLeaves[li];
                        if (leaf.HistG == null) continue;
                        int hOff = ci * 256;
                        for (int b = 0; b <= maxCode; b++)
                        {
                            aggG[b] += leaf.HistG[hOff + b];
                            aggH[b] += leaf.HistH![hOff + b];
                            aggC[b] += leaf.HistC![hOff + b];
                        }
                    }

                    int[] cats = new int[maxCode + 1];
                    int activeCats = 0;
                    for (int b = 0; b <= maxCode; b++)
                    {
                        if (aggC[b] >= MinDataPerGroup) cats[activeCats++] = b;
                    }
                    if (activeCats < 2) continue;

                    // Insertion sort categories ascending by aggregate gradient ratio
                    for (int i = 1; i < activeCats; i++)
                    {
                        int keyCat = cats[i];
                        double keyScore = aggG[keyCat] / (aggH[keyCat] + RegLambda);
                        int j = i - 1;
                        while (j >= 0 && (aggG[cats[j]] / (aggH[cats[j]] + RegLambda)) > keyScore)
                        {
                            cats[j + 1] = cats[j];
                            j--;
                        }
                        cats[j + 1] = keyCat;
                    }

                    uint[] maskWords = new uint[(maxCode + 32) / 32];
                    for (int splitPos = 0; splitPos < activeCats - 1; splitPos++)
                    {
                        int cAdd = cats[splitPos];
                        maskWords[cAdd >> 5] |= 1u << (cAdd & 31);

                        for (int dl = 0; dl < 2; dl++)
                        {
                            bool defLeft = dl == 1;
                            double totalGain = 0.0;
                            for (int li = 0; li < currentLeaves.Count; li++)
                            {
                                var leaf = currentLeaves[li];
                                if (leaf.HistG == null || leaf.Count < MinChildSamples * 2) continue;
                                int hOff = ci * 256;
                                double lg = 0.0, lh = 0.0;
                                int lc = 0;
                                for (int k = 0; k <= splitPos; k++)
                                {
                                    int cb = cats[k];
                                    lg += leaf.HistG[hOff + cb];
                                    lh += leaf.HistH![hOff + cb];
                                    lc += leaf.HistC![hOff + cb];
                                }
                                if (defLeft)
                                {
                                    lg += leaf.HistG[hOff + BinnedFeatureStore.MissingBin];
                                    lh += leaf.HistH![hOff + BinnedFeatureStore.MissingBin];
                                    lc += leaf.HistC![hOff + BinnedFeatureStore.MissingBin];
                                }
                                int rc = leaf.Count - lc;
                                if (lc < MinChildSamples || rc < MinChildSamples) continue;
                                double g = 0.5 * (ComputeLeafScore(lg, lh) + ComputeLeafScore(leaf.SumG - lg, leaf.SumH - lh) - ComputeLeafScore(leaf.SumG, leaf.SumH));
                                if (g > 0) totalGain += g;
                            }
                            if (totalGain > bestLevelGain)
                            {
                                bestLevelGain = totalGain;
                                bestBundleIdx = bIdx;
                                bestOrigFeat = origFeat;
                                bestIsCat = true;
                                bestDefLeft = defLeft;
                                bestCatWords = (uint[])maskWords.Clone();
                                bestCatLen = maskWords.Length;
                            }
                        }
                    }
                    continue;
                }

                float[] fThresh = store.Thresholds[origFeat];
                int tCount = fThresh.Length;
                if (tCount == 0) continue;

                for (int dl = 0; dl < 2; dl++)
                {
                    bool defLeft = dl == 1;
                    // Prefix scan per leaf for this (feature, defaultLeft)
                    for (int b = 0; b < tCount; b++)
                    {
                        double totalGain = 0.0;
                        for (int li = 0; li < currentLeaves.Count; li++)
                        {
                            var leaf = currentLeaves[li];
                            if (leaf.HistG == null || leaf.Count < MinChildSamples * 2) continue;
                            int hOff = ci * 256;
                            // Note: could accumulate incrementally across b, keeping outer loop clean for arbitrary leaf counts
                            double lg = defLeft ? leaf.HistG[hOff + BinnedFeatureStore.MissingBin] : 0.0;
                            double lh = defLeft ? leaf.HistH![hOff + BinnedFeatureStore.MissingBin] : 0.0;
                            int lc = defLeft ? leaf.HistC![hOff + BinnedFeatureStore.MissingBin] : 0;
                            for (int q = 0; q <= b; q++)
                            {
                                lg += leaf.HistG[hOff + q];
                                lh += leaf.HistH![hOff + q];
                                lc += leaf.HistC![hOff + q];
                            }
                            int rc = leaf.Count - lc;
                            if (lc < MinChildSamples || rc < MinChildSamples) continue;
                            double g = 0.5 * (ComputeLeafScore(lg, lh) + ComputeLeafScore(leaf.SumG - lg, leaf.SumH - lh) - ComputeLeafScore(leaf.SumG, leaf.SumH));
                            if (g > 0) totalGain += g;
                        }
                        if (totalGain > bestLevelGain)
                        {
                            bestLevelGain = totalGain;
                            bestBundleIdx = bIdx;
                            bestOrigFeat = origFeat;
                            bestThresh = fThresh[b];
                            bestDefLeft = defLeft;
                            bestIsCat = false;
                            bestSplitBin = b;
                            bestSubMember = 0;
                            bestCatWords = null;
                            bestCatLen = 0;
                        }
                    }
                }
            }

            if (bestOrigFeat < 0) break;

            _featureImportances[bestOrigFeat] += bestLevelGain;
            levelSplits.Add((bestOrigFeat, bestBundleIdx, bestThresh, bestDefLeft, bestIsCat, bestSplitBin, bestSubMember, bestCatWords, bestCatLen, bestLevelGain));

            var nextLeaves = new List<LeafBuildNode>(currentLeaves.Count * 2);
            byte[] colBins = store.Bins[bestBundleIdx];

            for (int li = 0; li < currentLeaves.Count; li++)
            {
                LeafBuildNode parent = currentLeaves[li];
                int left = parent.Offset;
                int right = parent.Offset + parent.Count - 1;

                if (bestIsCat)
                {
                    uint[] maskWords = bestCatWords!;
                    while (left <= right)
                    {
                        byte b = colBins[sampleOrder[left]];
                        bool goLeft = b == BinnedFeatureStore.MissingBin ? bestDefLeft : ((maskWords[b >> 5] & (1u << (b & 31))) != 0);
                        if (goLeft) left++;
                        else { (sampleOrder[left], sampleOrder[right]) = (sampleOrder[right], sampleOrder[left]); right--; }
                    }
                }
                else if (store.BundleIsBundled[bestBundleIdx])
                {
                    FeatureBundleMember mem = store.BundleMembers[bestBundleIdx][bestSubMember];
                    int rStart = mem.BinStart + bestSplitBin;
                    int rEnd = mem.BinStart + mem.BinCount;
                    while (left <= right)
                    {
                        byte b = colBins[sampleOrder[left]];
                        bool goRight = b >= rStart && b < rEnd;
                        if (!goRight) left++;
                        else { (sampleOrder[left], sampleOrder[right]) = (sampleOrder[right], sampleOrder[left]); right--; }
                    }
                }
                else
                {
                    while (left <= right)
                    {
                        byte b = colBins[sampleOrder[left]];
                        bool goLeft = b == BinnedFeatureStore.MissingBin ? bestDefLeft : (b <= bestSplitBin);
                        if (goLeft) left++;
                        else { (sampleOrder[left], sampleOrder[right]) = (sampleOrder[right], sampleOrder[left]); right--; }
                    }
                }

                int lc = left - parent.Offset;
                int rc = parent.Count - lc;
                double lg = 0.0, lh = 0.0;
                for (int i = parent.Offset; i < left; i++)
                {
                    int r = sampleOrder[i];
                    lg += grad[r];
                    lh += hess[r];
                }
                double rg = parent.SumG - lg;
                double rh = parent.SumH - lh;

                var leftLeaf = new LeafBuildNode { Offset = parent.Offset, Count = lc, Depth = depth + 1, SumG = lg, SumH = lh };
                var rightLeaf = new LeafBuildNode { Offset = left, Count = rc, Depth = depth + 1, SumG = rg, SumH = rh };

                if (depth + 1 < MaxDepth && parent.HistG != null)
                {
                    LeafBuildNode small = lc <= rc ? leftLeaf : rightLeaf;
                    LeafBuildNode large = lc <= rc ? rightLeaf : leftLeaf;
                    if (small.Count >= MinChildSamples)
                    {
                        BuildNodeHistograms(small, store, grad, hess, sampleOrder, candBundles, gpuSession);
                        SubtractParentHistograms(parent, small, large, candCount);
                    }
                }

                ReturnHistogramBuffers(parent);
                nextLeaves.Add(leftLeaf);
                nextLeaves.Add(rightLeaf);
            }

            currentLeaves = nextLeaves;
        }

        for (int i = 0; i < currentLeaves.Count; i++) ReturnHistogramBuffers(currentLeaves[i]);

        // Materialize complete binary tree array of size (2^(d+1) - 1)
        int dActual = levelSplits.Count;
        int totalNodes = (1 << (dActual + 1)) - 1;
        var tree = new BoostedTreeNode[totalNodes];
        int firstLeafOffset = (1 << dActual) - 1;

        for (int d = 0; d < dActual; d++)
        {
            var sp = levelSplits[d];
            int levelStart = (1 << d) - 1;
            int levelCount = 1 << d;
            int maskOffset = -1;
            if (sp.isCat && sp.catWords != null)
            {
                maskOffset = _categoricalMasks.Count;
                for (int w = 0; w < sp.catLen; w++) _categoricalMasks.Add(sp.catWords[w]);
            }

            for (int j = 0; j < levelCount; j++)
            {
                int nodeIdx = levelStart + j;
                int lcIdx = nodeIdx * 2 + 1;
                int rcIdx = nodeIdx * 2 + 2;
                float cover = (float)Math.Max(1.0, activeCount / (double)levelCount);
                tree[nodeIdx] = sp.isCat
                    ? BoostedTreeNode.CreateCategoricalBranch(sp.origFeat, maskOffset, sp.catLen, lcIdx, rcIdx, sp.defLeft, cover)
                    : BoostedTreeNode.CreateNumericBranch(sp.origFeat, sp.thresh, lcIdx, rcIdx, sp.defLeft, cover);
            }
        }

        for (int li = 0; li < currentLeaves.Count; li++)
        {
            LeafBuildNode leaf = currentLeaves[li];
            float val = (float)(LearningRate * ComputeLeafWeight(leaf.SumG, leaf.SumH));
            tree[firstLeafOffset + li] = BoostedTreeNode.CreateLeaf(val, (float)Math.Max(leaf.SumH, 1e-6));
        }

        // Backfill exact subtree cover bottom-up for TreeSHAP
        for (int i = firstLeafOffset - 1; i >= 0; i--)
        {
            tree[i].Cover = tree[tree[i].LeftChild].Cover + tree[tree[i].RightChild].Cover;
        }

        return tree;
    }

    private static void BuildNodeHistograms(
        LeafBuildNode node,
        BinnedFeatureStore store,
        double[] grad,
        double[] hess,
        int[] sampleOrder,
        int[] candBundles,
        IGpuGbdtSession? gpuSession)
    {
        int candCount = candBundles.Length;
        int totalLen = candCount * 256;
        node.HistG = ArrayPool<double>.Shared.Rent(totalLen);
        node.HistH = ArrayPool<double>.Shared.Rent(totalLen);
        node.HistC = ArrayPool<int>.Shared.Rent(totalLen);

        if (gpuSession != null && node.Count >= 8192)
        {
            Span<float> gpuG = stackalloc float[256];
            Span<float> gpuH = stackalloc float[256];
            Span<int> gpuC = stackalloc int[256];
            for (int ci = 0; ci < candCount; ci++)
            {
                gpuSession.BuildHistogram(candBundles[ci], node.Offset, node.Count, gpuG, gpuH, gpuC);
                int off = ci * 256;
                for (int b = 0; b < 256; b++)
                {
                    node.HistG[off + b] = gpuG[b];
                    node.HistH[off + b] = gpuH[b];
                    node.HistC[off + b] = gpuC[b];
                }
            }
            return;
        }

        if (node.Count >= 4096 && candCount > 1)
        {
            Parallel.For(0, candCount, ci =>
            {
                int bIdx = candBundles[ci];
                int off = ci * 256;
                HistogramKernels.BuildGradientHessianHistogram(
                    store.Bins[bIdx],
                    grad,
                    hess,
                    sampleOrder,
                    node.Offset,
                    node.Count,
                    node.HistG.AsSpan(off, 256),
                    node.HistH.AsSpan(off, 256),
                    node.HistC.AsSpan(off, 256));
            });
        }
        else
        {
            for (int ci = 0; ci < candCount; ci++)
            {
                int bIdx = candBundles[ci];
                int off = ci * 256;
                HistogramKernels.BuildGradientHessianHistogram(
                    store.Bins[bIdx],
                    grad,
                    hess,
                    sampleOrder,
                    node.Offset,
                    node.Count,
                    node.HistG.AsSpan(off, 256),
                    node.HistH.AsSpan(off, 256),
                    node.HistC.AsSpan(off, 256));
            }
        }
    }

    private static void SubtractParentHistograms(
        LeafBuildNode parent,
        LeafBuildNode smallChild,
        LeafBuildNode largeChild,
        int candCount)
    {
        int totalLen = candCount * 256;
        largeChild.HistG = ArrayPool<double>.Shared.Rent(totalLen);
        largeChild.HistH = ArrayPool<double>.Shared.Rent(totalLen);
        largeChild.HistC = ArrayPool<int>.Shared.Rent(totalLen);

        for (int ci = 0; ci < candCount; ci++)
        {
            int off = ci * 256;
            HistogramKernels.SubtractHistogram(
                parent.HistG.AsSpan(off, 256),
                parent.HistH.AsSpan(off, 256),
                parent.HistC.AsSpan(off, 256),
                smallChild.HistG.AsSpan(off, 256),
                smallChild.HistH.AsSpan(off, 256),
                smallChild.HistC.AsSpan(off, 256),
                largeChild.HistG.AsSpan(off, 256),
                largeChild.HistH.AsSpan(off, 256),
                largeChild.HistC.AsSpan(off, 256),
                256);
        }
    }

    private static void ReturnHistogramBuffers(LeafBuildNode node)
    {
        if (node.HistG != null) { ArrayPool<double>.Shared.Return(node.HistG); node.HistG = null; }
        if (node.HistH != null) { ArrayPool<double>.Shared.Return(node.HistH); node.HistH = null; }
        if (node.HistC != null) { ArrayPool<int>.Shared.Return(node.HistC); node.HistC = null; }
    }

    private void FindBestSplitFromHistograms(
        LeafBuildNode node,
        BinnedFeatureStore store,
        int[] candBundles)
    {
        if (node.Depth >= MaxDepth || node.Count < MinChildSamples * 2 || node.HistG == null)
            return;

        double parentScore = ComputeLeafScore(node.SumG, node.SumH);
        int candCount = candBundles.Length;

        for (int ci = 0; ci < candCount; ci++)
        {
            int bundleIdx = candBundles[ci];
            int hOff = ci * 256;
            ReadOnlySpan<double> binG = node.HistG.AsSpan(hOff, 256);
            ReadOnlySpan<double> binH = node.HistH.AsSpan(hOff, 256);
            ReadOnlySpan<int> binC = node.HistC.AsSpan(hOff, 256);

            if (store.BundleIsBundled[bundleIdx])
            {
                FeatureBundleMember[] members = store.BundleMembers[bundleIdx];
                for (int mi = 0; mi < members.Length; mi++)
                {
                    FeatureBundleMember mem = members[mi];
                    float[] thresh = store.Thresholds[mem.OriginalFeature];
                    double rightG = 0.0, rightH = 0.0;
                    int rightC = 0;
                    // Scan right-to-left over active bins [BinStart + BinCount - 1 .. BinStart]
                    for (int lb = mem.BinCount - 1; lb >= 0; lb--)
                    {
                        int q = mem.BinStart + lb;
                        rightG += binG[q];
                        rightH += binH[q];
                        rightC += binC[q];
                        int bLeftC = node.Count - rightC;
                        if (rightC < MinChildSamples) continue;
                        if (bLeftC < MinChildSamples) break;

                        double bLeftG = node.SumG - rightG;
                        double bLeftH = node.SumH - rightH;
                        double gain = 0.5 * (ComputeLeafScore(bLeftG, bLeftH) + ComputeLeafScore(rightG, rightH) - parentScore);
                        if (gain > node.BestGain)
                        {
                            node.BestGain = gain;
                            node.BestBundleIdx = bundleIdx;
                            node.BestOriginalFeature = mem.OriginalFeature;
                            node.BestThreshold = thresh[lb];
                            node.BestDefaultLeft = true;
                            node.BestIsCategorical = false;
                            node.BestSplitBin = lb;
                            node.BestBundleSubMember = mi;
                            node.LeftG = bLeftG;
                            node.LeftH = bLeftH;
                            node.LeftCount = bLeftC;
                        }
                    }
                }
                continue;
            }

            int origFeat = store.BundleMembers[bundleIdx][0].OriginalFeature;
            if (store.IsCategorical[origFeat])
            {
                EvaluateCategoricalSplit(node, bundleIdx, origFeat, store.CategoricalMaxCode[origFeat], binG, binH, binC, parentScore);
                continue;
            }

            float[] fThresh = store.Thresholds[origFeat];
            int tCount = fThresh.Length;
            if (tCount == 0) continue;

            double nanG = binG[BinnedFeatureStore.MissingBin];
            double nanH = binH[BinnedFeatureStore.MissingBin];
            int nanC = binC[BinnedFeatureStore.MissingBin];

            // Option 1: Missing/NaN goes RIGHT (default)
            double leftG = 0.0, leftH = 0.0;
            int leftC = 0;
            for (int b = 0; b < tCount; b++)
            {
                leftG += binG[b];
                leftH += binH[b];
                leftC += binC[b];
                int rightC = node.Count - leftC;
                if (leftC < MinChildSamples) continue;
                if (rightC < MinChildSamples) break;

                double rightG = node.SumG - leftG;
                double rightH = node.SumH - leftH;
                double gain = 0.5 * (ComputeLeafScore(leftG, leftH) + ComputeLeafScore(rightG, rightH) - parentScore);
                if (gain > node.BestGain)
                {
                    node.BestGain = gain;
                    node.BestBundleIdx = bundleIdx;
                    node.BestOriginalFeature = origFeat;
                    node.BestThreshold = fThresh[b];
                    node.BestDefaultLeft = false;
                    node.BestIsCategorical = false;
                    node.BestSplitBin = b;
                    node.LeftG = leftG;
                    node.LeftH = leftH;
                    node.LeftCount = leftC;
                }
            }

            // Option 2: Missing/NaN goes LEFT (only needed when NaNs exist in this node)
            if (nanC > 0)
            {
                leftG = nanG;
                leftH = nanH;
                leftC = nanC;
                for (int b = 0; b < tCount; b++)
                {
                    leftG += binG[b];
                    leftH += binH[b];
                    leftC += binC[b];
                    int rightC = node.Count - leftC;
                    if (leftC < MinChildSamples) continue;
                    if (rightC < MinChildSamples) break;

                    double rightG = node.SumG - leftG;
                    double rightH = node.SumH - leftH;
                    double gain = 0.5 * (ComputeLeafScore(leftG, leftH) + ComputeLeafScore(rightG, rightH) - parentScore);
                    if (gain > node.BestGain)
                    {
                        node.BestGain = gain;
                        node.BestBundleIdx = bundleIdx;
                        node.BestOriginalFeature = origFeat;
                        node.BestThreshold = fThresh[b];
                        node.BestDefaultLeft = true;
                        node.BestIsCategorical = false;
                        node.BestSplitBin = b;
                        node.LeftG = leftG;
                        node.LeftH = leftH;
                        node.LeftCount = leftC;
                    }
                }
            }
        }
    }

    private void EvaluateCategoricalSplit(
        LeafBuildNode node,
        int bundleIdx,
        int origFeat,
        int maxCode,
        ReadOnlySpan<double> binG,
        ReadOnlySpan<double> binH,
        ReadOnlySpan<int> binC,
        double parentScore)
    {
        Span<int> activeCats = stackalloc int[maxCode + 1];
        Span<double> catScores = stackalloc double[maxCode + 1];
        int activeCount = 0;

        for (int b = 0; b <= maxCode; b++)
        {
            if (binC[b] >= MinDataPerGroup)
            {
                activeCats[activeCount] = b;
                catScores[activeCount] = binG[b] / (binH[b] + RegLambda);
                activeCount++;
            }
        }

        if (activeCount < 2) return;

        // Sort categories ascending by regularized gradient ratio: O(K log K)
        for (int i = 1; i < activeCount; i++)
        {
            int keyCat = activeCats[i];
            double keyScore = catScores[i];
            int j = i - 1;
            while (j >= 0 && catScores[j] > keyScore)
            {
                activeCats[j + 1] = activeCats[j];
                catScores[j + 1] = catScores[j];
                j--;
            }
            activeCats[j + 1] = keyCat;
            catScores[j + 1] = keyScore;
        }

        double nanG = binG[BinnedFeatureStore.MissingBin];
        double nanH = binH[BinnedFeatureStore.MissingBin];
        int nanC = binC[BinnedFeatureStore.MissingBin];
        int maskLen = (maxCode + 32) / 32;

        for (int dl = 0; dl < (nanC > 0 ? 2 : 1); dl++)
        {
            bool defLeft = dl == 1;
            double lg = defLeft ? nanG : 0.0;
            double lh = defLeft ? nanH : 0.0;
            int lc = defLeft ? nanC : 0;

            for (int pos = 0; pos < activeCount - 1; pos++)
            {
                int cb = activeCats[pos];
                lg += binG[cb];
                lh += binH[cb];
                lc += binC[cb];
                int rc = node.Count - lc;
                if (lc < MinChildSamples) continue;
                if (rc < MinChildSamples) break;

                double rg = node.SumG - lg;
                double rh = node.SumH - lh;
                double gain = 0.5 * (ComputeLeafScore(lg, lh) + ComputeLeafScore(rg, rh) - parentScore);
                if (gain > node.BestGain)
                {
                    uint[] maskWords = new uint[maskLen];
                    for (int k = 0; k <= pos; k++)
                    {
                        int c = activeCats[k];
                        maskWords[c >> 5] |= 1u << (c & 31);
                    }
                    node.BestGain = gain;
                    node.BestBundleIdx = bundleIdx;
                    node.BestOriginalFeature = origFeat;
                    node.BestIsCategorical = true;
                    node.BestDefaultLeft = defLeft;
                    node.BestCatMaskWords = maskWords;
                    node.BestCatMaskLength = maskLen;
                    node.LeftG = lg;
                    node.LeftH = lh;
                    node.LeftCount = lc;
                }
            }
        }
    }

    private static DecisionTreeNode[] ToCompatNodes(BoostedTreeNode[] tree)
    {
        var arr = new DecisionTreeNode[tree.Length];
        for (int i = 0; i < tree.Length; i++)
        {
            ref readonly BoostedTreeNode n = ref tree[i];
            arr[i] = n.IsLeaf
                ? DecisionTreeNode.CreateLeaf(n.LeafValue)
                : DecisionTreeNode.CreateBranch(n.FeatureIndex, n.Threshold, n.LeftChild, n.RightChild);
        }
        return arr;
    }

    private void ApplyTreeMargins(
        BoostedTreeNode[] tree,
        BinnedFeatureStore store,
        byte[][] bins,
        double[] margins,
        int rowCount,
        int cls,
        int numClasses)
    {
        // Pre-resolve original feature -> (bundleIdx, subMember) lookup on stack/array
        int[] featToBundle = new int[_featureCount];
        FeatureBundleMember[] featToMem = new FeatureBundleMember[_featureCount];
        for (int bi = 0; bi < store.NumBundles; bi++)
        {
            var mems = store.BundleMembers[bi];
            for (int mi = 0; mi < mems.Length; mi++)
            {
                featToBundle[mems[mi].OriginalFeature] = bi;
                featToMem[mems[mi].OriginalFeature] = mems[mi];
            }
        }

        for (int r = 0; r < rowCount; r++)
        {
            int idx = 0;
            while (true)
            {
                ref readonly BoostedTreeNode node = ref tree[idx];
                if (node.IsLeaf)
                {
                    margins[r * numClasses + cls] += node.LeafValue;
                    break;
                }

                int feat = node.FeatureIndex;
                int bIdx = featToBundle[feat];
                byte b = bins[bIdx][r];

                bool goLeft;
                if (node.IsCategorical)
                {
                    if (b == BinnedFeatureStore.MissingBin)
                    {
                        goLeft = node.DefaultLeft;
                    }
                    else
                    {
                        int word = b >> 5;
                        goLeft = word < node.CategoricalMaskLength &&
                            (_categoricalMasks[node.CategoricalMaskOffset + word] & (1u << (b & 31))) != 0;
                    }
                }
                else if (store.BundleIsBundled[bIdx])
                {
                    FeatureBundleMember mem = featToMem[feat];
                    if (b >= mem.BinStart && b < mem.BinStart + mem.BinCount)
                    {
                        int localBin = b - mem.BinStart;
                        float binLower = store.Thresholds[feat][localBin];
                        // Bundled bin localBin holds values strictly > Thresholds[localBin]
                        goLeft = binLower < node.Threshold;
                    }
                    else
                    {
                        goLeft = true; // default 0.0f <= node.Threshold (>= 0.0f)
                    }
                }
                else
                {
                    if (b == BinnedFeatureStore.MissingBin)
                    {
                        goLeft = node.DefaultLeft;
                    }
                    else
                    {
                        float[] t = store.Thresholds[feat];
                        goLeft = b < t.Length && t[b] <= node.Threshold;
                    }
                }

                idx = goLeft ? node.LeftChild : node.RightChild;
            }
        }
    }

    public void PredictRawMargins(FeatureMatrix features, Span<double> destination)
    {
        ArgumentNullException.ThrowIfNull(features);
        int rows = features.Rows;
        if (features.Columns != _featureCount)
            throw new ArgumentException($"Feature count mismatch: expected {_featureCount}, got {features.Columns}.", nameof(features));
        if (destination.Length < rows * _numClasses)
            throw new ArgumentException("Destination span is shorter than required rows * numClasses.", nameof(destination));

        if (rows == 0) return;
        int nTrees = _boostedTrees.Count;

        if (features.IsColumnar)
        {
            ReadOnlyMemory<float>[] colMemories = new ReadOnlyMemory<float>[_featureCount];
            for (int c = 0; c < _featureCount; c++) colMemories[c] = features.GetColumnMemory(c);

            for (int r = 0; r < rows; r++)
            {
                for (int c = 0; c < _numClasses; c++) destination[r * _numClasses + c] = _initialClassScores[c];
                for (int t = 0; t < nTrees; t++)
                {
                    int cls = _numClasses == 1 ? 0 : t % _numClasses;
                    destination[r * _numClasses + cls] += EvaluateTreeColumnar(_boostedTrees[t], colMemories, r);
                }
            }
            return;
        }

        if (!features.IsNative)
        {
            ReadOnlySpan<float> src = features.Span;
            int nFeat = _featureCount;
            for (int r = 0; r < rows; r++)
            {
                ReadOnlySpan<float> rowSpan = src.Slice((int)((long)r * nFeat), nFeat);
                for (int c = 0; c < _numClasses; c++) destination[r * _numClasses + c] = _initialClassScores[c];
                for (int t = 0; t < nTrees; t++)
                {
                    int cls = _numClasses == 1 ? 0 : t % _numClasses;
                    destination[r * _numClasses + cls] += EvaluateTreeRow(_boostedTrees[t], rowSpan);
                }
            }
            return;
        }

        float[]? rented = _featureCount > 256 ? ArrayPool<float>.Shared.Rent(_featureCount) : null;
        try
        {
            Span<float> rowBuf = _featureCount <= 256 ? stackalloc float[_featureCount] : rented.AsSpan(0, _featureCount);
            for (int r = 0; r < rows; r++)
            {
                features.CopyRowTo(r, rowBuf);
                for (int c = 0; c < _numClasses; c++) destination[r * _numClasses + c] = _initialClassScores[c];
                for (int t = 0; t < nTrees; t++)
                {
                    int cls = _numClasses == 1 ? 0 : t % _numClasses;
                    destination[r * _numClasses + cls] += EvaluateTreeRow(_boostedTrees[t], rowBuf);
                }
            }
        }
        finally
        {
            if (rented != null) ArrayPool<float>.Shared.Return(rented);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public double PredictRawMargin(ReadOnlySpan<float> rawFeatures)
    {
        if (rawFeatures.Length != _featureCount)
            throw new ArgumentException($"Expected {_featureCount} features, got {rawFeatures.Length}.", nameof(rawFeatures));

        double sum = _initialScore;
        for (int t = 0; t < _boostedTrees.Count; t++)
        {
            sum += EvaluateTreeRow(_boostedTrees[t], rawFeatures);
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public double PredictRawMargin(ReadOnlySpan<double> rawFeatures)
    {
        if (rawFeatures.Length != _featureCount)
            throw new ArgumentException($"Expected {_featureCount} features, got {rawFeatures.Length}.", nameof(rawFeatures));

        double sum = _initialScore;
        for (int t = 0; t < _boostedTrees.Count; t++)
        {
            sum += EvaluateTreeRowDouble(_boostedTrees[t], rawFeatures);
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private bool EvaluateCategoricalMask(in BoostedTreeNode node, float val)
    {
        if (float.IsNaN(val) || val < 0f) return node.DefaultLeft;
        int code = (int)MathF.Round(val);
        int word = code >> 5;
        if (word >= node.CategoricalMaskLength) return false;
        return (_categoricalMasks[node.CategoricalMaskOffset + word] & (1u << (code & 31))) != 0;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private double EvaluateTreeRow(BoostedTreeNode[] nodes, ReadOnlySpan<float> row)
    {
        int idx = 0;
        while (true)
        {
            ref readonly BoostedTreeNode node = ref nodes[idx];
            if (node.IsLeaf) return node.LeafValue;

            float val = row[node.FeatureIndex];
            bool goLeft = node.IsCategorical
                ? EvaluateCategoricalMask(in node, val)
                : (float.IsNaN(val) ? node.DefaultLeft : (val <= node.Threshold));
            idx = goLeft ? node.LeftChild : node.RightChild;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private double EvaluateTreeRowDouble(BoostedTreeNode[] nodes, ReadOnlySpan<double> row)
    {
        int idx = 0;
        while (true)
        {
            ref readonly BoostedTreeNode node = ref nodes[idx];
            if (node.IsLeaf) return node.LeafValue;

            double val = row[node.FeatureIndex];
            bool goLeft = node.IsCategorical
                ? EvaluateCategoricalMask(in node, (float)val)
                : (double.IsNaN(val) ? node.DefaultLeft : (val <= node.Threshold));
            idx = goLeft ? node.LeftChild : node.RightChild;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private double EvaluateTreeColumnar(BoostedTreeNode[] nodes, ReadOnlyMemory<float>[] cols, int row)
    {
        int idx = 0;
        while (true)
        {
            ref readonly BoostedTreeNode node = ref nodes[idx];
            if (node.IsLeaf) return node.LeafValue;

            float val = cols[node.FeatureIndex].Span[row];
            bool goLeft = node.IsCategorical
                ? EvaluateCategoricalMask(in node, val)
                : (float.IsNaN(val) ? node.DefaultLeft : (val <= node.Threshold));
            idx = goLeft ? node.LeftChild : node.RightChild;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private double ComputeLeafWeight(double sumG, double sumH)
    {
        double softG = SoftThreshold(sumG, RegAlpha);
        return softG == 0.0 ? 0.0 : -softG / (sumH + RegLambda);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private double ComputeLeafScore(double sumG, double sumH)
    {
        double softG = SoftThreshold(sumG, RegAlpha);
        return softG == 0.0 ? 0.0 : (softG * softG) / (sumH + RegLambda);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double SoftThreshold(double g, double alpha)
    {
        if (g > alpha) return g - alpha;
        if (g < -alpha) return g + alpha;
        return 0.0;
    }

    private double ComputeValidationLoss(double[] logits, double[] targets, int nVal)
    {
        double sum = 0.0;
        switch (Objective)
        {
            case GbdtObjective.BinaryLogLoss:
                for (int i = 0; i < nVal; i++)
                {
                    double z = logits[i];
                    sum += Math.Max(z, 0.0) - z * targets[i] + Math.Log(1.0 + Math.Exp(-Math.Abs(z)));
                }
                return sum / nVal;

            case GbdtObjective.MultiClassSoftmax:
                int k = _numClasses;
                for (int i = 0; i < nVal; i++)
                {
                    int off = i * k;
                    double maxL = logits[off];
                    for (int c = 1; c < k; c++) if (logits[off + c] > maxL) maxL = logits[off + c];
                    double sumE = 0.0;
                    for (int c = 0; c < k; c++) sumE += Math.Exp(logits[off + c] - maxL);
                    int yCls = Math.Clamp((int)Math.Round(targets[i]), 0, k - 1);
                    sum += Math.Log(sumE) - (logits[off + yCls] - maxL);
                }
                return sum / nVal;

            case GbdtObjective.SquaredError:
                for (int i = 0; i < nVal; i++)
                {
                    double d = logits[i] - targets[i];
                    sum += d * d;
                }
                return sum / nVal;

            case GbdtObjective.Huber:
                double delta = HuberDelta;
                for (int i = 0; i < nVal; i++)
                {
                    double a = Math.Abs(logits[i] - targets[i]);
                    sum += a <= delta ? 0.5 * a * a : delta * (a - 0.5 * delta);
                }
                return sum / nVal;

            case GbdtObjective.QuantilePinball:
                double alpha = QuantileAlpha;
                for (int i = 0; i < nVal; i++)
                {
                    double diff = targets[i] - logits[i];
                    sum += diff >= 0.0 ? alpha * diff : (alpha - 1.0) * diff;
                }
                return sum / nVal;

            default:
                return 0.0;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static double Sigmoid(double z)
    {
        if (z >= 0.0) return 1.0 / (1.0 + Math.Exp(-z));
        double ez = Math.Exp(z);
        return ez / (1.0 + ez);
    }

    // Serialization helpers
    internal void RestoreState(
        int featureCount,
        int numClasses,
        int bestIteration,
        double initialScore,
        double[] initialClassScores,
        double[] featureImportances,
        List<BoostedTreeNode[]> trees,
        List<uint> categoricalMasks)
    {
        _featureCount = featureCount;
        _numClasses = numClasses;
        _bestIteration = bestIteration;
        _initialScore = initialScore;
        _initialClassScores = (double[])initialClassScores.Clone();
        _featureImportances = (double[])featureImportances.Clone();
        _boostedTrees.Clear();
        _compatTrees.Clear();
        foreach (var t in trees)
        {
            _boostedTrees.Add(t);
            _compatTrees.Add(ToCompatNodes(t));
        }
        _categoricalMasks.Clear();
        _categoricalMasks.AddRange(categoricalMasks);
    }
}
