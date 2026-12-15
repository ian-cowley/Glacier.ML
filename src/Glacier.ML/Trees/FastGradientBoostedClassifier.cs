using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using Glacier.ML.Core;

namespace Glacier.ML.Trees;

/// <summary>
/// SOTA histogram Newton Gradient Boosted Decision Tree classifier supporting:
/// binary log-loss and multiclass softmax, per-sample initial offsets (<c>initScores</c>),
/// L1/L2 leaf regularization, histogram subtraction, LightGBM GOSS and EFB,
/// optimal $O(K \log K)$ categorical splits, CatBoost-style symmetric (oblivious) trees,
/// learned missing-value (<c>NaN</c>) routing, and NVIDIA CUDA + AMD ROCm/HIP offload.
/// </summary>
public sealed class FastGradientBoostedClassifier : IPredictor, IEstimator<FastGradientBoostedClassifier>
{
    private readonly GbdtCoreEngine _engine;
    private readonly int _configuredNumClasses;

    public IReadOnlyList<DecisionTreeNode[]> Trees => _engine.CompatTrees;
    public IReadOnlyList<BoostedTreeNode[]> BoostedTrees => _engine.BoostedTrees;
    internal IReadOnlyList<uint> CategoricalMasks => _engine.CategoricalMasks;
    public double[] FeatureImportances => _engine.FeatureImportances;
    public double LearningRate => _engine.LearningRate;
    public int MaxDepth => _engine.MaxDepth;
    public int NumLeaves => _engine.NumLeaves;
    public int FeatureCount => _engine.FeatureCount;
    public int BestIteration => _engine.BestIteration;
    public double InitialScore => _engine.InitialScore;
    public int NumClasses => _engine.NumClasses;
    public GbdtObjective Objective => _engine.Objective;
    public TreeGrowthMode GrowthMode => _engine.GrowthMode;
    public GpuTarget Target => _engine.Target;

    /// <summary>
    /// v1.2.0 backward-compatible constructor for binary log-loss GBDT.
    /// </summary>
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
        : this(
            nEstimators, maxDepth, numLeaves, learningRate, regLambda, regAlpha,
            minChildSamples, subsample, colsampleByTree, maxBins, earlyStoppingRounds, seed,
            numClasses: 2,
            growthMode: TreeGrowthMode.LeafWise,
            enableGoss: false,
            gossTopRate: 0.2,
            gossOtherRate: 0.1,
            enableEfb: true,
            minDataPerGroup: 10,
            target: GpuTarget.Cpu)
    {
    }

    public FastGradientBoostedClassifier(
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
        int numClasses = 2,
        TreeGrowthMode growthMode = TreeGrowthMode.LeafWise,
        bool enableGoss = false,
        double gossTopRate = 0.2,
        double gossOtherRate = 0.1,
        bool enableEfb = true,
        int minDataPerGroup = 10,
        GpuTarget target = GpuTarget.Auto)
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
        if (numClasses < 2) throw new ArgumentOutOfRangeException(nameof(numClasses));
        if (gossTopRate <= 0.0 || gossOtherRate <= 0.0 || gossTopRate + gossOtherRate > 1.0)
            throw new ArgumentOutOfRangeException(nameof(gossTopRate), "GOSS rates must be positive and sum <= 1.0.");

        _configuredNumClasses = numClasses;
        GbdtObjective obj = numClasses > 2 ? GbdtObjective.MultiClassSoftmax : GbdtObjective.BinaryLogLoss;
        _engine = new GbdtCoreEngine(
            obj, growthMode, nEstimators, maxDepth, numLeaves, learningRate, regLambda, regAlpha,
            minChildSamples, subsample, colsampleByTree, maxBins, earlyStoppingRounds, seed,
            enableGoss, gossTopRate, gossOtherRate, enableEfb, huberDelta: 1.0, quantileAlpha: 0.5,
            minDataPerGroup, target);
    }

    FastGradientBoostedClassifier IEstimator<FastGradientBoostedClassifier>.Fit(FeatureMatrix features, ReadOnlySpan<float> targets)
    {
        Fit(features, targets);
        return this;
    }

    public void Fit(
        FeatureMatrix features,
        ReadOnlySpan<float> targets,
        ReadOnlySpan<float> initScores = default,
        ReadOnlySpan<int> trainIndices = default,
        ReadOnlySpan<int> valIndices = default)
    {
        _engine.Fit(features, targets, initScores, trainIndices, valIndices, ReadOnlySpan<int>.Empty, _configuredNumClasses);
    }

    public void Fit(
        FeatureMatrix features,
        ReadOnlySpan<float> targets,
        ReadOnlySpan<int> categoricalFeatures,
        ReadOnlySpan<float> initScores = default,
        ReadOnlySpan<int> trainIndices = default,
        ReadOnlySpan<int> valIndices = default,
        int? numClasses = null)
    {
        int effectiveClasses = numClasses ?? _configuredNumClasses;
        if (_engine.Objective == GbdtObjective.MultiClassSoftmax && effectiveClasses < 2)
            throw new ArgumentOutOfRangeException(nameof(numClasses));

        _engine.Fit(features, targets, initScores, trainIndices, valIndices, categoricalFeatures, effectiveClasses);
    }

    public void PredictRawMargins(FeatureMatrix features, Span<double> destination)
        => _engine.PredictRawMargins(features, destination);

    public void PredictProbabilities(FeatureMatrix features, ReadOnlySpan<float> initScores, Span<double> destination)
    {
        ArgumentNullException.ThrowIfNull(features);
        int rows = features.Rows;
        int k = _engine.NumClasses;

        if (k == 1)
        {
            _engine.PredictRawMargins(features, destination);
            if (!initScores.IsEmpty && initScores.Length < rows)
                throw new ArgumentException("InitScores length is shorter than FeatureMatrix rows.", nameof(initScores));

            for (int r = 0; r < rows; r++)
            {
                double baseL = initScores.IsEmpty ? 0.0 : initScores[r];
                destination[r] = GbdtCoreEngine.Sigmoid(baseL + destination[r]);
            }
            return;
        }

        if (destination.Length < rows * k)
            throw new ArgumentException("Destination span smaller than rows * NumClasses.", nameof(destination));
        if (!initScores.IsEmpty && initScores.Length < rows * k)
            throw new ArgumentException("InitScores span smaller than rows * NumClasses.", nameof(initScores));

        _engine.PredictRawMargins(features, destination);
        for (int r = 0; r < rows; r++)
        {
            int off = r * k;
            double maxL = double.NegativeInfinity;
            for (int c = 0; c < k; c++)
            {
                double z = destination[off + c] + (initScores.IsEmpty ? 0.0 : initScores[off + c]);
                destination[off + c] = z;
                if (z > maxL) maxL = z;
            }
            double sumE = 0.0;
            for (int c = 0; c < k; c++)
            {
                double e = Math.Exp(destination[off + c] - maxL);
                destination[off + c] = e;
                sumE += e;
            }
            double inv = 1.0 / sumE;
            for (int c = 0; c < k; c++) destination[off + c] *= inv;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public double PredictRawMargin(ReadOnlySpan<double> rawFeatures)
        => _engine.PredictRawMargin(rawFeatures);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public double PredictRawMargin(ReadOnlySpan<float> rawFeatures)
        => _engine.PredictRawMargin(rawFeatures);

    public void Predict(FeatureMatrix features, Span<float> predictions)
    {
        ArgumentNullException.ThrowIfNull(features);
        if (_engine.FeatureCount <= 0)
            throw new InvalidOperationException("FastGradientBoostedClassifier must be fit before calling Predict.");
        int rows = features.Rows;
        if (predictions.Length < rows)
            throw new ArgumentException("Predictions span is smaller than feature rows.", nameof(predictions));

        int k = _engine.NumClasses;
        double[] margins = new double[rows * k];
        _engine.PredictRawMargins(features, margins);

        if (k == 1)
        {
            for (int r = 0; r < rows; r++)
                predictions[r] = margins[r] >= 0.0 ? 1.0f : 0.0f;
        }
        else
        {
            for (int r = 0; r < rows; r++)
            {
                int off = r * k;
                int bestCls = 0;
                double bestVal = margins[off];
                for (int c = 1; c < k; c++)
                {
                    if (margins[off + c] > bestVal)
                    {
                        bestVal = margins[off + c];
                        bestCls = c;
                    }
                }
                predictions[r] = bestCls;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float PredictRow(ReadOnlySpan<float> row)
    {
        if (_engine.FeatureCount <= 0)
            throw new InvalidOperationException("FastGradientBoostedClassifier must be fit before calling PredictRow.");
        if (_engine.NumClasses > 1)
            throw new InvalidOperationException("PredictRow(Span<float>) returns binary label; use PredictProbabilities for multiclass.");

        return _engine.PredictRawMargin(row) >= 0.0 ? 1.0f : 0.0f;
    }

    internal GbdtCoreEngine CoreEngine => _engine;
}
