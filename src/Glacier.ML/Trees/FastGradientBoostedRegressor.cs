using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using Glacier.ML.Core;

namespace Glacier.ML.Trees;

/// <summary>
/// SOTA histogram Newton Gradient Boosted Decision Tree regressor supporting
/// L2 (<see cref="GbdtObjective.SquaredError"/>), <see cref="GbdtObjective.Huber"/>,
/// and <see cref="GbdtObjective.QuantilePinball"/> objectives, GOSS, EFB, optimal categorical splits,
/// symmetric (oblivious) trees, learned missing-value (<c>NaN</c>) routing, and CUDA/HIP acceleration.
/// </summary>
public sealed class FastGradientBoostedRegressor : IPredictor, IEstimator<FastGradientBoostedRegressor>
{
    private readonly GbdtCoreEngine _engine;

    public IReadOnlyList<BoostedTreeNode[]> BoostedTrees => _engine.BoostedTrees;
    internal IReadOnlyList<uint> CategoricalMasks => _engine.CategoricalMasks;
    public double[] FeatureImportances => _engine.FeatureImportances;
    public double LearningRate => _engine.LearningRate;
    public int MaxDepth => _engine.MaxDepth;
    public int NumLeaves => _engine.NumLeaves;
    public int FeatureCount => _engine.FeatureCount;
    public int BestIteration => _engine.BestIteration;
    public double InitialScore => _engine.InitialScore;
    public GbdtObjective Objective => _engine.Objective;
    public TreeGrowthMode GrowthMode => _engine.GrowthMode;
    public GpuTarget Target => _engine.Target;

    public FastGradientBoostedRegressor(
        int nEstimators = 100,
        int maxDepth = 4,
        int numLeaves = 15,
        double learningRate = 0.05,
        double regLambda = 1.0,
        double regAlpha = 0.0,
        int minChildSamples = 10,
        double subsample = 0.85,
        double colsampleByTree = 0.85,
        int maxBins = 64,
        int earlyStoppingRounds = 10,
        int seed = 42,
        GbdtObjective objective = GbdtObjective.SquaredError,
        TreeGrowthMode growthMode = TreeGrowthMode.LeafWise,
        bool enableGoss = false,
        double gossTopRate = 0.2,
        double gossOtherRate = 0.1,
        bool enableEfb = true,
        double huberDelta = 1.0,
        double quantileAlpha = 0.5,
        int minDataPerGroup = 10,
        GpuTarget target = GpuTarget.Auto)
    {
        if (objective is not (GbdtObjective.SquaredError or GbdtObjective.Huber or GbdtObjective.QuantilePinball))
            throw new ArgumentException($"FastGradientBoostedRegressor supports SquaredError, Huber, or QuantilePinball (got {objective}).", nameof(objective));
        if (nEstimators <= 0) throw new ArgumentOutOfRangeException(nameof(nEstimators));
        if (maxDepth <= 0) throw new ArgumentOutOfRangeException(nameof(maxDepth));
        if (numLeaves < 2) throw new ArgumentOutOfRangeException(nameof(numLeaves));
        if (learningRate <= 0.0 || !double.IsFinite(learningRate)) throw new ArgumentOutOfRangeException(nameof(learningRate));
        if (regLambda < 0.0 || !double.IsFinite(regLambda)) throw new ArgumentOutOfRangeException(nameof(regLambda));
        if (regAlpha < 0.0 || !double.IsFinite(regAlpha)) throw new ArgumentOutOfRangeException(nameof(regAlpha));
        if (minChildSamples < 1) throw new ArgumentOutOfRangeException(nameof(minChildSamples));
        if (subsample <= 0.0 || subsample > 1.0) throw new ArgumentOutOfRangeException(nameof(subsample));
        if (colsampleByTree <= 0.0 || colsampleByTree > 1.0) throw new ArgumentOutOfRangeException(nameof(colsampleByTree));
        if (maxBins < 4 || maxBins > 255) throw new ArgumentOutOfRangeException(nameof(maxBins));
        if (huberDelta <= 0.0 || !double.IsFinite(huberDelta)) throw new ArgumentOutOfRangeException(nameof(huberDelta));
        if (quantileAlpha <= 0.0 || quantileAlpha >= 1.0 || !double.IsFinite(quantileAlpha)) throw new ArgumentOutOfRangeException(nameof(quantileAlpha));

        _engine = new GbdtCoreEngine(
            objective, growthMode, nEstimators, maxDepth, numLeaves, learningRate, regLambda, regAlpha,
            minChildSamples, subsample, colsampleByTree, maxBins, earlyStoppingRounds, seed,
            enableGoss, gossTopRate, gossOtherRate, enableEfb, huberDelta, quantileAlpha,
            minDataPerGroup, target);
    }

    FastGradientBoostedRegressor IEstimator<FastGradientBoostedRegressor>.Fit(FeatureMatrix features, ReadOnlySpan<float> targets)
    {
        Fit(features, targets);
        return this;
    }

    public void Fit(
        FeatureMatrix features,
        ReadOnlySpan<float> targets,
        ReadOnlySpan<int> categoricalFeatures = default,
        ReadOnlySpan<float> initScores = default,
        ReadOnlySpan<int> trainIndices = default,
        ReadOnlySpan<int> valIndices = default)
    {
        _engine.Fit(features, targets, initScores, trainIndices, valIndices, categoricalFeatures, numClasses: 1);
    }

    public void Predict(FeatureMatrix features, Span<float> predictions)
    {
        ArgumentNullException.ThrowIfNull(features);
        if (_engine.FeatureCount <= 0)
            throw new InvalidOperationException("FastGradientBoostedRegressor must be fit before calling Predict.");
        int rows = features.Rows;
        if (predictions.Length < rows)
            throw new ArgumentException("Predictions span is smaller than feature rows.", nameof(predictions));

        double[] raw = new double[rows];
        _engine.PredictRawMargins(features, raw);
        for (int r = 0; r < rows; r++) predictions[r] = (float)raw[r];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float PredictRow(ReadOnlySpan<float> row)
    {
        if (_engine.FeatureCount <= 0)
            throw new InvalidOperationException("FastGradientBoostedRegressor must be fit before calling PredictRow.");
        return (float)_engine.PredictRawMargin(row);
    }

    internal GbdtCoreEngine CoreEngine => _engine;
}
