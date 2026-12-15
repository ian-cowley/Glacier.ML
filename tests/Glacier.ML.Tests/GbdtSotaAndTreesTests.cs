using System;
using Glacier.ML.Core;
using Glacier.ML.Interop;
using Glacier.ML.Preprocessing;
using Glacier.ML.Trees;
using Glacier.Polaris;
using Glacier.Polaris.Data;
using Xunit;

namespace Glacier.ML.Tests;

public class GbdtSotaAndTreesTests
{
    [Fact]
    public void Gbdt_LearnedNanRouting_RoutesMissingValuesToOptimalSide()
    {
        const int rows = 400;
        using var matrix = new FeatureMatrix(rows, 2);
        float[] y = new float[rows];
        var rng = new Random(7);

        for (int r = 0; r < rows; r++)
        {
            if (r % 3 == 0)
            {
                // All NaN rows on feature 0 belong strongly to class 1, while non-NaN feature 0 > 0 is class 0!
                matrix.SetValue(r, 0, float.NaN);
                matrix.SetValue(r, 1, (float)rng.NextDouble());
                y[r] = 1f;
            }
            else
            {
                float x0 = (float)(rng.NextDouble() * 4.0 + 1.0);
                matrix.SetValue(r, 0, x0);
                matrix.SetValue(r, 1, (float)rng.NextDouble());
                y[r] = 0f;
            }
        }

        var gbdt = new FastGradientBoostedClassifier(
            nEstimators: 25, maxDepth: 3, numLeaves: 7, learningRate: 0.15,
            regLambda: 1.0, regAlpha: 0.0, minChildSamples: 10,
            subsample: 1.0, colsampleByTree: 1.0, maxBins: 32, earlyStoppingRounds: 0,
            seed: 42, target: GpuTarget.Cpu);
        gbdt.Fit(matrix, y);

        float[] preds = new float[rows];
        gbdt.Predict(matrix, preds);
        float acc = Metrics.Accuracy(y, preds);
        Assert.True(acc >= 0.98f, $"Expected NaN routing accuracy >= 0.98, got {acc:F4}");

        // Zero-alloc PredictRow(Span<float>) check on explicit NaN row
        Span<float> nanRow = stackalloc float[] { float.NaN, 0.5f };
        Assert.Equal(1.0f, gbdt.PredictRow(nanRow));
    }

    [Fact]
    public void Gbdt_OptimalCategoricalSplit_LearnsNonMonotonicSubsetPartition()
    {
        // Categories 0 and 3 -> class 1; categories 1 and 2 -> class 0 (impossible for a single numeric threshold!)
        const int rows = 400;
        using var matrix = new FeatureMatrix(rows, 2);
        float[] y = new float[rows];
        var rng = new Random(11);
        for (int r = 0; r < rows; r++)
        {
            int cat = r % 4;
            matrix.SetValue(r, 0, cat);
            matrix.SetValue(r, 1, (float)(rng.NextDouble() * 0.1));
            y[r] = (cat == 0 || cat == 3) ? 1f : 0f;
        }

        var gbdt = new FastGradientBoostedClassifier(
            nEstimators: 15, maxDepth: 2, numLeaves: 4, learningRate: 0.2,
            regLambda: 1.0, regAlpha: 0.0, minChildSamples: 10,
            subsample: 1.0, colsampleByTree: 1.0, maxBins: 32, earlyStoppingRounds: 0,
            seed: 42, enableEfb: false, minDataPerGroup: 5, target: GpuTarget.Cpu);
        gbdt.Fit(matrix, y, categoricalFeatures: new[] { 0 });

        float[] preds = new float[rows];
        gbdt.Predict(matrix, preds);
        Assert.Equal(1.0f, Metrics.Accuracy(y, preds));
    }

    [Fact]
    public void Gbdt_SymmetricObliviousTrees_AndGossAndEfb_ConvergeAccurately()
    {
        const int rows = 500;
        const int cols = 8;
        using var matrix = new FeatureMatrix(rows, cols);
        float[] y = new float[rows];
        var rng = new Random(19);
        for (int r = 0; r < rows; r++)
        {
            float x0 = (float)(rng.NextDouble() * 2.0 - 1.0);
            float x1 = (float)(rng.NextDouble() * 2.0 - 1.0);
            matrix.SetValue(r, 0, x0);
            matrix.SetValue(r, 1, x1);
            // Sparse mutually exclusive one-hot columns 2,3,4 to exercise EFB
            for (int c = 2; c < 5; c++) matrix.SetValue(r, c, (r % 3 == c - 2) ? 1f : 0f);
            for (int c = 5; c < cols; c++) matrix.SetValue(r, c, (float)rng.NextDouble() * 0.2f);
            y[r] = (x0 * x0 + x1 > 0.35f) ? 1f : 0f;
        }

        var oblivious = new FastGradientBoostedClassifier(
            nEstimators: 40, maxDepth: 4, numLeaves: 16, learningRate: 0.12,
            regLambda: 1.0, regAlpha: 0.0, minChildSamples: 10,
            subsample: 1.0, colsampleByTree: 1.0, maxBins: 32, earlyStoppingRounds: 0,
            seed: 42, growthMode: TreeGrowthMode.SymmetricOblivious,
            enableGoss: true, gossTopRate: 0.25, gossOtherRate: 0.15, enableEfb: true, target: GpuTarget.Cpu);
        oblivious.Fit(matrix, y);

        double[] probs = new double[rows];
        oblivious.PredictProbabilities(matrix, default, probs);
        float[] probsF = Array.ConvertAll(probs, v => (float)v);
        float auc = Metrics.RocAuc(Array.ConvertAll(y, v => (int)v), probsF);
        Assert.True(auc >= 0.92f, $"Oblivious+GOSS+EFB ROC-AUC expected >= 0.92, got {auc:F4}");
    }

    [Fact]
    public void Gbdt_MultiClassSoftmax_ProducesValidProbabilityDistribution()
    {
        const int rows = 450;
        using var matrix = new FeatureMatrix(rows, 4);
        float[] y = new float[rows];
        var rng = new Random(55);
        for (int r = 0; r < rows; r++)
        {
            int cls = r % 3;
            float cx = cls == 0 ? -3f : (cls == 1 ? 0f : 3f);
            float cy = cls == 1 ? 3f : -1f;
            matrix.SetValue(r, 0, cx + (float)(rng.NextDouble() - 0.5));
            matrix.SetValue(r, 1, cy + (float)(rng.NextDouble() - 0.5));
            matrix.SetValue(r, 2, (float)rng.NextDouble());
            matrix.SetValue(r, 3, (float)rng.NextDouble());
            y[r] = cls;
        }

        var mc = new FastGradientBoostedClassifier(
            nEstimators: 25, maxDepth: 3, numLeaves: 8, learningRate: 0.15,
            regLambda: 1.0, regAlpha: 0.0, minChildSamples: 5,
            subsample: 1.0, colsampleByTree: 1.0, maxBins: 32, earlyStoppingRounds: 0,
            seed: 42, numClasses: 3, target: GpuTarget.Cpu);
        mc.Fit(matrix, y);

        double[] probs = new double[rows * 3];
        mc.PredictProbabilities(matrix, default, probs);
        for (int r = 0; r < rows; r++)
        {
            double sum = probs[r * 3] + probs[r * 3 + 1] + probs[r * 3 + 2];
            Assert.True(Math.Abs(sum - 1.0) < 1e-4);
        }

        float[] preds = new float[rows];
        mc.Predict(matrix, preds);
        int correct = 0;
        for (int r = 0; r < rows; r++) if (MathF.Abs(preds[r] - y[r]) < 0.1f) correct++;
        Assert.True((float)correct / rows >= 0.97f);
    }

    [Fact]
    public void FastGradientBoostedRegressor_SquaredHuberAndQuantile_WorkProperly()
    {
        const int rows = 400;
        using var matrix = new FeatureMatrix(rows, 2);
        float[] y = new float[rows];
        var rng = new Random(33);
        for (int r = 0; r < rows; r++)
        {
            float x0 = (float)(rng.NextDouble() * 10.0 - 5.0);
            float x1 = (float)(rng.NextDouble() * 4.0 - 2.0);
            matrix.SetValue(r, 0, x0);
            matrix.SetValue(r, 1, x1);
            float noise = (float)(rng.NextDouble() * 1.6 - 0.8);
            // Add occasional large outlier for Huber robustness check
            if (r % 40 == 0) noise += 15.0f;
            y[r] = 2.0f * x0 - 1.5f * x1 + noise;
        }

        var l2 = new FastGradientBoostedRegressor(nEstimators: 60, maxDepth: 4, learningRate: 0.1, earlyStoppingRounds: 0, objective: GbdtObjective.SquaredError, target: GpuTarget.Cpu);
        l2.Fit(matrix, y);
        float[] pL2 = new float[rows];
        l2.Predict(matrix, pL2);
        Assert.True(Metrics.R2Score(y, pL2) > 0.85f);

        var huber = new FastGradientBoostedRegressor(nEstimators: 60, maxDepth: 4, learningRate: 0.1, earlyStoppingRounds: 0, objective: GbdtObjective.Huber, huberDelta: 1.5, target: GpuTarget.Cpu);
        huber.Fit(matrix, y);
        float[] pHuber = new float[rows];
        huber.Predict(matrix, pHuber);
        Assert.True(Metrics.Mae(y, pHuber) < 2.0f);

        var q10 = new FastGradientBoostedRegressor(nEstimators: 60, maxDepth: 4, learningRate: 0.1, earlyStoppingRounds: 0, objective: GbdtObjective.QuantilePinball, quantileAlpha: 0.1, target: GpuTarget.Cpu);
        var q90 = new FastGradientBoostedRegressor(nEstimators: 60, maxDepth: 4, learningRate: 0.1, earlyStoppingRounds: 0, objective: GbdtObjective.QuantilePinball, quantileAlpha: 0.9, target: GpuTarget.Cpu);
        q10.Fit(matrix, y);
        q90.Fit(matrix, y);
        float[] pq10 = new float[rows];
        float[] pq90 = new float[rows];
        q10.Predict(matrix, pq10);
        q90.Predict(matrix, pq90);

        int ordered = 0;
        for (int r = 0; r < rows; r++) if (pq90[r] > pq10[r]) ordered++;
        Assert.True((float)ordered / rows >= 0.95f);
    }

    [Fact]
    public void RandomForestRegressor_AndDecisionTreeRegressor_AndOrderedTargetEncoder_Work()
    {
        const int rows = 300;
        using var matrix = new FeatureMatrix(rows, 3);
        float[] y = new float[rows];
        int[] cats = new int[rows];
        var rng = new Random(71);
        for (int r = 0; r < rows; r++)
        {
            float x0 = (float)(rng.NextDouble() * 6.0);
            float x1 = (float)(rng.NextDouble() * 4.0);
            int c = r % 4;
            cats[r] = c;
            matrix.SetValue(r, 0, x0);
            matrix.SetValue(r, 1, x1);
            matrix.SetValue(r, 2, c);
            y[r] = 1.5f * x0 - 0.5f * x1 + c * 3.0f;
        }

        var dtr = new FastDecisionTreeRegressor(maxDepth: 6, minSamplesSplit: 4);
        dtr.Fit(matrix, y);
        float[] pdt = new float[rows];
        dtr.Predict(matrix, pdt);
        Assert.True(Metrics.R2Score(y, pdt) > 0.85f);

        var rfr = new FastRandomForestRegressor(numTrees: 30, maxDepth: 6, useExtraTrees: false, seed: 42, computeOobScore: true);
        rfr.Fit(matrix, y);
        float[] prf = new float[rows];
        rfr.Predict(matrix, prf);
        Assert.True(Metrics.R2Score(y, prf) > 0.90f);
        Assert.True(float.IsFinite(rfr.OutOfBagR2Score) && rfr.OutOfBagR2Score > 0.70f);

        var extra = new FastRandomForestRegressor(numTrees: 30, maxDepth: 6, useExtraTrees: true, seed: 42, computeOobScore: false);
        extra.Fit(matrix, y);
        float[] pex = new float[rows];
        extra.Predict(matrix, pex);
        Assert.True(Metrics.R2Score(y, pex) > 0.85f);

        var ote = new OrderedTargetEncoder(smoothing: 5.0);
        float[] encoded = new float[rows];
        ote.FitTransform(cats, y, encoded);
        Assert.True(encoded[3] > encoded[0]); // cat 3 has higher target mean than cat 0
        float[] inferred = new float[4];
        ote.Transform(new[] { 0, 1, 2, 3 }, inferred);
        Assert.True(inferred[3] > inferred[2] && inferred[2] > inferred[1] && inferred[1] > inferred[0]);
    }

    [Fact]
    public void PolarisExtensions_SupportsCategoricalEnumBoolDecimal_AndGbdtHelpers()
    {
        using var fNum = new Float32Series("x", new float[] { 1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f });
        using var fBool = new BooleanSeries("flag", new bool[] { false, false, false, false, true, true, true, true });
        using var fDec = new DecimalSeries("amt", new decimal?[] { 1.1m, 1.2m, 1.3m, 1.4m, 9.1m, 9.2m, 9.3m, 9.4m });
        using var catCol = CategoricalSeries.FromStrings("tier", new[] { "A", "B", "A", "B", "C", "C", "A", "C" });
        using var targetCol = new Float32Series("y", new float[] { 0f, 0f, 0f, 0f, 1f, 1f, 1f, 1f });

        using var df = new DataFrame(new ISeries[] { fNum, fBool, fDec, catCol, targetCol });

        string[] featureNames = { "x", "flag", "amt", "tier" };
        int[] catIndices = df.ExtractCategoricalIndices(featureNames);
        Assert.Equal(new[] { 3 }, catIndices);

        using var fm = df.ToFeatureMatrix(featureNames);
        Assert.Equal(8, fm.Rows);
        Assert.Equal(4, fm.Columns);

        var gbdt = df.FitGradientBoostedClassifier("y", featureNames, nEstimators: 8, maxDepth: 2, target: GpuTarget.Cpu);
        Assert.Equal(4, gbdt.FeatureCount);

        var reg = df.FitGradientBoostedRegressor("y", featureNames, nEstimators: 8, maxDepth: 2, target: GpuTarget.Cpu);
        Assert.Equal(4, reg.FeatureCount);

        var lr = df.FitLinearRegression("y", new[] { "x", "amt" });
        Assert.Equal(2, lr.NFeatures);
    }
}
