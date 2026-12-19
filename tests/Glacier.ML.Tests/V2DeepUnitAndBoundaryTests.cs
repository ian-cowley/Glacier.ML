using System;
using System.IO;
using Glacier.ML.Anomaly;
using Glacier.ML.Clustering;
using Glacier.ML.Compute;
using Glacier.ML.Core;
using Glacier.ML.Decomposition;
using Glacier.ML.Explainability;
using Glacier.ML.Linear;
using Glacier.ML.Manifold;
using Glacier.ML.ModelSelection;
using Glacier.ML.Pipelines;
using Glacier.ML.Preprocessing;
using Glacier.ML.Serialization;
using Glacier.ML.Trees;
using Xunit;

namespace Glacier.ML.Tests;

public sealed class V2DeepUnitAndBoundaryTests
{
    [Fact]
    public void Gbdt_NanRouting_Goss_Efb_MultiWordCategoricals_And_SymmetricOblivious_WorkAndValidate()
    {
        // 1. Learned NaN DefaultLeft routing (test both NaN->class1 and NaN->class0)
        const int rows = 450;
        using (var nanMat = new FeatureMatrix(rows, 2))
        {
            float[] yNan = new float[rows];
            var rng = new Random(17);
            for (int r = 0; r < rows; r++)
            {
                if (r % 3 == 0)
                {
                    nanMat.SetValue(r, 0, float.NaN);
                    nanMat.SetValue(r, 1, (float)rng.NextDouble());
                    yNan[r] = 1f;
                }
                else
                {
                    nanMat.SetValue(r, 0, (float)(rng.NextDouble() * 3.0 + 1.0));
                    nanMat.SetValue(r, 1, (float)rng.NextDouble());
                    yNan[r] = 0f;
                }
            }

            var gbdtNan = new FastGradientBoostedClassifier(
                nEstimators: 20, maxDepth: 3, numLeaves: 7, learningRate: 0.15,
                regLambda: 1.0, regAlpha: 0.0, minChildSamples: 8,
                subsample: 1.0, colsampleByTree: 1.0, maxBins: 32, earlyStoppingRounds: 0,
                seed: 42, target: GpuTarget.Cpu);
            gbdtNan.Fit(nanMat, yNan);

            float[] nanPred = new float[rows];
            gbdtNan.Predict(nanMat, nanPred);
            Assert.True(Metrics.Accuracy(yNan, nanPred) >= 0.98f);
            Span<float> nanRow = [float.NaN, 0.5f];
            Assert.Equal(1.0f, gbdtNan.PredictRow(nanRow));
            Assert.Contains(gbdtNan.BoostedTrees[0], n => !n.IsLeaf && n.FeatureIndex == 0 && (n.Flags & BoostedTreeNode.FlagDefaultLeft) != 0);
        }

        // 2. Multi-word (>32) categorical bitset split + GOSS + EFB + SymmetricOblivious
        const int catRows = 600;
        using (var catMat = new FeatureMatrix(catRows, 6))
        {
            float[] yCat = new float[catRows];
            var rng = new Random(29);
            for (int r = 0; r < catRows; r++)
            {
                int cat = r % 40; // spans 2 uint bitset words (bits 0..39)
                catMat.SetValue(r, 0, cat);
                // Sparse mutually exclusive one-hot columns 1,2,3 for EFB bundling
                for (int c = 1; c <= 3; c++) catMat.SetValue(r, c, (r % 3 == c - 1) ? 1f : 0f);
                catMat.SetValue(r, 4, (float)(rng.NextDouble() * 2.0 - 1.0));
                catMat.SetValue(r, 5, (float)(rng.NextDouble() * 0.2));
                yCat[r] = (cat is 1 or 5 or 34 or 39) ? 1f : 0f;
            }

            var obliviousGossEfb = new FastGradientBoostedClassifier(
                nEstimators: 30, maxDepth: 4, numLeaves: 16, learningRate: 0.2,
                regLambda: 0.5, regAlpha: 0.0, minChildSamples: 5,
                subsample: 1.0, colsampleByTree: 1.0, maxBins: 64, earlyStoppingRounds: 0,
                seed: 42, numClasses: 2, growthMode: TreeGrowthMode.SymmetricOblivious,
                enableGoss: true, gossTopRate: 0.3, gossOtherRate: 0.2,
                enableEfb: true, minDataPerGroup: 5, target: GpuTarget.Cpu);
            obliviousGossEfb.Fit(catMat, yCat, categoricalFeatures: new[] { 0 });

            float[] catPred = new float[catRows];
            obliviousGossEfb.Predict(catMat, catPred);
            Assert.True(Metrics.Accuracy(yCat, catPred) >= 0.96f, $"Expected >= 0.96, got {Metrics.Accuracy(yCat, catPred):F4}");
            Assert.Contains(obliviousGossEfb.BoostedTrees.SelectMany(t => t), n => n.IsCategorical && n.CategoricalMaskLength >= 2);
        }

        // 3. Constructor boundary checks
        Assert.Throws<ArgumentOutOfRangeException>(() => new FastGradientBoostedClassifier(
            10, 3, 7, 0.1, 1.0, 0.0, 5, 1.0, 1.0, 32, 0, 42,
            enableGoss: true, gossTopRate: 0.7, gossOtherRate: 0.5));
        Assert.Throws<ArgumentOutOfRangeException>(() => new FastGradientBoostedClassifier(
            10, 3, 7, 0.1, 1.0, 0.0, 5, 1.0, 1.0, maxBins: 3, 0, 42));
    }

    [Fact]
    public void Gbdt_MultiClass_And_Regressor_Huber_Quantile_MeetObjectiveInvariants()
    {
        const int rows = 480;
        using var matrix = new FeatureMatrix(rows, 3);
        float[] yMulti = new float[rows];
        float[] yReg = new float[rows];
        var rng = new Random(43);

        for (int r = 0; r < rows; r++)
        {
            int cls = r % 4;
            float x0 = (cls - 1.5f) * 2.5f + (float)(rng.NextDouble() * 0.6 - 0.3);
            float x1 = (float)(rng.NextDouble() * 4.0 - 2.0);
            float x2 = (float)(rng.NextDouble() * 2.0 - 1.0);
            matrix.SetValue(r, 0, x0);
            matrix.SetValue(r, 1, x1);
            matrix.SetValue(r, 2, x2);
            yMulti[r] = cls;

            float noise = (float)(rng.NextDouble() * 1.4 - 0.7);
            if (r % 30 == 0) noise += 12.0f;
            yReg[r] = 2.0f * x0 - 1.2f * x1 + noise;
        }

        var mc = new FastGradientBoostedClassifier(
            nEstimators: 25, maxDepth: 3, numLeaves: 8, learningRate: 0.15,
            regLambda: 1.0, regAlpha: 0.0, minChildSamples: 5,
            subsample: 1.0, colsampleByTree: 1.0, maxBins: 32, earlyStoppingRounds: 0,
            seed: 42, numClasses: 4, target: GpuTarget.Cpu);
        mc.Fit(matrix, yMulti);

        double[] probs = new double[rows * 4];
        mc.PredictProbabilities(matrix, default, probs);
        for (int r = 0; r < rows; r++)
        {
            double s = probs[r * 4] + probs[r * 4 + 1] + probs[r * 4 + 2] + probs[r * 4 + 3];
            Assert.True(Math.Abs(s - 1.0) < 1e-4);
        }
        float[] mcPred = new float[rows];
        mc.Predict(matrix, mcPred);
        int ok = 0;
        for (int r = 0; r < rows; r++) if (MathF.Abs(mcPred[r] - yMulti[r]) < 0.1f) ok++;
        Assert.True((float)ok / rows >= 0.95f);

        // Huber + QuantilePinball monotonicity (q10 <= q50 <= q90 on >= 90% of rows)
        var huber = new FastGradientBoostedRegressor(
            nEstimators: 50, maxDepth: 4, learningRate: 0.1, earlyStoppingRounds: 0,
            objective: GbdtObjective.Huber, growthMode: TreeGrowthMode.SymmetricOblivious, huberDelta: 1.5, target: GpuTarget.Cpu);
        huber.Fit(matrix, yReg);
        float[] pHuber = new float[rows];
        huber.Predict(matrix, pHuber);
        Assert.True(Metrics.Mae(yReg, pHuber) < 2.0f);

        var q10 = new FastGradientBoostedRegressor(nEstimators: 50, maxDepth: 4, learningRate: 0.1, earlyStoppingRounds: 0, objective: GbdtObjective.QuantilePinball, quantileAlpha: 0.1, target: GpuTarget.Cpu);
        var q50 = new FastGradientBoostedRegressor(nEstimators: 50, maxDepth: 4, learningRate: 0.1, earlyStoppingRounds: 0, objective: GbdtObjective.QuantilePinball, quantileAlpha: 0.5, target: GpuTarget.Cpu);
        var q90 = new FastGradientBoostedRegressor(nEstimators: 50, maxDepth: 4, learningRate: 0.1, earlyStoppingRounds: 0, objective: GbdtObjective.QuantilePinball, quantileAlpha: 0.9, target: GpuTarget.Cpu);
        q10.Fit(matrix, yReg);
        q50.Fit(matrix, yReg);
        q90.Fit(matrix, yReg);

        float[] pq10 = new float[rows], pq50 = new float[rows], pq90 = new float[rows];
        q10.Predict(matrix, pq10);
        q50.Predict(matrix, pq50);
        q90.Predict(matrix, pq90);
        int ordered = 0;
        for (int r = 0; r < rows; r++) if (pq10[r] <= pq50[r] + 0.5f && pq50[r] <= pq90[r] + 0.5f && pq90[r] > pq10[r]) ordered++;
        Assert.True((float)ordered / rows >= 0.90f);

        Assert.Throws<ArgumentException>(() => new FastGradientBoostedRegressor(objective: GbdtObjective.BinaryLogLoss));
        Assert.Throws<ArgumentOutOfRangeException>(() => new FastGradientBoostedRegressor(objective: GbdtObjective.QuantilePinball, quantileAlpha: 1.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new FastGradientBoostedRegressor(objective: GbdtObjective.Huber, huberDelta: 0.0));
    }

    [Fact]
    public void LinearTreeShap_AdditivityAxiom_And_ZeroBytesPerOp_AcrossModelsAndMultiClass()
    {
        const int rows = 240;
        const int cols = 4;
        using var matrix = new FeatureMatrix(rows, cols);
        float[] yBin = new float[rows];
        float[] yMulti = new float[rows];
        float[] yReg = new float[rows];
        var rng = new Random(61);

        for (int r = 0; r < rows; r++)
        {
            float x0 = (r % 12 == 0) ? float.NaN : (float)(rng.NextDouble() * 4.0 - 2.0);
            float x1 = (float)(rng.NextDouble() * 4.0 - 2.0);
            float x2 = r % 4;
            float x3 = (float)(rng.NextDouble() * 2.0 - 1.0);
            matrix.SetValue(r, 0, x0);
            matrix.SetValue(r, 1, x1);
            matrix.SetValue(r, 2, x2);
            matrix.SetValue(r, 3, x3);

            float eff0 = float.IsNaN(x0) ? 1.5f : x0;
            yBin[r] = (eff0 + 0.5f * x1) > 0f ? 1f : 0f;
            yMulti[r] = eff0 < -0.5f ? 0f : (eff0 > 0.5f ? 2f : 1f);
            yReg[r] = 2.0f * eff0 - 0.8f * x1 + x2;
        }

        // 1. Binary GBDT with NaN + categorical splits: 0 B/op and exact local accuracy
        var gbdtBin = new FastGradientBoostedClassifier(
            nEstimators: 15, maxDepth: 3, numLeaves: 7, learningRate: 0.15,
            regLambda: 1.0, regAlpha: 0.0, minChildSamples: 5,
            subsample: 1.0, colsampleByTree: 1.0, maxBins: 32, earlyStoppingRounds: 0,
            seed: 42, enableEfb: false, target: GpuTarget.Cpu);
        gbdtBin.Fit(matrix, yBin, categoricalFeatures: new[] { 2 });

        var binExp = new TreeShapExplainer(gbdtBin);
        double[] shapBin = new double[cols];
        float[] nanRow = [float.NaN, 0.4f, 2f, -0.1f];
        binExp.ExplainRow(nanRow, shapBin);

        long beforeBin = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 200; i++) binExp.ExplainRow(nanRow, shapBin);
        Assert.Equal(0L, GC.GetAllocatedBytesForCurrentThread() - beforeBin);

        double binMargin = gbdtBin.PredictRawMargin(nanRow);
        double binSum = binExp.ExpectedValue + shapBin[0] + shapBin[1] + shapBin[2] + shapBin[3];
        Assert.True(Math.Abs(binMargin - binSum) < 1e-4, $"Binary SHAP mismatch: {binMargin} vs {binSum}");

        // 2. Multiclass GBDT: sum_i phi_{c,i} + phi_{c,0} == margin_c and 0 B/op
        var gbdtMulti = new FastGradientBoostedClassifier(
            nEstimators: 12, maxDepth: 3, numLeaves: 7, learningRate: 0.15,
            regLambda: 1.0, regAlpha: 0.0, minChildSamples: 5,
            subsample: 1.0, colsampleByTree: 1.0, maxBins: 32, earlyStoppingRounds: 0,
            seed: 42, numClasses: 3, target: GpuTarget.Cpu);
        gbdtMulti.Fit(matrix, yMulti);

        var multiExp = new TreeShapExplainer(gbdtMulti);
        double[] shapMulti = new double[cols * 3];
        float[] testRow = [0.8f, -0.5f, 1f, 0.2f];
        multiExp.ExplainRow(testRow, shapMulti);

        long beforeMulti = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 200; i++) multiExp.ExplainRow(testRow, shapMulti);
        Assert.Equal(0L, GC.GetAllocatedBytesForCurrentThread() - beforeMulti);

        using var singleRowMat = new FeatureMatrix(new[] { 0.8f, -0.5f, 1f, 0.2f }, 1, cols);
        double[] rawMargins = new double[3];
        gbdtMulti.PredictRawMargins(singleRowMat, rawMargins);
        for (int c = 0; c < 3; c++)
        {
            double clsSum = multiExp.ExpectedValues[c];
            for (int f = 0; f < cols; f++) clsSum += shapMulti[c * cols + f];
            Assert.True(Math.Abs(rawMargins[c] - clsSum) < 1e-4, $"Class {c} SHAP mismatch: {rawMargins[c]} vs {clsSum}");
        }

        // 3. Regressor GBDT
        var gbdtReg = new FastGradientBoostedRegressor(nEstimators: 15, maxDepth: 3, learningRate: 0.15, earlyStoppingRounds: 0, target: GpuTarget.Cpu);
        gbdtReg.Fit(matrix, yReg);
        var regExp = new TreeShapExplainer(gbdtReg);
        regExp.ExplainRow(testRow, shapBin);
        double regSum = regExp.ExpectedValue + shapBin[0] + shapBin[1] + shapBin[2] + shapBin[3];
        Assert.True(Math.Abs(gbdtReg.PredictRow(testRow) - regSum) < 1e-3);
    }

    [Fact]
    public void ElasticNet_GapScreening_And_LbfgsSolver_ConvergeAccurately()
    {
        const int rows = 320;
        const int cols = 10;
        using var matrix = new FeatureMatrix(rows, cols);
        float[] y = new float[rows];
        var rng = new Random(77);
        for (int r = 0; r < rows; r++)
        {
            float x0 = (float)(rng.NextDouble() * 4.0 - 2.0);
            float x1 = 0.65f * x0 + (float)(rng.NextDouble() * 2.0 - 1.0);
            matrix.SetValue(r, 0, x0);
            matrix.SetValue(r, 1, x1);
            for (int c = 2; c < cols; c++) matrix.SetValue(r, c, (float)(rng.NextDouble() * 0.05 - 0.025));
            y[r] = 4.0f * x0 - 2.5f * x1 + 0.75f;
        }

        var enGap = new ElasticNetRegression(alpha: 0.5f, l1Ratio: 0.8f, maxIterations: 2000, tolerance: 1e-6f, useSafeScreening: true);
        var enNoGap = new ElasticNetRegression(alpha: 0.5f, l1Ratio: 0.8f, maxIterations: 2000, tolerance: 1e-6f, useSafeScreening: false);
        enGap.Fit(matrix, y);
        enNoGap.Fit(matrix, y);

        Assert.True(enGap.ScreenedFeatureCount > 0, "Expected GAP safe screening to drop irrelevant columns.");
        for (int c = 0; c < cols; c++)
        {
            Assert.True(MathF.Abs(enGap.Weights[c] - enNoGap.Weights[c]) <= 1e-3f);
        }
        Assert.True(MathF.Abs(enGap.Intercept - enNoGap.Intercept) <= 1e-3f);

        Assert.Throws<ArgumentOutOfRangeException>(() => new ElasticNetRegression(alpha: -0.1f));
        Assert.Throws<ArgumentOutOfRangeException>(() => new ElasticNetRegression(l1Ratio: 1.5f));

        // L-BFGS minimization on coupled anisotropic convex quadratic:
        // f(x, y) = 3*(x - 2)^2 + 7*(y + 3)^2 + 2*(x - 2)*(y + 3), unique minimum at (2, -3)
        double[] quad = [-4.5, 5.2];
        var (iters, converged, loss) = LbfgsSolver.Minimize(
            quad,
            (ReadOnlySpan<double> p, Span<double> g) =>
            {
                double dx = p[0] - 2.0, dy = p[1] + 3.0;
                g[0] = 6.0 * dx + 2.0 * dy;
                g[1] = 14.0 * dy + 2.0 * dx;
                return 3.0 * dx * dx + 7.0 * dy * dy + 2.0 * dx * dy;
            },
            maxIterations: 100,
            tolerance: 1e-10);
        Assert.True(converged && iters > 0 && iters < 30);
        Assert.True(loss < 1e-12);
        Assert.True(Math.Abs(quad[0] - 2.0) < 1e-6);
        Assert.True(Math.Abs(quad[1] + 3.0) < 1e-6);

        // Already-stationary starting point finishes in 0 iterations
        double[] opt = [1.0, 1.0];
        var (zeroIters, zeroConv, zeroLoss) = LbfgsSolver.Minimize(opt, (p, g) =>
        {
            g[0] = p[0] - 1.0;
            g[1] = p[1] - 1.0;
            return 0.5 * (g[0] * g[0] + g[1] * g[1]);
        });
        Assert.Equal(0, zeroIters);
        Assert.True(zeroConv);
        Assert.Equal(0.0, zeroLoss, 10);
    }

    [Fact]
    public void Unsupervised_Hdbscan_IsolationForest_And_Umap_HandleBoundariesAndZeroAlloc()
    {
        // Hdbscan boundary: n < minClusterSize marks all points noise
        using (var tiny = new FeatureMatrix(4, 2))
        {
            for (int i = 0; i < 4; i++) { tiny.SetValue(i, 0, i); tiny.SetValue(i, 1, i); }
            var hdbTiny = new Hdbscan(minClusterSize: 6, target: GpuTarget.Cpu);
            hdbTiny.Fit(tiny);
            Assert.Equal(0, hdbTiny.ClusterCount);
            Assert.All(hdbTiny.Labels, lbl => Assert.Equal(-1, lbl));
        }

        // Hdbscan + IsolationForest + Umap on 3-cluster + outlier dataset
        const int rows = 150;
        using var matrix = new FeatureMatrix(rows, 4);
        var rng = new Random(91);
        for (int r = 0; r < rows - 1; r++)
        {
            float baseVal = (r % 3) * 15f;
            for (int c = 0; c < 4; c++) matrix.SetValue(r, c, baseVal + (float)(rng.NextDouble() * 0.6 - 0.3));
        }
        for (int c = 0; c < 4; c++) matrix.SetValue(rows - 1, c, 80f); // far outlier

        var hdb = new Hdbscan(minClusterSize: 10, minSamples: 5, target: GpuTarget.Cpu);
        hdb.Fit(matrix);
        Assert.True(hdb.ClusterCount >= 2);
        Assert.Equal(-1, hdb.Labels[rows - 1]);
        Assert.True(hdb.OutlierScores[rows - 1] >= hdb.OutlierScores[0]);

        // IsolationForest standard (0 B/op ScoreRow) & Extended (extensionLevel=2)
        var iforest = new IsolationForest(nEstimators: 50, maxSamples: 64, extensionLevel: 0, seed: 42);
        iforest.Fit(matrix);
        float[] inlierRow = new float[4];
        float[] outlierRow = [80f, 80f, 80f, 80f];
        matrix.CopyRowTo(0, inlierRow);
        Assert.True(iforest.ScoreRow(outlierRow) > iforest.ScoreRow(inlierRow));

        iforest.ScoreRow(inlierRow);
        long beforeIf = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 200; i++) _ = iforest.ScoreRow(inlierRow);
        Assert.Equal(0L, GC.GetAllocatedBytesForCurrentThread() - beforeIf);

        var eif = new IsolationForest(nEstimators: 50, maxSamples: 64, extensionLevel: 2, seed: 42);
        eif.Fit(matrix);
        Assert.True(eif.ScoreRow(outlierRow) > eif.ScoreRow(inlierRow));

        // Umap deterministic seed reproducibility & n < 3 guard
        var umap1 = new Umap(nComponents: 2, nNeighbors: 8, nEpochs: 25, seed: 42, target: GpuTarget.Cpu);
        var umap2 = new Umap(nComponents: 2, nNeighbors: 8, nEpochs: 25, seed: 42, target: GpuTarget.Cpu);
        float[] emb1 = umap1.FitTransform(matrix);
        float[] emb2 = umap2.FitTransform(matrix);
        Assert.Equal(emb1, emb2);
        Assert.All(emb1, v => Assert.True(float.IsFinite(v)));

        using var tooSmall = new FeatureMatrix(2, 2);
        Assert.Throws<ArgumentException>(() => umap1.FitTransform(tooSmall));
    }

    [Fact]
    public void MlPipeline_PreservesCallerInputs_And_HpoSearchesFindHighScoringConfigs()
    {
        const int rows = 150;
        using var raw = new FeatureMatrix(rows, 3);
        float[] y = new float[rows];
        var rng = new Random(133);
        for (int r = 0; r < rows; r++)
        {
            float x0 = (r % 10 == 0) ? float.NaN : (float)(rng.NextDouble() * 4.0 - 2.0);
            float x1 = (float)(rng.NextDouble() * 4.0 - 2.0);
            raw.SetValue(r, 0, x0);
            raw.SetValue(r, 1, x1 * 50f); // wide scale difference to test StandardScaler
            raw.SetValue(r, 2, (float)(rng.NextDouble() * 0.5));
            y[r] = ((float.IsNaN(x0) ? 0f : x0) + x1) > 0f ? 1f : 0f;
        }

        var pipe = new MlPipeline<FastGradientBoostedClassifier>(
                new FastGradientBoostedClassifier(15, 3, 7, 0.15, 1.0, 0.0, 5, 1.0, 1.0, 32, 0, 42, target: GpuTarget.Cpu))
            .AddStep(new SimpleImputer(ImputeStrategy.Median))
            .AddStep(new StandardScaler());

        pipe.Fit(raw, y);
        // Caller's NaN values must remain intact after Fit & Predict
        Assert.True(float.IsNaN(raw.GetValue(0, 0)));

        float[] batchPred = new float[rows];
        pipe.Predict(raw, batchPred);
        Assert.True(float.IsNaN(raw.GetValue(0, 0)));
        Assert.True(Metrics.Accuracy(y, batchPred) >= 0.88f);

        Span<float> rowBuf = stackalloc float[3];
        raw.CopyRowTo(5, rowBuf);
        Assert.Equal(batchPred[5], pipe.PredictRow(rowBuf));

        // HalvingSearchCV & BayesianTpeSearch over mixed ParameterSpace
        var space = new ParameterSpace()
            .AddFloat("lr", 0.05, 0.3, logScale: true)
            .AddInt("depth", 2, 4)
            .AddChoice("growth", "leaf", "oblivious");

        var halving = HyperparameterSearch.HalvingSearchCV(
            space,
            (tp, resource) =>
            {
                var mode = tp.GetChoice("growth") == "oblivious" ? TreeGrowthMode.SymmetricOblivious : TreeGrowthMode.LeafWise;
                var m = new FastGradientBoostedClassifier(
                    nEstimators: 5 + resource * 2, maxDepth: tp.GetInt("depth"), numLeaves: 8,
                    learningRate: tp.GetFloat("lr"), regLambda: 1.0, regAlpha: 0.0, minChildSamples: 5,
                    subsample: 1.0, colsampleByTree: 1.0, maxBins: 32, earlyStoppingRounds: 0,
                    seed: 42, growthMode: mode, target: GpuTarget.Cpu);
                m.Fit(raw, y);
                float[] pr = new float[rows];
                m.Predict(raw, pr);
                return Metrics.Accuracy(y, pr);
            },
            numInitialCandidates: 6, minResource: 1, maxResource: 4, factor: 2, parallel: false);
        Assert.True(halving.BestScore >= 0.88);
        Assert.True(halving.EvaluatedTrials >= 6);

        var tpe = HyperparameterSearch.BayesianTpeSearch(
            space,
            tp =>
            {
                double lr = tp.GetFloat("lr");
                int d = tp.GetInt("depth");
                // Smooth synthetic objective peaking near lr=0.18, depth=3
                return 1.0 - Math.Abs(lr - 0.18) - 0.05 * Math.Abs(d - 3);
            },
            nTrials: 12, nStartupTrials: 4, seed: 42);
        Assert.True(tpe.BestScore > 0.90);
        Assert.Equal(12, tpe.EvaluatedTrials);
    }

    [Fact]
    public void GlacierModelSerializer_FileRoundTrips_And_CorruptHeaderRejection()
    {
        using var matrix = new FeatureMatrix(120, 3);
        float[] y = new float[120];
        var rng = new Random(15);
        for (int r = 0; r < 120; r++)
        {
            int cat = r % 3;
            float x1 = (float)(rng.NextDouble() * 4.0 - 2.0);
            matrix.SetValue(r, 0, cat);
            matrix.SetValue(r, 1, x1);
            matrix.SetValue(r, 2, (float)rng.NextDouble());
            y[r] = (cat == 0 || x1 > 0.5f) ? 1f : 0f;
        }

        var gbdt = new FastGradientBoostedClassifier(12, 3, 7, 0.15, 1.0, 0.0, 4, 1.0, 1.0, 32, 0, 42, enableEfb: false, target: GpuTarget.Cpu);
        gbdt.Fit(matrix, y, categoricalFeatures: new[] { 0 });

        double[] origProbs = new double[120];
        gbdt.PredictProbabilities(matrix, default, origProbs);

        string tmpPath = Path.Combine(Path.GetTempPath(), $"glacier_ml_{Guid.NewGuid():N}.bin");
        try
        {
            GlacierModelSerializer.Save(tmpPath, gbdt);
            var reloaded = GlacierModelSerializer.LoadGradientBoostedClassifier(tmpPath);
            double[] newProbs = new double[120];
            reloaded.PredictProbabilities(matrix, default, newProbs);
            Assert.Equal(origProbs, newProbs);

            // Corrupt magic header must fail cleanly
            byte[] bad = File.ReadAllBytes(tmpPath);
            bad[0] ^= 0xFF;
            using var badStream = new MemoryStream(bad);
            Assert.Throws<InvalidDataException>(() => GlacierModelSerializer.LoadGradientBoostedClassifier(badStream));
        }
        finally
        {
            if (File.Exists(tmpPath)) File.Delete(tmpPath);
        }

        // FastDecisionTree file/stream round-trip
        var dt = new FastDecisionTree(4, 2);
        dt.Fit(matrix, y);
        float[] dtOrig = new float[120];
        float[] dtBack = new float[120];
        dt.Predict(matrix, dtOrig);
        using var ms = new MemoryStream();
        GlacierModelSerializer.Save(ms, dt);
        ms.Position = 0;
        GlacierModelSerializer.LoadDecisionTree(ms).Predict(matrix, dtBack);
        Assert.Equal(dtOrig, dtBack);
    }

    [Fact]
    public void CpuOnlyModels_RejectExplicitGpuTargets_WithNotSupportedException()
    {
        using var matrix = new FeatureMatrix(32, 3);
        float[] y = new float[32];
        for (int r = 0; r < 32; r++)
        {
            matrix.SetValue(r, 0, r * 0.1f);
            matrix.SetValue(r, 1, (r % 3) * 0.5f);
            matrix.SetValue(r, 2, 1f);
            y[r] = r % 2;
        }

        foreach (GpuTarget target in new[] { GpuTarget.Nvidia, GpuTarget.Amd, GpuTarget.DualGpu })
        {
            Assert.Throws<NotSupportedException>(() => new FastLogisticRegression(0.05f, 10, 0.01f, target).Fit(matrix, y));
            Assert.Throws<NotSupportedException>(() => new FastLinearRegression(0.1f, target: target).Fit(matrix, y));
            Assert.Throws<NotSupportedException>(() => new FastPCA(2, target: target).Fit(matrix));
        }
    }
}

[Collection("GpuHardwareSequential")]
public sealed class V2GpuHonestyContractTests
{
    [Theory]
    [InlineData(GpuTarget.Nvidia)]
    [InlineData(GpuTarget.Amd)]
    [InlineData(GpuTarget.DualGpu)]
    public void ExplicitGpuTargets_WhenHardwareUnavailable_ThrowPlatformNotSupportedNeverFallback(GpuTarget target)
    {
        using var matrix = new FeatureMatrix(48, 3);
        float[] y = new float[48];
        for (int r = 0; r < 48; r++)
        {
            matrix.SetValue(r, 0, (r % 4) + 0.1f);
            matrix.SetValue(r, 1, (r % 5) * 0.3f);
            matrix.SetValue(r, 2, 0.2f);
            y[r] = r % 2;
        }

        // Fit CPU GBDT first so we can verify TreeShapExplainer.Explain(GpuTarget) honesty too
        var cpuGbdt = new FastGradientBoostedClassifier(5, 3, 7, 0.1, 1.0, 0.0, 4, 1.0, 1.0, 16, 0, 42, target: GpuTarget.Cpu);
        cpuGbdt.Fit(matrix, y);
        var explainer = new TreeShapExplainer(cpuGbdt);
        double[] shapOut = new double[48 * 3];

        float[] a = new float[64], b = new float[64], dst = new float[64];
        try
        {
            CudaMlBackend.Instance.SimulateUnavailable = true;
            HipMlBackend.Instance.SimulateUnavailable = true;

            Assert.Throws<PlatformNotSupportedException>(() => GpuMlAccelerator.VectorAdd(a, b, dst, target));
            Assert.Throws<PlatformNotSupportedException>(() => new KMeans(2, target: target).Fit(matrix));
            Assert.Throws<PlatformNotSupportedException>(() =>
                new FastGradientBoostedClassifier(4, 3, 7, 0.1, 1.0, 0.0, 4, 1.0, 1.0, 16, 0, 42, target: target).Fit(matrix, y));
            Assert.Throws<PlatformNotSupportedException>(() =>
                new FastGradientBoostedRegressor(4, 3, 7, 0.1, earlyStoppingRounds: 0, target: target).Fit(matrix, y));
            Assert.Throws<PlatformNotSupportedException>(() => explainer.Explain(matrix, shapOut, target));
            Assert.Throws<PlatformNotSupportedException>(() => new Hdbscan(minClusterSize: 4, target: target).Fit(matrix));
            Assert.Throws<PlatformNotSupportedException>(() => new Umap(nNeighbors: 4, nEpochs: 5, target: target).FitTransform(matrix));
        }
        finally
        {
            CudaMlBackend.Instance.SimulateUnavailable = false;
            HipMlBackend.Instance.SimulateUnavailable = false;
        }
    }
}
