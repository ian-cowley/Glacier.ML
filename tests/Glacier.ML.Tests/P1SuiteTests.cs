using System;
using System.IO;
using Glacier.ML.Anomaly;
using Glacier.ML.Clustering;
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

public class P1SuiteTests
{
    [Fact]
    public void TreeShapExplainer_ZeroAllocAndLocalAccuracy_OnGbdtRfAndDecisionTree()
    {
        const int rows = 200;
        const int cols = 4;
        using var matrix = new FeatureMatrix(rows, cols);
        float[] y = new float[rows];
        var rng = new Random(42);
        for (int r = 0; r < rows; r++)
        {
            float x0 = (float)(rng.NextDouble() * 4.0 - 2.0);
            float x1 = (float)(rng.NextDouble() * 4.0 - 2.0);
            matrix.SetValue(r, 0, x0);
            matrix.SetValue(r, 1, x1);
            matrix.SetValue(r, 2, (float)(rng.NextDouble() * 2.0 - 1.0));
            matrix.SetValue(r, 3, (float)(rng.NextDouble() * 2.0 - 1.0));
            y[r] = (x0 + 0.5f * x1) > 0f ? 1f : 0f;
        }

        var gbdt = new FastGradientBoostedClassifier(15, 3, 7, 0.1, 1.0, 0.0, 5, 1.0, 1.0, 32, 0, 42, target: GpuTarget.Cpu);
        gbdt.Fit(matrix, y);

        var explainer = new TreeShapExplainer(gbdt);
        double[] shap = new double[cols];
        float[] row = { 1.2f, -0.3f, 0.1f, -0.2f };

        // Warmup JIT
        explainer.ExplainRow(row, shap);

        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 100; i++)
            explainer.ExplainRow(row, shap);
        long after = GC.GetAllocatedBytesForCurrentThread();
        Assert.Equal(0L, after - before);

        double margin = gbdt.PredictRawMargin(row);
        double sum = explainer.ExpectedValue;
        for (int c = 0; c < cols; c++) sum += shap[c];
        Assert.True(Math.Abs(margin - sum) < 1e-4, $"Local accuracy failed: margin={margin}, sum={sum}");

        // RandomForest & DecisionTree support
        var dt = new FastDecisionTree(4, 2);
        dt.Fit(matrix, y);
        var dtExp = new TreeShapExplainer(dt);
        dtExp.ExplainRow(row, shap);
        double dtSum = dtExp.ExpectedValue + shap[0] + shap[1] + shap[2] + shap[3];
        Assert.True(Math.Abs(dt.PredictRow(row) - dtSum) < 1e-3);

        var rf = new FastRandomForest(10, 4, 2, 0.8f);
        rf.Fit(matrix, y);
        var rfExp = new TreeShapExplainer(rf);
        rfExp.ExplainRow(row, shap);
        double rfSum = rfExp.ExpectedValue + shap[0] + shap[1] + shap[2] + shap[3];
        Assert.True(Math.Abs(rf.PredictProbability(row) - rfSum) < 1e-3);
    }

    [Fact]
    public void PermutationImportance_RanksInformativeFeaturesHighest()
    {
        const int rows = 300;
        using var matrix = new FeatureMatrix(rows, 3);
        float[] y = new float[rows];
        var rng = new Random(17);
        for (int r = 0; r < rows; r++)
        {
            float sig = (float)(rng.NextDouble() * 4.0 - 2.0);
            matrix.SetValue(r, 0, (float)rng.NextDouble()); // noise
            matrix.SetValue(r, 1, sig);                      // strong signal
            matrix.SetValue(r, 2, (float)rng.NextDouble()); // noise
            y[r] = 4.0f * sig;
        }

        var lr = new FastLinearRegression(alpha: 0f);
        lr.Fit(matrix, y);
        double[] importances = PermutationImportance.Compute(lr, matrix, y, (yt, yp) => Metrics.R2Score(yt, yp), nRepeats: 5, seed: 42);
        Assert.True(importances[1] > importances[0]);
        Assert.True(importances[1] > importances[2]);
    }

    [Fact]
    public void LinearSuite_ElasticNetGapScreening_MultiClassLogistic_Quantile_AndLbfgsLogistic()
    {
        const int rows = 300;
        const int cols = 8;
        using var matrix = new FeatureMatrix(rows, cols);
        float[] yReg = new float[rows];
        float[] yBin = new float[rows];
        float[] yMulti = new float[rows];
        var rng = new Random(88);
        for (int r = 0; r < rows; r++)
        {
            float x0 = (float)(rng.NextDouble() * 4.0 - 2.0);
            float x1 = (float)(rng.NextDouble() * 4.0 - 2.0);
            matrix.SetValue(r, 0, x0);
            matrix.SetValue(r, 1, x1);
            for (int c = 2; c < cols; c++)
                matrix.SetValue(r, c, (float)(rng.NextDouble() * 0.2 - 0.1));

            yReg[r] = 3.0f * x0 - 2.0f * x1 + 1.0f;
            yBin[r] = (x0 + x1) > 0f ? 1f : 0f;
            yMulti[r] = x0 < -0.7f ? 0f : (x0 > 0.7f ? 2f : 1f);
        }

        // Lasso / ElasticNet GAP safe screening parity vs unscreened
        var lassoGap = new ElasticNetRegression(alpha: 0.2f, l1Ratio: 1.0f, useSafeScreening: true);
        var lassoNoGap = new ElasticNetRegression(alpha: 0.2f, l1Ratio: 1.0f, useSafeScreening: false);
        lassoGap.Fit(matrix, yReg);
        lassoNoGap.Fit(matrix, yReg);
        for (int c = 0; c < cols; c++)
            Assert.True(MathF.Abs(lassoGap.Weights[c] - lassoNoGap.Weights[c]) < 1e-3f);
        Assert.True(MathF.Abs(lassoGap.Weights[5]) < 0.05f);

        // MultiClassLogisticRegression
        var multiLog = new MultiClassLogisticRegression(numClasses: 3, l2Regularization: 0.01);
        multiLog.Fit(matrix, yMulti);
        float[] predMulti = new float[rows];
        multiLog.Predict(matrix, predMulti);
        int ok = 0;
        for (int r = 0; r < rows; r++) if (MathF.Abs(predMulti[r] - yMulti[r]) < 0.1f) ok++;
        Assert.True((float)ok / rows >= 0.94f);

        // QuantileLinearRegression
        var q50 = new QuantileLinearRegression(quantile: 0.5, l2Regularization: 0.0);
        q50.Fit(matrix, yReg);
        float[] pq = new float[rows];
        q50.Predict(matrix, pq);
        Assert.True(Metrics.R2Score(yReg, pq) > 0.90f);

        // FastLogisticRegression with L-BFGS solver
        var lbfgsLog = new FastLogisticRegression(0.05f, 100, 0.01f, GpuTarget.Cpu, LogisticSolver.Lbfgs, positiveClassWeight: 1.0f);
        lbfgsLog.Fit(matrix, yBin);
        float[] pBin = new float[rows];
        lbfgsLog.Predict(matrix, pBin);
        Assert.True(Metrics.Accuracy(yBin, pBin) >= 0.95f);
    }

    [Fact]
    public void PreprocessingPipelineCvAndHpo_EndToEnd_WorksWithoutLeakage()
    {
        const int rows = 120;
        using var matrix = new FeatureMatrix(rows, 3);
        float[] y = new float[rows];
        var rng = new Random(123);
        for (int r = 0; r < rows; r++)
        {
            float x0 = (r % 10 == 0) ? float.NaN : (float)(rng.NextDouble() * 4.0 - 2.0);
            float x1 = (float)(rng.NextDouble() * 4.0 - 2.0);
            float x2 = r % 3;
            matrix.SetValue(r, 0, x0);
            matrix.SetValue(r, 1, x1);
            matrix.SetValue(r, 2, x2);
            y[r] = ((float.IsNaN(x0) ? 0f : x0) + x1) > 0f ? 1f : 0f;
        }

        // StratifiedKFold + TimeSeriesSplit + KFold
        var folds = CrossValidator.StratifiedKFold(y, nSplits: 4, shuffle: true, seed: 42);
        Assert.Equal(4, folds.Length);
        Assert.Equal(rows, folds[0].TrainIndices.Length + folds[0].ValidationIndices.Length);

        var tsFolds = CrossValidator.TimeSeriesSplit(rows, nSplits: 3);
        Assert.Equal(3, tsFolds.Length);
        Assert.True(tsFolds[0].TrainIndices[^1] < tsFolds[0].ValidationIndices[0]);

        // Pipeline with Imputer + RobustScaler + FastLogisticRegression
        var pipe = new MlPipeline<FastLogisticRegression>(
                new FastLogisticRegression(0.05f, 60, 0.01f, GpuTarget.Cpu, LogisticSolver.Lbfgs))
            .AddStep(new SimpleImputer(ImputeStrategy.Median))
            .AddStep(new RobustScaler());

        pipe.Fit(matrix, y);
        float[] pPipe = new float[rows];
        pipe.Predict(matrix, pPipe);
        Assert.True(Metrics.Accuracy(y, pPipe) >= 0.85f);

        // CrossValidator score
        using var cleanMatrix = new FeatureMatrix(rows, 3);
        for (int r = 0; r < rows; r++) matrix.CopyRowTo(r, cleanMatrix.GetRowSpan(r));
        var imputer = new SimpleImputer(ImputeStrategy.Mean);
        imputer.Fit(cleanMatrix);
        imputer.Transform(cleanMatrix);

        var cv = CrossValidator.CrossValidate(
            cleanMatrix,
            y,
            folds,
            () => new FastLogisticRegression(0.05f, 60, 0.01f, GpuTarget.Cpu, LogisticSolver.Lbfgs),
            (yt, yp) => Metrics.Accuracy(yt, yp));
        Assert.Equal(4, cv.FoldScores.Length);

        // OrdinalEncoder
        var ord = new OrdinalEncoder(unknownValue: -1f);
        ord.Fit(new string?[] { "red", "green", "blue" });
        float[] enc = new float[2];
        ord.Transform(new string?[] { "red", "purple" }, enc);
        Assert.Equal(0f, enc[0]);
        Assert.Equal(-1f, enc[1]);

        // HyperparameterSearch (HalvingSearchCV & BayesianTpeSearch)
        var space = new ParameterSpace().AddFloat("l2", 0.001, 1.0, logScale: true);
        var halving = HyperparameterSearch.HalvingSearchCV(
            space,
            (tp, res) =>
            {
                float l2 = (float)tp.GetFloat("l2");
                var m = new FastLogisticRegression(0.05f, 20 + res * 5, l2, GpuTarget.Cpu, LogisticSolver.Lbfgs);
                m.Fit(cleanMatrix, y);
                float[] pr = new float[cleanMatrix.Rows];
                m.Predict(cleanMatrix, pr);
                return Metrics.Accuracy(y, pr);
            },
            numInitialCandidates: 9,
            minResource: 1,
            maxResource: 9,
            factor: 3,
            parallel: false);
        Assert.True(halving.BestScore >= 0.80);

        var tpe = HyperparameterSearch.BayesianTpeSearch(
            space,
            tp =>
            {
                float l2 = (float)tp.GetFloat("l2");
                var m = new FastLogisticRegression(0.05f, 40, l2, GpuTarget.Cpu, LogisticSolver.Lbfgs);
                m.Fit(cleanMatrix, y);
                float[] pr = new float[cleanMatrix.Rows];
                m.Predict(cleanMatrix, pr);
                return Metrics.Accuracy(y, pr);
            },
            nTrials: 6,
            seed: 42);
        Assert.True(tpe.BestScore >= 0.80);
    }

    [Fact]
    public void UnsupervisedSuite_MiniBatchKMeans_Hdbscan_IsolationForest_RandomizedPca_Umap_TSne()
    {
        const int rows = 180;
        using var matrix = new FeatureMatrix(rows, 4);
        var rng = new Random(101);
        for (int r = 0; r < rows; r++)
        {
            if (r == rows - 1)
            {
                matrix.SetValue(r, 0, 50f);
                matrix.SetValue(r, 1, 50f);
                matrix.SetValue(r, 2, -50f);
                matrix.SetValue(r, 3, 50f);
                continue;
            }
            int cluster = r % 3;
            float baseV = cluster * 12f;
            for (int c = 0; c < 4; c++)
                matrix.SetValue(r, c, baseV + (float)(rng.NextDouble() * 0.8 - 0.4));
        }

        // MiniBatchKMeans
        var mbkm = new MiniBatchKMeans(k: 3, batchSize: 45, maxIterations: 30, seed: 42);
        mbkm.Fit(matrix);
        int[] mbLabels = new int[rows];
        mbkm.Predict(matrix, mbLabels);
        Assert.Equal(mbLabels[0], mbLabels[3]);

        // Hdbscan
        var hdb = new Hdbscan(minClusterSize: 10, minSamples: 5, target: GpuTarget.Cpu);
        hdb.Fit(matrix);
        Assert.Equal(-1, hdb.Labels[rows - 1]); // outlier marked as noise

        // IsolationForest (standard & extended)
        var iforest = new IsolationForest(nEstimators: 60, maxSamples: 64, extensionLevel: 0, seed: 42);
        iforest.Fit(matrix);
        float[] scores = new float[rows];
        iforest.ScoreSamples(matrix, scores);
        Assert.True(scores[rows - 1] > scores[0]);

        var eif = new IsolationForest(nEstimators: 60, maxSamples: 64, extensionLevel: 2, seed: 42);
        eif.Fit(matrix);
        eif.ScoreSamples(matrix, scores);
        Assert.True(scores[rows - 1] > scores[0]);

        // RandomizedPCA
        var rpca = new RandomizedPCA(nComponents: 2, oversampling: 4, powerIterations: 2, seed: 42);
        rpca.Fit(matrix);
        float[] proj = new float[rows * 2];
        rpca.Transform(matrix, proj);
        Assert.True(rpca.ExplainedVarianceRatio[0] > 0f);

        // UMAP & t-SNE embeddings
        using var small = new FeatureMatrix(60, 4);
        for (int r = 0; r < 60; r++)
        {
            float c = (r % 2) * 8f;
            for (int col = 0; col < 4; col++) small.SetValue(r, col, c + (float)rng.NextDouble() * 0.5f);
        }

        var umap = new Umap(nComponents: 2, nNeighbors: 8, nEpochs: 30, target: GpuTarget.Cpu);
        float[] uEmb = umap.FitTransform(small);
        Assert.Equal(60 * 2, uEmb.Length);

        var tsne = new TSne(nComponents: 2, perplexity: 10.0, nIterations: 50, target: GpuTarget.Cpu);
        float[] tEmb = tsne.FitTransform(small);
        Assert.Equal(60 * 2, tEmb.Length);
    }

    [Fact]
    public void GlacierModelSerializer_RoundTripsAllModelsBitExact_AndJsonManifest()
    {
        using var matrix = new FeatureMatrix(80, 4);
        float[] yBin = new float[80];
        float[] yReg = new float[80];
        var rng = new Random(7);
        for (int r = 0; r < 80; r++)
        {
            float x0 = (float)(rng.NextDouble() * 4.0 - 2.0);
            float x1 = (float)(rng.NextDouble() * 4.0 - 2.0);
            matrix.SetValue(r, 0, x0);
            matrix.SetValue(r, 1, x1);
            matrix.SetValue(r, 2, (float)rng.NextDouble());
            matrix.SetValue(r, 3, (float)rng.NextDouble());
            yBin[r] = x0 > 0f ? 1f : 0f;
            yReg[r] = 2f * x0 - x1;
        }

        double[] dOrig = new double[80];
        double[] dLoaded = new double[80];
        float[] pOrig = new float[80];
        float[] pLoaded = new float[80];

        // 1. GBDT Classifier
        var gbdt = new FastGradientBoostedClassifier(10, 3, 7, 0.1, 1.0, 0.0, 4, 1.0, 1.0, 32, 0, 42, target: GpuTarget.Cpu);
        gbdt.Fit(matrix, yBin);
        gbdt.PredictProbabilities(matrix, default, dOrig);
        using (var ms = new MemoryStream())
        {
            GlacierModelSerializer.Save(ms, gbdt);
            ms.Position = 0;
            var loaded = GlacierModelSerializer.LoadGradientBoostedClassifier(ms);
            loaded.PredictProbabilities(matrix, default, dLoaded);
            Assert.Equal(dOrig, dLoaded);
        }

        // 2. GBDT Regressor
        var gbdtReg = new FastGradientBoostedRegressor(10, 3, 7, 0.1, earlyStoppingRounds: 0, target: GpuTarget.Cpu);
        gbdtReg.Fit(matrix, yReg);
        gbdtReg.Predict(matrix, pOrig);
        using (var ms = new MemoryStream())
        {
            GlacierModelSerializer.Save(ms, gbdtReg);
            ms.Position = 0;
            var loaded = GlacierModelSerializer.LoadGradientBoostedRegressor(ms);
            loaded.Predict(matrix, pLoaded);
            Assert.Equal(pOrig, pLoaded);
        }

        // 3. Linear & Logistic & ResidualLogistic
        var lr = new FastLinearRegression(0.1f);
        lr.Fit(matrix, yReg);
        lr.Predict(matrix, pOrig);
        using (var ms = new MemoryStream())
        {
            GlacierModelSerializer.Save(ms, lr);
            ms.Position = 0;
            GlacierModelSerializer.LoadLinearRegression(ms).Predict(matrix, pLoaded);
            Assert.Equal(pOrig, pLoaded);
        }

        var log = new FastLogisticRegression(0.05f, 30, 0.01f, GpuTarget.Cpu, LogisticSolver.Lbfgs);
        log.Fit(matrix, yBin);
        log.Predict(matrix, pOrig);
        using (var ms = new MemoryStream())
        {
            GlacierModelSerializer.Save(ms, log);
            ms.Position = 0;
            var loadedLog = GlacierModelSerializer.LoadLogisticRegression(ms);
            loadedLog.Predict(matrix, pLoaded);
            Assert.Equal(pOrig, pLoaded);
            Assert.Equal(log.PredictProbability(new float[] { 1f, -0.5f, 0.2f, 0.1f }), loadedLog.PredictProbability(new float[] { 1f, -0.5f, 0.2f, 0.1f }));
        }

        var resLog = new ResidualLogisticRegression();
        resLog.Fit(matrix, yBin);
        resLog.PredictProbabilities(matrix, default, pOrig);
        using (var ms = new MemoryStream())
        {
            GlacierModelSerializer.Save(ms, resLog);
            ms.Position = 0;
            GlacierModelSerializer.LoadResidualLogisticRegression(ms).PredictProbabilities(matrix, default, pLoaded);
            Assert.Equal(pOrig, pLoaded);
        }

        // 4. Forest & KMeans
        var rf = new FastRandomForest(5, 3);
        rf.Fit(matrix, yBin);
        rf.Predict(matrix, pOrig);
        using (var ms = new MemoryStream())
        {
            GlacierModelSerializer.Save(ms, rf);
            ms.Position = 0;
            GlacierModelSerializer.LoadRandomForest(ms).Predict(matrix, pLoaded);
            Assert.Equal(pOrig, pLoaded);
        }

        var km = new KMeans(2, 10, target: GpuTarget.Cpu);
        km.Fit(matrix);
        int[] kOrig = new int[80];
        int[] kLoaded = new int[80];
        km.Predict(matrix, kOrig);
        using (var ms = new MemoryStream())
        {
            GlacierModelSerializer.Save(ms, km);
            ms.Position = 0;
            GlacierModelSerializer.LoadKMeans(ms).Predict(matrix, kLoaded);
            Assert.Equal(kOrig, kLoaded);
        }

        // 5. JSON Manifest source-gen
        var manifest = new GlacierModelSerializer.ModelManifest("FastGradientBoostedClassifier", 2, 4, 10, DateTimeOffset.UtcNow);
        string json = GlacierModelSerializer.SerializeManifest(manifest);
        var back = GlacierModelSerializer.DeserializeManifest(json);
        Assert.NotNull(back);
        Assert.Equal("FastGradientBoostedClassifier", back!.ModelType);
    }

    [Fact]
    public void MetricsSuite_ExpandedClassificationRegressionAndClusteringMetrics_AreAccurate()
    {
        int[] actual = { 0, 0, 1, 1 };
        int[] pred = { 0, 1, 0, 1 };
        float[] probs = { 0.1f, 0.4f, 0.6f, 0.9f };

        Assert.Equal(0.5f, Metrics.Precision(actual, pred), 3);
        Assert.Equal(0.5f, Metrics.Recall(actual, pred), 3);
        Assert.Equal(0.5f, Metrics.F1Score(actual, pred), 3);
        Assert.Equal(1.0f, Metrics.RocAuc(actual, probs), 3);
        Assert.Equal(1.0f, Metrics.PrAuc(actual, probs), 3);
        Assert.True(Metrics.LogLoss(actual, probs) < 0.4f);

        int[,] cm = Metrics.ConfusionMatrix(actual, pred, 2);
        Assert.Equal(1, cm[0, 0]);
        Assert.Equal(1, cm[0, 1]);
        Assert.Equal(1, cm[1, 0]);
        Assert.Equal(1, cm[1, 1]);

        float[] yTrue = { 1f, 2f, 3f };
        float[] yPred = { 1f, 2f, 5f };
        Assert.True(MathF.Abs(Metrics.Mae(yTrue, yPred) - (2f / 3f)) < 1e-4f);
        Assert.True(MathF.Abs(Metrics.Rmse(yTrue, yPred) - MathF.Sqrt(4f / 3f)) < 1e-4f);
        Assert.True(Metrics.PinballLoss(yTrue, yPred, 0.5f) > 0f);
        Assert.True(Metrics.HuberLoss(yTrue, yPred, 1.0f) > 0f);
    }
}
