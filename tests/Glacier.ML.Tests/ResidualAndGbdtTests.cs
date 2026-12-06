using System;
using Glacier.ML.Core;
using Glacier.ML.Linear;
using Glacier.ML.Trees;
using Xunit;

namespace Glacier.ML.Tests;

public class ResidualAndGbdtTests
{
    [Fact]
    public void ResidualLogisticRegression_RecoversWeightsWithBaseLogitOffset()
    {
        const int n = 1500;
        const int d = 4;
        var rng = new Random(42);

        float[] rawX = new float[n * d];
        float[] y = new float[n];
        float[] baseLogits = new float[n];
        double[] trueW = [1.2, -0.8, 0.5, 0.0];
        const double trueBias = 0.35;

        for (int i = 0; i < n; i++)
        {
            double bLogit = (rng.NextDouble() - 0.5) * 1.4;
            baseLogits[i] = (float)bLogit;
            double z = bLogit + trueBias;
            for (int c = 0; c < d; c++)
            {
                double val = (rng.NextDouble() * 2.0 - 1.0) * (c + 1);
                rawX[i * d + c] = (float)val;
                z += trueW[c] * (val / ((c + 1) * 0.57735));
            }
            double p = 1.0 / (1.0 + Math.Exp(-z));
            y[i] = rng.NextDouble() < p ? 1.0f : 0.0f;
        }

        using var fm = new FeatureMatrix(rawX, n, d);
        var model = new ResidualLogisticRegression(l2Regularization: 5.0, maxIterations: 300);
        model.Fit(fm, y, baseLogits);

        Assert.True(model.Converged);
        Assert.True(model.Weights[0] > 0.6);
        Assert.True(model.Weights[1] < -0.4);
        Assert.True(model.Weights[2] > 0.2);
        Assert.True(Math.Abs(model.Weights[3]) < 0.25);

        float[] preds = new float[n];
        model.PredictProbabilities(fm, baseLogits, preds);
        double[] rowBuf = new double[d];
        for (int i = 0; i < 16; i++)
        {
            for (int c = 0; c < d; c++) rowBuf[c] = rawX[i * d + c];
            double pSingle = model.PredictProbability(rowBuf, baseLogits[i]);
            Assert.True(Math.Abs(pSingle - preds[i]) < 1e-5);
        }
    }

    [Fact]
    public void ResidualLogisticRegression_HandlesSingleClassGracefully()
    {
        using var fm = new FeatureMatrix([1f, 2f, 3f, 4f, 5f, 6f], 3, 2);
        float[] y = [1f, 1f, 1f];
        var model = new ResidualLogisticRegression();
        model.Fit(fm, y);

        Assert.Equal(0.0, model.Bias);
        Assert.All(model.Weights, w => Assert.Equal(0.0, w));
    }

    [Fact]
    public void FastGradientBoostedClassifier_LearnsNonLinearResidualAndMatchesSingleRowInference()
    {
        const int n = 2000;
        const int d = 4;
        var rng = new Random(7);

        float[] rawX = new float[n * d];
        float[] y = new float[n];
        float[] initScores = new float[n];

        for (int i = 0; i < n; i++)
        {
            double x0 = rng.NextDouble() * 2.0 - 1.0;
            double x1 = rng.NextDouble() * 2.0 - 1.0;
            double x2 = rng.NextDouble() * 2.0 - 1.0; // pure noise
            double x3 = rng.NextDouble() * 2.0 - 1.0; // pure noise
            rawX[i * d + 0] = (float)x0;
            rawX[i * d + 1] = (float)x1;
            rawX[i * d + 2] = (float)x2;
            rawX[i * d + 3] = (float)x3;

            double init = 0.2 * (x0 + x1);
            initScores[i] = (float)init;
            // Strong XOR-style nonlinear interaction residual
            double nonlinear = (x0 * x1 > 0.0) ? 1.4 : -1.4;
            double p = 1.0 / (1.0 + Math.Exp(-(init + nonlinear)));
            y[i] = rng.NextDouble() < p ? 1.0f : 0.0f;
        }

        int[] trIdx = new int[1500];
        int[] vaIdx = new int[500];
        for (int i = 0; i < 1500; i++) trIdx[i] = i;
        for (int i = 0; i < 500; i++) vaIdx[i] = 1500 + i;

        using var fm = new FeatureMatrix(rawX, n, d);
        var gbdt = new FastGradientBoostedClassifier(
            nEstimators: 40,
            maxDepth: 3,
            numLeaves: 7,
            learningRate: 0.08,
            regLambda: 5.0,
            regAlpha: 0.5,
            minChildSamples: 15,
            subsample: 0.85,
            colsampleByTree: 1.0,
            earlyStoppingRounds: 8,
            seed: 42);

        gbdt.Fit(fm, y, initScores, trIdx, vaIdx);

        Assert.True(gbdt.Trees.Count >= 5);
        Assert.Equal(gbdt.BestIteration, gbdt.Trees.Count);
        // Features 0 and 1 must dominate noise features 2 and 3
        Assert.True(gbdt.FeatureImportances[0] + gbdt.FeatureImportances[1] > 4.0 * (gbdt.FeatureImportances[2] + gbdt.FeatureImportances[3]));

        double[] margins = new double[n];
        gbdt.PredictRawMargins(fm, margins);

        double baseValLoss = 0.0;
        double modelValLoss = 0.0;
        double[] rowBuf = new double[d];
        for (int k = 0; k < vaIdx.Length; k++)
        {
            int r = vaIdx[k];
            double zBase = initScores[r];
            double zModel = zBase + margins[r];
            baseValLoss += Math.Max(zBase, 0.0) - zBase * y[r] + Math.Log(1.0 + Math.Exp(-Math.Abs(zBase)));
            modelValLoss += Math.Max(zModel, 0.0) - zModel * y[r] + Math.Log(1.0 + Math.Exp(-Math.Abs(zModel)));

            for (int c = 0; c < d; c++) rowBuf[c] = rawX[r * d + c];
            double singleMargin = gbdt.PredictRawMargin(rowBuf);
            Assert.True(Math.Abs(singleMargin - margins[r]) < 1e-6);
        }

        Assert.True(modelValLoss / vaIdx.Length < baseValLoss / vaIdx.Length - 0.10);
    }
}
