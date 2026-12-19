using System;
using Glacier.ML.Anomaly;
using Glacier.ML.Clustering;
using Glacier.ML.Compute;
using Glacier.ML.Core;
using Glacier.ML.Explainability;
using Glacier.ML.Manifold;
using Glacier.ML.Trees;
using Xunit;

namespace Glacier.ML.Tests;

[CollectionDefinition("GpuHardwareSequential", DisableParallelization = true)]
public sealed class GpuHardwareSequentialCollection;

[Collection("GpuHardwareSequential")]
[Trait("Hardware", "Gpu")]
public class GpuHardwareAndHonestyTests
{
    private static bool IsTargetAvailable(GpuTarget target) => target switch
    {
        GpuTarget.Nvidia => GpuMlAccelerator.IsNvidiaAvailable,
        GpuTarget.Amd => GpuMlAccelerator.IsAmdAvailable,
        GpuTarget.DualGpu => GpuMlAccelerator.IsNvidiaAvailable && GpuMlAccelerator.IsAmdAvailable,
        _ => true
    };

    [Fact]
    public void HardwareBackends_ReportTrueLocalAvailability()
    {
        if (GpuMlAccelerator.IsNvidiaAvailable)
            Assert.NotEqual("Unavailable", GpuMlAccelerator.NvidiaDeviceName);
        else
            Assert.Equal("Unavailable", GpuMlAccelerator.NvidiaDeviceName);

        if (GpuMlAccelerator.IsAmdAvailable)
            Assert.NotEqual("Unavailable", GpuMlAccelerator.AmdDeviceName);
        else
            Assert.Equal("Unavailable", GpuMlAccelerator.AmdDeviceName);
    }

    [Theory]
    [InlineData(GpuTarget.Nvidia)]
    [InlineData(GpuTarget.Amd)]
    [InlineData(GpuTarget.DualGpu)]
    public void VectorOps_GpuBackends_MatchCpuReference(GpuTarget target)
    {
        if (!IsTargetAvailable(target)) return;
        const int n = 8192;
        float[] a = new float[n];
        float[] b = new float[n];
        float[] dstAdd = new float[n];
        float[] dstFma = new float[n];
        for (int i = 0; i < n; i++)
        {
            a[i] = (i % 17) * 0.25f - 2.0f;
            b[i] = (i % 13) * 0.5f + 1.0f;
            dstFma[i] = 3.0f;
        }

        GpuMlAccelerator.VectorAdd(a, b, dstAdd, target);
        GpuMlAccelerator.VectorFma(a, b, dstFma, 2.5f, target);

        for (int i = 0; i < n; i++)
        {
            Assert.True(MathF.Abs((a[i] + b[i]) - dstAdd[i]) < 1e-4f, $"VectorAdd mismatch at {i} for {target}");
            float expectedFma = a[i] * 2.5f + b[i];
            Assert.True(MathF.Abs(expectedFma - dstFma[i]) < 1e-3f, $"VectorFma mismatch at {i} for {target}");
        }
    }

    [Theory]
    [InlineData(GpuTarget.Nvidia)]
    [InlineData(GpuTarget.Amd)]
    [InlineData(GpuTarget.DualGpu)]
    public void KMeans_DeviceResidentGpuTargets_MatchCpuConvergenceAndInertia(GpuTarget target)
    {
        if (!IsTargetAvailable(target)) return;
        const int rows = 1500;
        const int cols = 8;
        const int k = 4;

        using var matrix = new FeatureMatrix(rows, cols);
        var rng = new Random(123);
        for (int r = 0; r < rows; r++)
        {
            int cIdx = r % k;
            for (int c = 0; c < cols; c++)
                matrix.SetValue(r, c, cIdx * 25.0f + (float)(rng.NextDouble() * 3.0));
        }

        var cpuModel = new KMeans(k: k, maxIterations: 30, tolerance: 1e-4f, target: GpuTarget.Cpu, seed: 42);
        cpuModel.Fit(matrix);

        var gpuModel = new KMeans(k: k, maxIterations: 30, tolerance: 1e-4f, target: target, seed: 42);
        gpuModel.Fit(matrix);

        double relErr = Math.Abs(cpuModel.Inertia - gpuModel.Inertia) / Math.Max(1.0, cpuModel.Inertia);
        Assert.True(relErr <= 1e-2, $"Inertia mismatch for {target}: CPU={cpuModel.Inertia}, GPU={gpuModel.Inertia}");

        int[] cpuPred = new int[rows];
        int[] gpuPred = new int[rows];
        cpuModel.Predict(matrix, cpuPred);
        gpuModel.Predict(matrix, gpuPred);
        Assert.Equal(cpuPred, gpuPred);
    }

    [Theory]
    [InlineData(GpuTarget.Nvidia)]
    [InlineData(GpuTarget.Amd)]
    [InlineData(GpuTarget.DualGpu)]
    public void GbdtAndTreeShap_GpuTargets_MatchCpuParity(GpuTarget target)
    {
        if (!IsTargetAvailable(target)) return;
        const int rows = 600;
        const int cols = 6;
        using var matrix = new FeatureMatrix(rows, cols);
        float[] y = new float[rows];
        var rng = new Random(99);
        for (int r = 0; r < rows; r++)
        {
            float x0 = (float)(rng.NextDouble() * 4.0 - 2.0);
            float x1 = (float)(rng.NextDouble() * 4.0 - 2.0);
            matrix.SetValue(r, 0, x0);
            matrix.SetValue(r, 1, x1);
            for (int c = 2; c < cols; c++)
                matrix.SetValue(r, c, (float)(rng.NextDouble() * 2.0 - 1.0));
            y[r] = (x0 + 0.8f * x1) > 0f ? 1f : 0f;
        }

        var cpuGbdt = new FastGradientBoostedClassifier(
            nEstimators: 20, maxDepth: 4, numLeaves: 12, learningRate: 0.1,
            regLambda: 2.0, regAlpha: 0.0, minChildSamples: 10,
            subsample: 1.0, colsampleByTree: 1.0, maxBins: 32, earlyStoppingRounds: 0,
            seed: 42, target: GpuTarget.Cpu);
        cpuGbdt.Fit(matrix, y);

        var gpuGbdt = new FastGradientBoostedClassifier(
            nEstimators: 20, maxDepth: 4, numLeaves: 12, learningRate: 0.1,
            regLambda: 2.0, regAlpha: 0.0, minChildSamples: 10,
            subsample: 1.0, colsampleByTree: 1.0, maxBins: 32, earlyStoppingRounds: 0,
            seed: 42, target: target);
        gpuGbdt.Fit(matrix, y);

        double[] pCpu = new double[rows];
        double[] pGpu = new double[rows];
        cpuGbdt.PredictProbabilities(matrix, default, pCpu);
        gpuGbdt.PredictProbabilities(matrix, default, pGpu);

        double maxDiff = 0.0;
        for (int i = 0; i < rows; i++)
            maxDiff = Math.Max(maxDiff, Math.Abs(pCpu[i] - pGpu[i]));
        Assert.True(maxDiff < 1e-2, $"GBDT GPU parity failed for {target}: maxDiff={maxDiff}");

        // GPU batch TreeSHAP parity vs CPU local accuracy
        var explainer = new TreeShapExplainer(gpuGbdt);
        double[] shapGpu = new double[rows * cols];
        explainer.Explain(matrix, shapGpu, target);

        float[] rowBuf = new float[cols];
        for (int r = 0; r < 20; r++)
        {
            matrix.CopyRowTo(r, rowBuf);
            double margin = gpuGbdt.PredictRawMargin(rowBuf);
            double sum = explainer.ExpectedValue;
            for (int c = 0; c < cols; c++) sum += shapGpu[r * cols + c];
            Assert.True(Math.Abs(margin - sum) < 1e-3, $"GPU TreeSHAP local accuracy mismatch at row {r} for {target}: {margin} vs {sum}");
        }
    }

    [Theory]
    [InlineData(GpuTarget.Nvidia)]
    [InlineData(GpuTarget.Amd)]
    public void NegativeHonesty_WhenExplicitGpuUnavailable_MustThrowNeverFallback(GpuTarget target)
    {
        using var matrix = new FeatureMatrix(64, 4);
        float[] y = new float[64];
        for (int r = 0; r < 64; r++)
        {
            for (int c = 0; c < 4; c++) matrix.SetValue(r, c, (r % 4) + c * 0.1f);
            y[r] = r % 2;
        }

        float[] vecA = new float[64];
        float[] vecB = new float[64];
        float[] vecOut = new float[64];

        try
        {
            if (target == GpuTarget.Nvidia) CudaMlBackend.Instance.SimulateUnavailable = true;
            else HipMlBackend.Instance.SimulateUnavailable = true;

            Assert.ThrowsAny<Exception>(() => GpuMlAccelerator.VectorAdd(vecA, vecB, vecOut, target));
            Assert.ThrowsAny<Exception>(() => new KMeans(2, target: target).Fit(matrix));
            Assert.ThrowsAny<Exception>(() =>
                new FastGradientBoostedClassifier(5, 3, 7, 0.1, 1.0, 0.0, 5, 1.0, 1.0, 16, 0, 42, target: target).Fit(matrix, y));
            Assert.ThrowsAny<Exception>(() => new Hdbscan(minClusterSize: 5, target: target).Fit(matrix));
            Assert.ThrowsAny<Exception>(() => new Umap(nNeighbors: 5, nEpochs: 10, target: target).FitTransform(matrix));
        }
        finally
        {
            CudaMlBackend.Instance.SimulateUnavailable = false;
            HipMlBackend.Instance.SimulateUnavailable = false;
        }
    }

    [Fact]
    public void NegativeHonesty_DualGpuWithSingleGpuDisabled_MustThrowNeverFallback()
    {
        if (!GpuMlAccelerator.IsNvidiaAvailable && !GpuMlAccelerator.IsAmdAvailable) return;
        float[] a = new float[128];
        float[] b = new float[128];
        float[] c = new float[128];

        try
        {
            HipMlBackend.Instance.SimulateUnavailable = true;
            Assert.ThrowsAny<NotSupportedException>(() => GpuMlAccelerator.VectorAdd(a, b, c, GpuTarget.DualGpu));
        }
        finally
        {
            HipMlBackend.Instance.SimulateUnavailable = false;
        }

        try
        {
            CudaMlBackend.Instance.SimulateUnavailable = true;
            Assert.ThrowsAny<NotSupportedException>(() => GpuMlAccelerator.VectorAdd(a, b, c, GpuTarget.DualGpu));
        }
        finally
        {
            CudaMlBackend.Instance.SimulateUnavailable = false;
        }
    }
}
