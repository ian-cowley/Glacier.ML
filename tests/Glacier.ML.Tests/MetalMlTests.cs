using System;
using System.Collections.Generic;
using Glacier.ML.Clustering;
using Glacier.ML.Compute;
using Glacier.ML.Core;
using Glacier.ML.Decomposition;
using Glacier.ML.Explainability;
using Glacier.ML.Linear;
using Glacier.ML.Trees;
using Xunit;
using Xunit.Abstractions;

namespace Glacier.ML.Tests;

[Collection("GpuHardwareSequential")]
public class MetalMlTests
{
    private readonly ITestOutputHelper _output;

    public MetalMlTests(ITestOutputHelper output)
    {
        _output = output;
    }

    [Fact]
    public void NonAppleIsolation_AndCpuOnlyTargetValidation()
    {
        if (!OperatingSystem.IsMacOS())
        {
            Assert.False(MetalMlBackend.Instance.IsAvailable);
            Assert.False(GpuMlAccelerator.IsMetalAvailable);
            Assert.Equal("Unavailable", GpuMlAccelerator.MetalDeviceName);

            float[] a = new float[64];
            float[] b = new float[64];
            float[] c = new float[64];
            Assert.Throws<PlatformNotSupportedException>(() => GpuMlAccelerator.VectorAdd(a, b, c, GpuTarget.Metal));
            Assert.Throws<PlatformNotSupportedException>(() => GpuMlAccelerator.VectorFma(a, b, c, 2.0f, GpuTarget.Metal));
            Assert.Throws<PlatformNotSupportedException>(() => GpuMlAccelerator.AssignClustersGpu(a, b, new int[16], 16, 4, 4, GpuTarget.Metal));
        }
        else
        {
            Assert.False(GpuMlAccelerator.IsNvidiaAvailable);
            Assert.False(GpuMlAccelerator.IsAmdAvailable);
            Assert.True(GpuMlAccelerator.IsMetalAvailable);
            Assert.NotEqual("Unavailable", GpuMlAccelerator.MetalDeviceName);
            _output.WriteLine($"[METAL] Device={GpuMlAccelerator.MetalDeviceName}, WarpSize={MetalMlBackend.Instance.WarpSize}, Cores={MetalMlBackend.Instance.MultiprocessorCount}");
        }

        // CPU-only ops must consistently reject GpuTarget.Metal on all OSes
        using var mat = new FeatureMatrix(4, 2);
        Assert.Throws<NotSupportedException>(() => GpuMlAccelerator.ComputeGramMatrix(mat, new float[4], GpuTarget.Metal));
        Assert.Throws<NotSupportedException>(() => GpuMlAccelerator.ProjectFeatures(mat, new float[4], new float[8], 2, GpuTarget.Metal));
        Assert.Throws<NotSupportedException>(() => new FastPCA(1, GpuTarget.Metal).Fit(mat));
        Assert.Throws<NotSupportedException>(() => new FastLinearRegression(target: GpuTarget.Metal).Fit(mat, new float[4]));
        Assert.Throws<NotSupportedException>(() => new FastLogisticRegression(target: GpuTarget.Metal).Fit(mat, new float[4]));
    }

    [Fact]
    public void NegativeHonesty_WhenMetalSimulatedUnavailable_ThrowsNeverFallsBack()
    {
        float[] a = new float[64];
        float[] b = new float[64];
        float[] c = new float[64];
        try
        {
            MetalMlBackend.Instance.SimulateUnavailable = true;
            Assert.False(GpuMlAccelerator.IsMetalAvailable);
            Assert.ThrowsAny<Exception>(() => GpuMlAccelerator.VectorAdd(a, b, c, GpuTarget.Metal));
            Assert.ThrowsAny<Exception>(() => GpuMlAccelerator.VectorFma(a, b, c, 1.5f, GpuTarget.Metal));
        }
        finally
        {
            MetalMlBackend.Instance.SimulateUnavailable = false;
        }
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void MetalHardware_AllSevenMslKernels_MatchCpuParity()
    {
        if (!OperatingSystem.IsMacOS()) return;

        Assert.True(GpuMlAccelerator.IsMetalAvailable, "Metal must be available on Apple Silicon macOS.");
        Assert.False(GpuMlAccelerator.IsNvidiaAvailable);
        Assert.False(GpuMlAccelerator.IsAmdAvailable);
        Assert.Equal(32, MetalMlBackend.Instance.WarpSize);

        var rng = new Random(20261221);

        // 1. vector_add_fp32 & 2. vector_fma_fp32
        {
            const int n = 65537; // non-multiple of 256 to test tail handling
            float[] a = new float[n];
            float[] b = new float[n];
            float[] refAdd = new float[n];
            float[] refFma = new float[n];
            float[] gpuAdd = new float[n];
            float[] gpuFma = new float[n];
            const float scalar = -2.375f;

            for (int i = 0; i < n; i++)
            {
                a[i] = (float)(rng.NextDouble() * 20.0 - 10.0);
                b[i] = (float)(rng.NextDouble() * 20.0 - 10.0);
                refAdd[i] = a[i] + b[i];
                refFma[i] = MathF.FusedMultiplyAdd(a[i], scalar, b[i]);
            }

            GpuMlAccelerator.VectorAdd(a, b, gpuAdd, GpuTarget.Metal);
            GpuMlAccelerator.VectorFma(a, b, gpuFma, scalar, GpuTarget.Metal);

            AssertAndLogParity("vector_add_fp32", refAdd, gpuAdd, maxAllowedAbs: 1e-5);
            AssertAndLogParity("vector_fma_fp32", refFma, gpuFma, maxAllowedAbs: 1e-5);
        }

        // 3. kmeans_assign_fp32 & 4. kmeans_reduce_fp32
        {
            const int n = 4099;
            const int k = 12;
            const int d = 19; // non-multiple of 4 to test tail loop
            float[] samples = new float[n * d];
            float[] centroids = new float[k * d];
            for (int i = 0; i < samples.Length; i++) samples[i] = (float)(rng.NextDouble() * 10.0 - 5.0);
            for (int i = 0; i < centroids.Length; i++) centroids[i] = (float)(rng.NextDouble() * 10.0 - 5.0);

            int[] refAssign = new int[n];
            for (int r = 0; r < n; r++)
            {
                int bestC = 0;
                float bestD = float.MaxValue;
                for (int c = 0; c < k; c++)
                {
                    float dist = 0f;
                    for (int j = 0; j < d; j++)
                    {
                        float diff = samples[r * d + j] - centroids[c * d + j];
                        dist = MathF.FusedMultiplyAdd(diff, diff, dist);
                    }
                    if (dist < bestD)
                    {
                        bestD = dist;
                        bestC = c;
                    }
                }
                refAssign[r] = bestC;
            }

            float[] refSums = new float[k * d];
            int[] refCounts = new int[k];
            for (int r = 0; r < n; r++)
            {
                int c = refAssign[r];
                refCounts[c]++;
                for (int j = 0; j < d; j++) refSums[c * d + j] += samples[r * d + j];
            }

            int[] gpuAssign = new int[n];
            float[] gpuSums = new float[k * d];
            int[] gpuCounts = new int[k];
            using (var session = MetalMlBackend.Instance.CreateKMeansSession(samples, n, k, d))
            {
                session.Assign(centroids, gpuAssign);
                session.Reduce(gpuAssign, gpuSums, gpuCounts);
            }

            int mismatches = 0;
            float[] refAssignF = new float[n];
            float[] gpuAssignF = new float[n];
            for (int i = 0; i < n; i++)
            {
                if (refAssign[i] != gpuAssign[i]) mismatches++;
                refAssignF[i] = refAssign[i];
                gpuAssignF[i] = gpuAssign[i];
            }
            Assert.Equal(0, mismatches);
            AssertAndLogParity("kmeans_assign_fp32", refAssignF, gpuAssignF, maxAllowedAbs: 0.0);

            Assert.Equal(refCounts, gpuCounts);
            AssertAndLogParity("kmeans_reduce_fp32", refSums, gpuSums, maxAllowedAbs: 1e-2);
        }

        // 5. gbdt_hist_fp32
        {
            const int nRows = 5003;
            const int nFeat = 2;
            const int offset = 317;
            const int count = 4123;

            byte[][] trBins = new byte[nFeat][];
            for (int f = 0; f < nFeat; f++)
            {
                trBins[f] = new byte[nRows];
                for (int r = 0; r < nRows; r++) trBins[f][r] = (byte)rng.Next(0, 256);
            }

            float[] grad = new float[nRows];
            float[] hess = new float[nRows];
            int[] order = new int[nRows];
            for (int r = 0; r < nRows; r++)
            {
                grad[r] = (float)(rng.NextDouble() * 4.0 - 2.0);
                hess[r] = (float)(rng.NextDouble() * 2.0 + 0.01);
                order[r] = r;
            }
            // Fisher-Yates shuffle sampleOrder
            for (int i = nRows - 1; i > 0; i--)
            {
                int j = rng.Next(i + 1);
                (order[i], order[j]) = (order[j], order[i]);
            }

            float[] refG = new float[256];
            float[] refH = new float[256];
            int[] refC = new int[256];
            for (int i = 0; i < count; i++)
            {
                int row = order[offset + i];
                byte b = trBins[1][row];
                refG[b] += grad[row];
                refH[b] += hess[row];
                refC[b]++;
            }

            float[] gpuG = new float[256];
            float[] gpuH = new float[256];
            int[] gpuC = new int[256];
            using (var session = MetalMlBackend.Instance.CreateGbdtSession(trBins, nRows, nFeat))
            {
                session.UploadIterationState(grad, hess, order);
                session.BuildHistogram(1, offset, count, gpuG, gpuH, gpuC);
            }

            Assert.Equal(refC, gpuC);
            AssertAndLogParity("gbdt_hist_fp32(grad)", refG, gpuG, maxAllowedAbs: 1e-4);
            AssertAndLogParity("gbdt_hist_fp32(hess)", refH, gpuH, maxAllowedAbs: 1e-4);
        }

        // 6. knn_dist_sq_fp32 (non-multiple of 16 + non-zero queryOffset)
        {
            const int totalQueries = 55;
            const int queryOffset = 17;
            const int nQueries = 33;
            const int nCorpus = 47;
            const int d = 37;

            float[] queries = new float[totalQueries * d];
            float[] corpus = new float[nCorpus * d];
            for (int i = 0; i < queries.Length; i++) queries[i] = (float)(rng.NextDouble() * 6.0 - 3.0);
            for (int i = 0; i < corpus.Length; i++) corpus[i] = (float)(rng.NextDouble() * 6.0 - 3.0);

            float[] refDist = new float[nQueries * nCorpus];
            for (int q = 0; q < nQueries; q++)
            {
                for (int c = 0; c < nCorpus; c++)
                {
                    float acc = 0f;
                    for (int j = 0; j < d; j++)
                    {
                        float diff = queries[(queryOffset + q) * d + j] - corpus[c * d + j];
                        acc = MathF.FusedMultiplyAdd(diff, diff, acc);
                    }
                    refDist[q * nCorpus + c] = acc;
                }
            }

            float[] gpuDist = new float[nQueries * nCorpus];
            MetalMlBackend.Instance.ComputeKnnDistSq(queries, corpus, gpuDist, nQueries, nCorpus, d, queryOffset);
            AssertAndLogParity("knn_dist_sq_fp32", refDist, gpuDist, maxAllowedAbs: 1e-3);
        }

        // 7. treeshap_leaf_fp32 (end-to-end vs CPU TreeShapExplainer including NaN values)
        {
            const int rows = 512;
            const int cols = 6;
            using var matrix = new FeatureMatrix(rows, cols);
            float[] y = new float[rows];
            for (int r = 0; r < rows; r++)
            {
                float x0 = r % 29 == 0 ? float.NaN : (float)(rng.NextDouble() * 4.0 - 2.0);
                float x1 = (float)(rng.NextDouble() * 4.0 - 2.0);
                matrix.SetValue(r, 0, x0);
                matrix.SetValue(r, 1, x1);
                for (int c = 2; c < cols; c++)
                    matrix.SetValue(r, c, (float)(rng.NextDouble() * 2.0 - 1.0));
                y[r] = ((float.IsNaN(x0) ? -1f : x0) + 0.8f * x1) > 0f ? 1f : 0f;
            }

            var gbdtCpu = new FastGradientBoostedClassifier(
                nEstimators: 20, maxDepth: 4, numLeaves: 12, learningRate: 0.1,
                regLambda: 2.0, regAlpha: 0.0, minChildSamples: 10,
                subsample: 1.0, colsampleByTree: 1.0, maxBins: 32, earlyStoppingRounds: 0,
                seed: 42, target: GpuTarget.Cpu);
            gbdtCpu.Fit(matrix, y);

            var gbdtMetal = new FastGradientBoostedClassifier(
                nEstimators: 20, maxDepth: 4, numLeaves: 12, learningRate: 0.1,
                regLambda: 2.0, regAlpha: 0.0, minChildSamples: 10,
                subsample: 1.0, colsampleByTree: 1.0, maxBins: 32, earlyStoppingRounds: 0,
                seed: 42, target: GpuTarget.Metal);
            gbdtMetal.Fit(matrix, y);

            double[] pCpu = new double[rows];
            double[] pMetal = new double[rows];
            gbdtCpu.PredictProbabilities(matrix, default, pCpu);
            gbdtMetal.PredictProbabilities(matrix, default, pMetal);
            float[] pCpuF = new float[rows];
            float[] pMetalF = new float[rows];
            for (int i = 0; i < rows; i++) { pCpuF[i] = (float)pCpu[i]; pMetalF[i] = (float)pMetal[i]; }
            AssertAndLogParity("gbdt_e2e_probs", pCpuF, pMetalF, maxAllowedAbs: 1e-2);

            var explainer = new TreeShapExplainer(gbdtMetal);
            double[] shapCpu = new double[rows * cols];
            double[] shapMetal = new double[rows * cols];
            explainer.Explain(matrix, shapCpu, GpuTarget.Cpu);
            explainer.Explain(matrix, shapMetal, GpuTarget.Metal);

            float[] shapCpuF = new float[rows * cols];
            float[] shapMetalF = new float[rows * cols];
            for (int i = 0; i < shapCpu.Length; i++) { shapCpuF[i] = (float)shapCpu[i]; shapMetalF[i] = (float)shapMetal[i]; }
            AssertAndLogParity("treeshap_leaf_fp32", shapCpuF, shapMetalF, maxAllowedAbs: 1e-3);

            // Verify TreeSHAP local accuracy on Metal output
            float[] rowBuf = new float[cols];
            for (int r = 0; r < 24; r++)
            {
                matrix.CopyRowTo(r, rowBuf);
                double margin = gbdtMetal.PredictRawMargin(rowBuf);
                double sum = explainer.ExpectedValue;
                for (int c = 0; c < cols; c++) sum += shapMetal[r * cols + c];
                Assert.True(Math.Abs(margin - sum) < 1e-3, $"Metal TreeSHAP local accuracy mismatch at row {r}: {margin} vs {sum}");
            }
        }
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void MetalHardware_KMeansAndAutoDispatch_MatchCpu()
    {
        if (!OperatingSystem.IsMacOS()) return;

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

        var metalModel = new KMeans(k: k, maxIterations: 30, tolerance: 1e-4f, target: GpuTarget.Metal, seed: 42);
        metalModel.Fit(matrix);

        var autoModel = new KMeans(k: k, maxIterations: 30, tolerance: 1e-4f, target: GpuTarget.Auto, seed: 42);
        autoModel.Fit(matrix);

        double relErr = Math.Abs(cpuModel.Inertia - metalModel.Inertia) / Math.Max(1.0, cpuModel.Inertia);
        Assert.True(relErr <= 1e-2, $"Inertia mismatch for Metal: CPU={cpuModel.Inertia}, Metal={metalModel.Inertia}");

        int[] cpuPred = new int[rows];
        int[] metalPred = new int[rows];
        int[] autoPred = new int[rows];
        cpuModel.Predict(matrix, cpuPred);
        metalModel.Predict(matrix, metalPred);
        autoModel.Predict(matrix, autoPred);
        Assert.Equal(cpuPred, metalPred);
        Assert.Equal(cpuPred, autoPred);

        // Verify Auto vector ops path on macOS also matches CPU
        float[] va = new float[70000];
        float[] vb = new float[70000];
        float[] vRef = new float[70000];
        float[] vAuto = new float[70000];
        for (int i = 0; i < va.Length; i++)
        {
            va[i] = (i % 19) * 0.125f - 1.0f;
            vb[i] = (i % 23) * 0.25f + 0.5f;
            vRef[i] = va[i] + vb[i];
        }
        GpuMlAccelerator.VectorAdd(va, vb, vAuto, GpuTarget.Auto);
        AssertAndLogParity("auto_vector_add_fp32", vRef, vAuto, maxAllowedAbs: 1e-5);
    }

    private void AssertAndLogParity(string kernelName, ReadOnlySpan<float> reference, ReadOnlySpan<float> actual, double maxAllowedAbs)
    {
        Assert.Equal(reference.Length, actual.Length);
        double maxAbs = 0.0;
        int worstIdx = 0;
        double dot = 0.0;
        double normRef = 0.0;
        double normAct = 0.0;
        int nonFinite = 0;

        for (int i = 0; i < reference.Length; i++)
        {
            float r = reference[i];
            float a = actual[i];
            if (!float.IsFinite(r) || !float.IsFinite(a))
            {
                nonFinite++;
                continue;
            }
            double abs = Math.Abs((double)r - (double)a);
            if (abs > maxAbs)
            {
                maxAbs = abs;
                worstIdx = i;
            }
            dot += (double)r * (double)a;
            normRef += (double)r * (double)r;
            normAct += (double)a * (double)a;
        }

        double denom = Math.Sqrt(normRef) * Math.Sqrt(normAct);
        double cosSim = denom > 0.0 ? dot / denom : (maxAbs == 0.0 ? 1.0 : 0.0);

        _output.WriteLine($"[PARITY] {kernelName}: maxAbsErr={maxAbs:E3} (idx={worstIdx}), cosSim={cosSim:F6}, nonFinite={nonFinite}");

        Assert.Equal(0, nonFinite);
        Assert.True(cosSim >= 0.9995, $"{kernelName} cosSim={cosSim:F6} < 0.9995");
        Assert.True(maxAbs <= maxAllowedAbs, $"{kernelName} maxAbsErr={maxAbs:E3} > {maxAllowedAbs:E3} at idx {worstIdx}");
    }
}
