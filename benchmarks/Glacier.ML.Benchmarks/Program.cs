using System;
using System.Diagnostics;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using BenchmarkDotNet.Running;
using Glacier.ML.Anomaly;
using Glacier.ML.Clustering;
using Glacier.ML.Compute;
using Glacier.ML.Core;
using Glacier.ML.Decomposition;
using Glacier.ML.Explainability;
using Glacier.ML.Linear;
using Glacier.ML.Trees;

namespace Glacier.ML.Benchmarks;

public class Program
{
    public static void Main(string[] args)
    {
        if (args.Length > 0 && args[0].Equals("--bdn", StringComparison.OrdinalIgnoreCase))
        {
            BenchmarkSwitcher.FromAssembly(typeof(Program).Assembly).Run(args);
            return;
        }

        Console.WriteLine("================================================================================");
        Console.WriteLine("  GLACIER.ML v2.0.0 BENCHMARK SUITE (AVX-512 + NVIDIA CUDA + AMD ROCm/HIP)      ");
        Console.WriteLine("================================================================================");
        Console.WriteLine($"  CPU AVX-512F: {Vector512.IsHardwareAccelerated && Avx512F.IsSupported} | AVX2: {Vector256.IsHardwareAccelerated && Avx2.IsSupported}");
        Console.WriteLine($"  NVIDIA CUDA: {GpuMlAccelerator.IsNvidiaAvailable} ({GpuMlAccelerator.NvidiaDeviceName}) | AMD HIP: {GpuMlAccelerator.IsAmdAvailable} ({GpuMlAccelerator.AmdDeviceName})");

        // 1. K-Means CPU SIMD scaling
        Console.WriteLine("\n[1] K-Means CPU SIMD (maxIterations = 10):");
        RunKMeansTest(rows: 50_000, cols: 8, k: 8, iters: 10, "50k samples, D=8, K=8");
        RunKMeansTest(rows: 1_000_000, cols: 8, k: 8, iters: 10, "1M samples, D=8, K=8");
        RunKMeansTest(rows: 500_000, cols: 2, k: 4, iters: 10, "Spatial 2D: 500k samples, D=2, K=4");
        RunKMeansTest(rows: 500_000, cols: 3, k: 8, iters: 10, "Spatial 3D: 500k samples, D=3, K=8");

        // 2. K-Means CPU vs NVIDIA CUDA (100k x 8, K=8, 20 iters)
        RunKMeansCpuVsGpu(rows: 100_000, cols: 8, k: 8, iters: 20);

        // 3. FastRandomForest (50k x 8, 20 trees, maxDepth=6)
        RunRandomForestTest(rows: 50_000, cols: 8, numTrees: 20, maxDepth: 6);

        // 4. FastLinearRegression & FastLogisticRegression
        RunLinearModelsTest(rows: 100_000, cols: 8);

        // 5. FastPCA (100k x 8 -> 3 components)
        RunPcaTest(rows: 100_000, cols: 8, nComponents: 3);

        // 6. HistogramKernels.BuildHistogram (1M elements)
        RunHistogramKernelTest(n: 1_000_000);

        // 7. ResidualLogisticRegression & FastGradientBoostedClassifier (50k x 8)
        RunResidualLogisticRegressionTest(rows: 50_000, cols: 8);
        RunGradientBoostedClassifierTest(rows: 50_000, cols: 8, nEstimators: 40, maxDepth: 3, numLeaves: 7, maxBins: 64);

        // 8. v2.0.0 SOTA GBDT (CPU vs CUDA vs HIP), LinearTreeSHAP, ElasticNet GAP, HDBSCAN, IsolationForest, RandomizedPCA
        RunV2SotaBenchmarks();
    }

    private static FeatureMatrix BuildSyntheticMatrix(int rows, int cols, out float[] targets)
    {
        var matrix = new FeatureMatrix(rows, cols);
        targets = new float[rows];
        var rng = new Random(42);
        for (int r = 0; r < rows; r++)
        {
            float sum = 0f;
            for (int c = 0; c < cols; c++)
            {
                float v = (float)rng.NextDouble() * 100f;
                matrix.SetValue(r, c, v);
                sum += v;
            }
            targets[r] = sum > (cols * 50f) ? 1.0f : 0.0f;
        }
        return matrix;
    }

    private static void RunKMeansTest(int rows, int cols, int k, int iters, string label)
    {
        Console.WriteLine($"\n--- {label} ---");
        using var matrix = BuildSyntheticMatrix(rows, cols, out _);

        var warmupKmeans = new KMeans(k: k, maxIterations: 2, target: GpuTarget.Cpu);
        warmupKmeans.Fit(matrix);

        var sw = Stopwatch.StartNew();
        var kmeans = new KMeans(k: k, maxIterations: iters, target: GpuTarget.Cpu);
        kmeans.Fit(matrix);
        sw.Stop();

        double totalMs = sw.Elapsed.TotalMilliseconds;
        double msPerIter = totalMs / iters;
        double samplesPerSec = (double)rows * iters / sw.Elapsed.TotalSeconds;

        Console.WriteLine($"  Total Time ({iters} iters): {totalMs:F3} ms");
        Console.WriteLine($"  Time per Iteration:       {msPerIter:F3} ms");
        Console.WriteLine($"  Throughput:               {samplesPerSec:N0} samples/sec");
    }

    private static void RunKMeansCpuVsGpu(int rows, int cols, int k, int iters)
    {
        Console.WriteLine($"\n[2] K-Means Hardware Comparison ({rows:N0} samples, D={cols}, K={k}, {iters} iters):");
        using var matrix = BuildSyntheticMatrix(rows, cols, out _);
        int[] assignments = new int[rows];

        new KMeans(k: k, maxIterations: 2, target: GpuTarget.Cpu).Fit(matrix);
        var kmCpu = new KMeans(k: k, maxIterations: iters, target: GpuTarget.Cpu);
        var sw = Stopwatch.StartNew();
        kmCpu.Fit(matrix);
        sw.Stop();
        double cpuFitMs = sw.Elapsed.TotalMilliseconds;

        kmCpu.Predict(matrix, assignments, GpuTarget.Cpu);
        sw.Restart();
        kmCpu.Predict(matrix, assignments, GpuTarget.Cpu);
        sw.Stop();
        double cpuPredMs = sw.Elapsed.TotalMilliseconds;
        Console.WriteLine($"  CPU AVX-512      | Fit: {cpuFitMs:F3} ms | Batch Predict: {cpuPredMs:F3} ms ({rows / sw.Elapsed.TotalSeconds:N0} rows/s)");

        if (GpuMlAccelerator.IsNvidiaAvailable)
        {
            new KMeans(k: k, maxIterations: 2, target: GpuTarget.Nvidia).Fit(matrix);
            var kmGpu = new KMeans(k: k, maxIterations: iters, target: GpuTarget.Nvidia);
            sw.Restart();
            kmGpu.Fit(matrix);
            sw.Stop();
            double gpuFitMs = sw.Elapsed.TotalMilliseconds;

            kmGpu.Predict(matrix, assignments, GpuTarget.Nvidia);
            sw.Restart();
            kmGpu.Predict(matrix, assignments, GpuTarget.Nvidia);
            sw.Stop();
            double gpuPredMs = sw.Elapsed.TotalMilliseconds;
            Console.WriteLine($"  NVIDIA RTX 4060  | Fit: {gpuFitMs:F3} ms | Batch Predict: {gpuPredMs:F3} ms ({rows / sw.Elapsed.TotalSeconds:N0} rows/s)");
        }

        if (GpuMlAccelerator.IsAmdAvailable)
        {
            new KMeans(k: k, maxIterations: 2, target: GpuTarget.Amd).Fit(matrix);
            var kmAmd = new KMeans(k: k, maxIterations: iters, target: GpuTarget.Amd);
            sw.Restart();
            kmAmd.Fit(matrix);
            sw.Stop();
            double amdFitMs = sw.Elapsed.TotalMilliseconds;

            kmAmd.Predict(matrix, assignments, GpuTarget.Amd);
            sw.Restart();
            kmAmd.Predict(matrix, assignments, GpuTarget.Amd);
            sw.Stop();
            double amdPredMs = sw.Elapsed.TotalMilliseconds;
            Console.WriteLine($"  AMD Radeon 890M  | Fit: {amdFitMs:F3} ms | Batch Predict: {amdPredMs:F3} ms ({rows / sw.Elapsed.TotalSeconds:N0} rows/s)");
        }

        if (GpuMlAccelerator.IsNvidiaAvailable && GpuMlAccelerator.IsAmdAvailable)
        {
            new KMeans(k: k, maxIterations: 2, target: GpuTarget.DualGpu).Fit(matrix);
            var kmDual = new KMeans(k: k, maxIterations: iters, target: GpuTarget.DualGpu);
            sw.Restart();
            kmDual.Fit(matrix);
            sw.Stop();
            double dualFitMs = sw.Elapsed.TotalMilliseconds;

            kmDual.Predict(matrix, assignments, GpuTarget.DualGpu);
            sw.Restart();
            kmDual.Predict(matrix, assignments, GpuTarget.DualGpu);
            sw.Stop();
            double dualPredMs = sw.Elapsed.TotalMilliseconds;
            Console.WriteLine($"  Dual-GPU Shard   | Fit: {dualFitMs:F3} ms | Batch Predict: {dualPredMs:F3} ms ({rows / sw.Elapsed.TotalSeconds:N0} rows/s)");
        }
    }

    private static void RunRandomForestTest(int rows, int cols, int numTrees, int maxDepth)
    {
        Console.WriteLine($"\n[3] FastRandomForest ({rows:N0} samples, D={cols}, {numTrees} trees, maxDepth={maxDepth}):");
        using var matrix = BuildSyntheticMatrix(rows, cols, out float[] targets);
        float[] predictions = new float[rows];
        float[] singleRow = new float[cols];
        matrix.CopyRowTo(0, singleRow);

        new FastRandomForest(numTrees: 4, maxDepth: maxDepth).Fit(matrix, targets);

        var forest = new FastRandomForest(numTrees: numTrees, maxDepth: maxDepth);
        var sw = Stopwatch.StartNew();
        forest.Fit(matrix, targets);
        sw.Stop();
        double fitMs = sw.Elapsed.TotalMilliseconds;

        forest.Predict(matrix, predictions);
        sw.Restart();
        forest.Predict(matrix, predictions);
        sw.Stop();
        double predMs = sw.Elapsed.TotalMilliseconds;
        double predRate = rows / sw.Elapsed.TotalSeconds;

        for (int i = 0; i < 1000; i++) _ = forest.PredictRow(singleRow);
        const int singleIters = 100_000;
        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        sw.Restart();
        float acc = 0f;
        for (int i = 0; i < singleIters; i++) acc += forest.PredictRow(singleRow);
        sw.Stop();
        long allocAfter = GC.GetAllocatedBytesForCurrentThread();
        double singleUs = (sw.Elapsed.TotalMilliseconds / singleIters) * 1000.0;

        Console.WriteLine($"  Fit: {fitMs:F3} ms ({rows / (fitMs / 1000.0):N0} rows/s) | Batch Predict: {predMs:F3} ms ({predRate:N0} rows/s)");
        Console.WriteLine($"  PredictRow ({singleIters:N0}x): {singleUs:F3} us/row | Alloc: {(allocAfter - allocBefore) / (double)singleIters:F1} B/op (checksum={acc:F0})");
    }

    private static void RunLinearModelsTest(int rows, int cols)
    {
        Console.WriteLine($"\n[4] Linear & Logistic Regression (D={cols}):");
        using var matrix = BuildSyntheticMatrix(rows, cols, out float[] targets);
        float[] preds = new float[rows];

        new FastLinearRegression(alpha: 0.01f, fitIntercept: true).Fit(matrix, targets);
        var lr = new FastLinearRegression(alpha: 0.01f, fitIntercept: true);
        var sw = Stopwatch.StartNew();
        lr.Fit(matrix, targets);
        sw.Stop();
        double lrFitMs = sw.Elapsed.TotalMilliseconds;

        lr.Predict(matrix, preds);
        sw.Restart();
        lr.Predict(matrix, preds);
        sw.Stop();
        double lrPredMs = sw.Elapsed.TotalMilliseconds;
        Console.WriteLine($"  FastLinearRegression ({rows:N0} rows)  | Fit: {lrFitMs:F3} ms | Batch Predict: {lrPredMs:F3} ms ({rows / sw.Elapsed.TotalSeconds:N0} rows/s)");

        const int logRows = 50_000;
        using var logMatrix = BuildSyntheticMatrix(logRows, cols, out float[] logTargets);
        float[] logPreds = new float[logRows];

        new FastLogisticRegression(epochs: 5).Fit(logMatrix, logTargets);
        var logReg = new FastLogisticRegression(epochs: 50);
        sw.Restart();
        logReg.Fit(logMatrix, logTargets);
        sw.Stop();
        double logFitMs = sw.Elapsed.TotalMilliseconds;

        logReg.Predict(logMatrix, logPreds);
        sw.Restart();
        logReg.Predict(logMatrix, logPreds);
        sw.Stop();
        double logPredMs = sw.Elapsed.TotalMilliseconds;
        Console.WriteLine($"  FastLogisticRegression ({logRows:N0} rows, 50 ep) | Fit: {logFitMs:F3} ms | Batch Predict: {logPredMs:F3} ms ({logRows / sw.Elapsed.TotalSeconds:N0} rows/s)");
    }

    private static void RunPcaTest(int rows, int cols, int nComponents)
    {
        Console.WriteLine($"\n[5] FastPCA ({rows:N0} samples, D={cols} -> {nComponents} components):");
        using var matrix = BuildSyntheticMatrix(rows, cols, out _);
        float[] reduced = new float[rows * nComponents];

        new FastPCA(nComponents: nComponents).Fit(matrix);
        var pca = new FastPCA(nComponents: nComponents);
        var sw = Stopwatch.StartNew();
        pca.Fit(matrix);
        sw.Stop();
        double fitMs = sw.Elapsed.TotalMilliseconds;

        pca.Transform(matrix, reduced);
        sw.Restart();
        pca.Transform(matrix, reduced);
        sw.Stop();
        double txMs = sw.Elapsed.TotalMilliseconds;
        Console.WriteLine($"  Fit: {fitMs:F3} ms | Transform: {txMs:F3} ms ({rows / sw.Elapsed.TotalSeconds:N0} rows/s)");
    }

    private static void RunHistogramKernelTest(int n)
    {
        Console.WriteLine($"\n[6] HistogramKernels.BuildHistogram ({n:N0} samples):");
        byte[] bins = new byte[n];
        float[] grads = new float[n];
        float[] hist = new float[256];
        var rng = new Random(42);
        for (int i = 0; i < n; i++)
        {
            bins[i] = (byte)rng.Next(0, 256);
            grads[i] = (float)rng.NextDouble();
        }

        const int iters = 100;
        for (int w = 0; w < 10; w++)
        {
            Array.Clear(hist);
            for (int i = 0; i < bins.Length; i++) hist[bins[i]] += grads[i];
            HistogramKernels.BuildHistogram(bins, grads, hist);
        }

        var sw = Stopwatch.StartNew();
        for (int it = 0; it < iters; it++)
        {
            Array.Clear(hist);
            for (int i = 0; i < bins.Length; i++) hist[bins[i]] += grads[i];
        }
        sw.Stop();
        double scalarMs = sw.Elapsed.TotalMilliseconds / iters;

        sw.Restart();
        for (int it = 0; it < iters; it++)
        {
            HistogramKernels.BuildHistogram(bins, grads, hist);
        }
        sw.Stop();
        double vecMs = sw.Elapsed.TotalMilliseconds / iters;

        Console.WriteLine($"  Scalar Loop:             {scalarMs:F3} ms/call ({n / (scalarMs / 1000.0):N0} elems/s)");
        Console.WriteLine($"  Vectorized 4-Way Kernel: {vecMs:F3} ms/call ({n / (vecMs / 1000.0):N0} elems/s) [{scalarMs / vecMs:F2}x]");
    }

    private static void RunResidualLogisticRegressionTest(int rows, int cols)
    {
        Console.WriteLine($"\n[7] ResidualLogisticRegression ({rows:N0} samples, D={cols}, L2=25.0, standardize=true):");
        using var matrix = new FeatureMatrix(rows, cols);
        float[] targets = new float[rows];
        float[] baseLogits = new float[rows];
        var rng = new Random(42);
        for (int r = 0; r < rows; r++)
        {
            double score = 0.0;
            for (int c = 0; c < cols; c++)
            {
                float v = (float)(rng.NextDouble() * 2.0 - 1.0);
                matrix.SetValue(r, c, v);
                score += (c + 1) * 0.35 * v;
            }
            float baseL = (float)(rng.NextDouble() * 0.6 - 0.3);
            baseLogits[r] = baseL;
            double prob = 1.0 / (1.0 + Math.Exp(-(baseL + score)));
            targets[r] = prob > 0.5 ? 1.0f : 0.0f;
        }

        float[] probs = new float[rows];
        double[] singleRow = new double[cols];
        for (int c = 0; c < cols; c++) singleRow[c] = matrix.GetValue(0, c);

        // Warmup
        new ResidualLogisticRegression(l2Regularization: 25.0, maxIterations: 10).Fit(matrix, targets, baseLogits);

        var resLog = new ResidualLogisticRegression(l2Regularization: 25.0, maxIterations: 300);
        long fitAllocBefore = GC.GetAllocatedBytesForCurrentThread();
        var sw = Stopwatch.StartNew();
        resLog.Fit(matrix, targets, baseLogits);
        sw.Stop();
        long fitAlloc = GC.GetAllocatedBytesForCurrentThread() - fitAllocBefore;
        double fitMs = sw.Elapsed.TotalMilliseconds;

        resLog.PredictProbabilities(matrix, baseLogits, probs);
        long predAllocBefore = GC.GetAllocatedBytesForCurrentThread();
        sw.Restart();
        resLog.PredictProbabilities(matrix, baseLogits, probs);
        sw.Stop();
        long predAlloc = GC.GetAllocatedBytesForCurrentThread() - predAllocBefore;
        double predMs = sw.Elapsed.TotalMilliseconds;
        double predRate = rows / sw.Elapsed.TotalSeconds;

        int correct = 0;
        for (int i = 0; i < rows; i++)
        {
            if ((probs[i] >= 0.5f ? 1.0f : 0.0f) == targets[i]) correct++;
        }
        double accPct = 100.0 * correct / rows;

        for (int i = 0; i < 1_000; i++) _ = resLog.PredictProbability(singleRow, baseLogits[0]);
        const int singleIters = 100_000;
        long singleAllocBefore = GC.GetAllocatedBytesForCurrentThread();
        sw.Restart();
        double checksum = 0.0;
        for (int i = 0; i < singleIters; i++) checksum += resLog.PredictProbability(singleRow, baseLogits[0]);
        sw.Stop();
        long singleAlloc = GC.GetAllocatedBytesForCurrentThread() - singleAllocBefore;
        double singleUs = (sw.Elapsed.TotalMilliseconds / singleIters) * 1000.0;

        Console.WriteLine($"  Fit ({resLog.Iterations} iters, converged={resLog.Converged}): {fitMs:F3} ms ({rows / (fitMs / 1000.0):N0} rows/s) | Alloc: {fitAlloc / 1024.0:F1} KB | Train Acc: {accPct:F2}%");
        Console.WriteLine($"  Batch PredictProbabilities: {predMs:F3} ms ({predRate:N0} rows/s) | Alloc: {predAlloc:N0} B");
        Console.WriteLine($"  PredictProbability ({singleIters:N0}x): {singleUs:F4} us/row | Alloc: {singleAlloc / (double)singleIters:F1} B/op (checksum={checksum:F1})");
    }

    private static void RunGradientBoostedClassifierTest(int rows, int cols, int nEstimators, int maxDepth, int numLeaves, int maxBins)
    {
        Console.WriteLine($"\n[8] FastGradientBoostedClassifier ({rows:N0} samples, D={cols}, {nEstimators} trees, maxDepth={maxDepth}, numLeaves={numLeaves}, maxBins={maxBins}):");
        using var matrix = new FeatureMatrix(rows, cols);
        float[] targets = new float[rows];
        float[] initScores = new float[rows];
        var rng = new Random(42);
        for (int r = 0; r < rows; r++)
        {
            double score = 0.0;
            for (int c = 0; c < cols; c++)
            {
                float v = (float)(rng.NextDouble() * 2.0 - 1.0);
                matrix.SetValue(r, c, v);
                score += v * (c % 2 == 0 ? 0.8 : -0.6);
            }
            // Non-linear interaction term for trees to capture
            score += 1.2 * matrix.GetValue(r, 0) * matrix.GetValue(r, 1);
            initScores[r] = (float)(rng.NextDouble() * 0.4 - 0.2);
            double prob = 1.0 / (1.0 + Math.Exp(-(initScores[r] + score)));
            targets[r] = prob > 0.5 ? 1.0f : 0.0f;
        }

        double[] probs = new double[rows];
        double[] singleRow = new double[cols];
        for (int c = 0; c < cols; c++) singleRow[c] = matrix.GetValue(0, c);

        // Warmup
        new FastGradientBoostedClassifier(nEstimators: 4, maxDepth: maxDepth, numLeaves: numLeaves, maxBins: maxBins, earlyStoppingRounds: 0)
            .Fit(matrix, targets, initScores);

        var gbdt = new FastGradientBoostedClassifier(nEstimators: nEstimators, maxDepth: maxDepth, numLeaves: numLeaves, maxBins: maxBins, earlyStoppingRounds: 0);
        long fitAllocBefore = GC.GetAllocatedBytesForCurrentThread();
        var sw = Stopwatch.StartNew();
        gbdt.Fit(matrix, targets, initScores);
        sw.Stop();
        long fitAlloc = GC.GetAllocatedBytesForCurrentThread() - fitAllocBefore;
        double fitMs = sw.Elapsed.TotalMilliseconds;

        gbdt.PredictProbabilities(matrix, initScores, probs);
        long predAllocBefore = GC.GetAllocatedBytesForCurrentThread();
        sw.Restart();
        gbdt.PredictProbabilities(matrix, initScores, probs);
        sw.Stop();
        long predAlloc = GC.GetAllocatedBytesForCurrentThread() - predAllocBefore;
        double predMs = sw.Elapsed.TotalMilliseconds;
        double predRate = rows / sw.Elapsed.TotalSeconds;

        int correct = 0;
        for (int i = 0; i < rows; i++)
        {
            if ((probs[i] >= 0.5 ? 1.0f : 0.0f) == targets[i]) correct++;
        }
        double accPct = 100.0 * correct / rows;

        for (int i = 0; i < 1_000; i++) _ = gbdt.PredictRawMargin(singleRow);
        const int singleIters = 100_000;
        long singleAllocBefore = GC.GetAllocatedBytesForCurrentThread();
        sw.Restart();
        double checksum = 0.0;
        for (int i = 0; i < singleIters; i++) checksum += gbdt.PredictRawMargin(singleRow);
        sw.Stop();
        long singleAlloc = GC.GetAllocatedBytesForCurrentThread() - singleAllocBefore;
        double singleUs = (sw.Elapsed.TotalMilliseconds / singleIters) * 1000.0;

        Console.WriteLine($"  Fit ({gbdt.Trees.Count} trees): {fitMs:F3} ms ({rows / (fitMs / 1000.0):N0} rows/s) | Alloc: {fitAlloc / (1024.0 * 1024.0):F2} MB | Train Acc: {accPct:F2}%");
        Console.WriteLine($"  Batch PredictProbabilities: {predMs:F3} ms ({predRate:N0} rows/s) | Alloc: {predAlloc:N0} B");
        Console.WriteLine($"  PredictRawMargin ({singleIters:N0}x): {singleUs:F4} us/row | Alloc: {singleAlloc / (double)singleIters:F1} B/op (checksum={checksum:F1})");
    }

    private static void RunV2SotaBenchmarks()
    {
        Console.WriteLine("\n[8] v2.0.0 SOTA Benchmarks:");

        // 8a. Large GBDT (150k x 16, 40 trees) across CPU, NVIDIA CUDA, and AMD ROCm/HIP
        const int gRows = 150_000, gCols = 16;
        using var gMat = BuildSyntheticMatrix(gRows, gCols, out float[] gTargets);
        foreach (var tgt in new[] { GpuTarget.Cpu, GpuTarget.Nvidia, GpuTarget.Amd })
        {
            if (tgt == GpuTarget.Nvidia && !GpuMlAccelerator.IsNvidiaAvailable) continue;
            if (tgt == GpuTarget.Amd && !GpuMlAccelerator.IsAmdAvailable) continue;

            new FastGradientBoostedClassifier(2, 4, 15, 0.1, 1.0, 0.0, 10, 1.0, 1.0, 64, 0, 42, target: tgt).Fit(gMat, gTargets);
            var m = new FastGradientBoostedClassifier(30, 5, 31, 0.1, 1.0, 0.0, 10, 1.0, 1.0, 64, 0, 42, target: tgt);
            var sw = Stopwatch.StartNew();
            m.Fit(gMat, gTargets);
            sw.Stop();
            Console.WriteLine($"  GBDT Fit (150k x 16, 30 trees, L=31, {tgt,-6}): {sw.Elapsed.TotalMilliseconds:F2} ms");

            if (tgt == GpuTarget.Cpu)
            {
                var exp = new TreeShapExplainer(m);
                float[] row = new float[gCols];
                double[] shap = new double[gCols];
                gMat.CopyRowTo(0, row);
                exp.ExplainRow(row, shap);
                long a0 = GC.GetAllocatedBytesForCurrentThread();
                sw.Restart();
                double chk = 0;
                for (int i = 0; i < 10_000; i++) { exp.ExplainRow(row, shap); chk += shap[0]; }
                sw.Stop();
                long a1 = GC.GetAllocatedBytesForCurrentThread();
                Console.WriteLine($"  LinearTreeSHAP ExplainRow (10k x): {(sw.Elapsed.TotalMilliseconds / 10_000) * 1000.0:F3} us/row | Alloc: {(a1 - a0) / 10_000.0:F1} B/op (chk={chk:F1})");

                double[] batchShap = new double[20_000 * gCols];
                using var sub = new FeatureMatrix(20_000, gCols);
                for (int r = 0; r < 20_000; r++) gMat.CopyRowTo(r, sub.GetRowSpan(r));
                exp.Explain(sub, batchShap, GpuTarget.Cpu);
                sw.Restart();
                exp.Explain(sub, batchShap, GpuTarget.Cpu);
                sw.Stop();
                Console.WriteLine($"  LinearTreeSHAP Batch 20k CPU: {sw.Elapsed.TotalMilliseconds:F2} ms");
                if (GpuMlAccelerator.IsNvidiaAvailable)
                {
                    exp.Explain(sub, batchShap, GpuTarget.Nvidia);
                    sw.Restart();
                    exp.Explain(sub, batchShap, GpuTarget.Nvidia);
                    sw.Stop();
                    Console.WriteLine($"  LinearTreeSHAP Batch 20k CUDA: {sw.Elapsed.TotalMilliseconds:F2} ms");
                }
                if (GpuMlAccelerator.IsAmdAvailable)
                {
                    exp.Explain(sub, batchShap, GpuTarget.Amd);
                    sw.Restart();
                    exp.Explain(sub, batchShap, GpuTarget.Amd);
                    sw.Stop();
                    Console.WriteLine($"  LinearTreeSHAP Batch 20k HIP:  {sw.Elapsed.TotalMilliseconds:F2} ms");
                }
            }
        }

        // 8b. ElasticNet GAP Safe Screening vs Unscreened (20k x 128 sparse)
        const int eRows = 20_000, eCols = 128;
        using var eMat = new FeatureMatrix(eRows, eCols);
        float[] eY = new float[eRows];
        var rng = new Random(7);
        for (int r = 0; r < eRows; r++)
        {
            float s = 0f;
            for (int c = 0; c < eCols; c++)
            {
                float v = (float)(rng.NextDouble() * 2.0 - 1.0);
                eMat.SetValue(r, c, v);
                if (c < 4) s += (c + 1) * v;
            }
            eY[r] = s;
        }
        var swGap = Stopwatch.StartNew();
        var enGap = new ElasticNetRegression(alpha: 0.35f, l1Ratio: 1.0f, useSafeScreening: true);
        enGap.Fit(eMat, eY);
        swGap.Stop();

        var swNoGap = Stopwatch.StartNew();
        var enNoGap = new ElasticNetRegression(alpha: 0.35f, l1Ratio: 1.0f, useSafeScreening: false);
        enNoGap.Fit(eMat, eY);
        swNoGap.Stop();
        Console.WriteLine($"  ElasticNet Lasso (20k x 128): GAP={swGap.Elapsed.TotalMilliseconds:F2} ms (active={enGap.ActiveFeatureCount}, screened={enGap.ScreenedFeatureCount}) vs Dense={swNoGap.Elapsed.TotalMilliseconds:F2} ms");

        // 8c. HDBSCAN, IsolationForest EIF, RandomizedPCA
        using var hMat = BuildSyntheticMatrix(2_500, 8, out _);
        var swH = Stopwatch.StartNew();
        new Hdbscan(minClusterSize: 15, target: GpuTarget.Cpu).Fit(hMat);
        swH.Stop();
        Console.WriteLine($"  HDBSCAN (2.5k x 8 CPU): {swH.Elapsed.TotalMilliseconds:F2} ms");

        var swIso = Stopwatch.StartNew();
        var eif = new IsolationForest(nEstimators: 100, maxSamples: 256, extensionLevel: 2);
        eif.Fit(hMat);
        float[] isoScores = new float[2_500];
        eif.ScoreSamples(hMat, isoScores);
        swIso.Stop();
        Console.WriteLine($"  Extended IsolationForest (2.5k x 8, 100 trees Fit+Score): {swIso.Elapsed.TotalMilliseconds:F2} ms");

        using var pMat = BuildSyntheticMatrix(20_000, 128, out _);
        var swPca = Stopwatch.StartNew();
        var rpca = new RandomizedPCA(nComponents: 16, oversampling: 8, powerIterations: 2);
        rpca.Fit(pMat);
        swPca.Stop();
        Console.WriteLine($"  RandomizedPCA (20k x 128 -> 16): {swPca.Elapsed.TotalMilliseconds:F2} ms");
    }
}
