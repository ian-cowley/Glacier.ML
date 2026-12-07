# Glacier.ML Empirical Benchmarks

All measurements on this page were executed directly in `Release` mode (`-c Release`) using `benchmarks/Glacier.ML.Benchmarks`.

---

## Reference Workstation

- **CPU:** AMD Ryzen AI 9 HX 370 (12C/24T Zen 5, AVX-512)
- **Discrete GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, `sm_89`)
- **Integrated GPU:** AMD Radeon 890M Graphics (RDNA 3.5)
- **RAM:** 31 GB
- **OS:** Windows 11 (`10.0.26300.0`)
- **Runtime:** `.NET 10.0.15` (`.NET SDK 11.0.100`, Release x64)

---

## How to Reproduce

Run the direct Release benchmark suite:

```bash
dotnet run --project benchmarks/Glacier.ML.Benchmarks/Glacier.ML.Benchmarks.csproj -c Release
```

Or run the full BenchmarkDotNet suite with memory diagnostics (`[MemoryDiagnoser]`):

```bash
dotnet run --project benchmarks/Glacier.ML.Benchmarks/Glacier.ML.Benchmarks.csproj -c Release -- --bdn --filter *
```

---

## 1. K-Means CPU SIMD Scaling (`maxIterations = 10`, `GpuTarget.Cpu`)

| Workload | Dimensions (`D`) | Clusters (`K`) | Total Fit Time (10 iters) | Time / Iteration | Throughput |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 50,000 samples | 8 | 8 | 10.526 ms | 1.053 ms | 47,499,620 samples/s |
| 1,000,000 samples | 8 | 8 | 105.624 ms | 10.562 ms | 94,675,184 samples/s |
| Spatial 2D (500,000 samples) | 2 | 4 | 45.578 ms | 4.558 ms | 109,703,253 samples/s |
| Spatial 3D (500,000 samples) | 3 | 8 | 44.503 ms | 4.450 ms | 112,350,966 samples/s |

---

## 2. K-Means Hardware Comparison (100,000 Samples, `D=8`, `K=8`, 20 Iterations)

| Target | Fit Time | Batch Predict Time | Predict Throughput |
| :--- | ---: | ---: | ---: |
| CPU AVX-512 (`GpuTarget.Cpu`) | 25.498 ms | 0.560 ms | 178,475,817 rows/s |
| NVIDIA RTX 4060 (`GpuTarget.Nvidia`) | 18.087 ms | 0.432 ms | 231,535,078 rows/s |

---

## 3. Supervised & Decomposition Workloads (`D=8`)

| Estimator / Kernel | Dataset / Configuration | Fit Time | Predict / Transform Time | Throughput & Allocations |
| :--- | :--- | ---: | ---: | :--- |
| `FastRandomForest` (`Fit` / `Predict`) | 50,000 samples, 20 trees, `maxDepth=6` | 103.799 ms | 31.158 ms | 481,698 rows/s Fit; 1,604,724 rows/s Predict |
| `FastRandomForest.PredictRow` | Single-row loop (100,000 calls) | — | 0.252 us/row | 0.0 B/op allocated |
| `FastLinearRegression` | 100,000 samples (`alpha=0.01f`) | 1.382 ms | 0.374 ms | 267,379,679 rows/s Predict |
| `FastLogisticRegression` | 50,000 samples, 50 epochs | 34.787 ms | 0.197 ms | 254,452,926 rows/s Predict |
| `ResidualLogisticRegression` | 50,000 samples, `L2=25.0`, L-BFGS (15 iters) | 9.892 ms | 3.735 ms | 5,054,436 rows/s Fit (2,417.7 KB); 13,386,522 rows/s Predict (88 B); 98.59% train acc |
| `ResidualLogisticRegression.PredictProbability` | Single-row loop (100,000 calls) | — | 0.0117 us/row | 0.0 B/op allocated |
| `FastGradientBoostedClassifier` | 50,000 samples, 40 trees, `maxDepth=3`, `numLeaves=7`, `maxBins=64` | 132.786 ms | 24.424 ms | 376,545 rows/s Fit (4.53 MB); 2,047,167 rows/s Predict (0 B); 88.23% train acc |
| `FastGradientBoostedClassifier.PredictRawMargin` | Single-row loop (100,000 calls) | — | 0.0935 us/row | 0.0 B/op allocated |
| `FastPCA` | 100,000 samples, 8 -> 3 components | 1.192 ms | 1.480 ms | 67,585,834 rows/s Transform |

---

## 4. Histogram Kernel Microbenchmark (`1,000,000` Samples, 256 Bins)

| Implementation | Time / Call | Throughput | Speedup vs Scalar |
| :--- | ---: | ---: | ---: |
| Scalar Accumulation Loop | 0.404 ms | 2,475,891,011 elems/s | 1.00x |
| `HistogramKernels.BuildHistogram` (4-Way Unrolled) | 0.320 ms | 3,125,928,010 elems/s | 1.26x |

*Note: `ResidualLogisticRegression` runs parallel L-BFGS objective/gradient passes when `n >= 16,384` and fits `PredictProbability` in scalar `0.0 B/op` per-row inference. `FastGradientBoostedClassifier` quantizes continuous columns into 64 bins once up front and traverses contiguous `DecisionTreeNode[]` arrays at `0.0 B/op` during `PredictRawMargin`.*
