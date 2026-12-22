# Glacier.ML Empirical Benchmarks (`v2.1.0`)

All measurements on this page were executed directly in `Release` mode (`-c Release`) using `benchmarks/Glacier.ML.Benchmarks` and the Apple Silicon M6 hardware suite.

---

## Reference Workstations

- **Windows 11 Workstation:** AMD Ryzen AI 9 HX 370 (12C/24T Zen 5, AVX-512F + AVX2), NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, `sm_89`), AMD Radeon(TM) 890M Graphics (RDNA 3.5, `gfx1150` COv5 `.hsaco`), 31 GB RAM, Windows 11 (`10.0.26300.0`), `.NET 10.0.16` (Release x64).
- **Apple Silicon M6 Mac Mini:** Apple M6 (12 cores: 2 Super + 4 Performance + 6 Efficiency, `AdvSimd.Arm64`), 12-core Apple M6 GPU (`MTLGPUFamilyApple11`, `SupportsMetal4=True`), `32 GiB` Unified Memory (`MTLResourceStorageModeShared`), `macOS 27.3.0` (`Arm64`), `.NET 10.0.16` (Release Arm64).

---

## How to Reproduce

Run the direct Release benchmark suite:

```bash
dotnet run --project benchmarks/Glacier.ML.Benchmarks/Glacier.ML.Benchmarks.csproj -c Release
```

Or run the BenchmarkDotNet suite with memory diagnostics (`[MemoryDiagnoser]`):

```bash
dotnet run --project benchmarks/Glacier.ML.Benchmarks/Glacier.ML.Benchmarks.csproj -c Release -- --bdn --filter *
```

---

## 1. K-Means CPU SIMD Scaling (`maxIterations = 10`, `GpuTarget.Cpu`)

| Workload | Dimensions (`D`) | Clusters (`K`) | Total Fit Time (10 iters) | Time / Iteration | Throughput |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 50,000 samples | 8 | 8 | 10.731 ms | 1.073 ms | 46,593,980 samples/s |
| 1,000,000 samples | 8 | 8 | 98.381 ms | 9.838 ms | 101,645,746 samples/s |
| Spatial 2D (500,000 samples) | 2 | 4 | 29.762 ms | 2.976 ms | 167,998,898 samples/s |
| Spatial 3D (500,000 samples) | 3 | 8 | 62.894 ms | 6.289 ms | 79,498,713 samples/s |

---

## 2. K-Means Hardware Comparison (100,000 Samples, `D=8`, `K=8`, 20 Iterations)

| Target | Fit Time | Batch Predict Time | Predict Throughput |
| :--- | ---: | ---: | ---: |
| CPU AVX-512 (`GpuTarget.Cpu`) | 21.164 ms | 0.672 ms | 148,698,885 rows/s |
| NVIDIA RTX 4060 (`GpuTarget.Nvidia`) | 25.512 ms | 1.618 ms | 61,819,980 rows/s |
| AMD Radeon 890M (`GpuTarget.Amd`) | 475.626 ms | 10.335 ms | 9,675,578 rows/s |
| Dual-GPU Shard (`GpuTarget.DualGpu`) | 188.104 ms | 9.933 ms | 10,067,553 rows/s |

---

## 3. Supervised & Decomposition Workloads (`D=8`)

| Estimator / Kernel | Dataset / Configuration | Fit Time | Predict / Transform Time | Throughput & Allocations |
| :--- | :--- | ---: | ---: | :--- |
| `FastRandomForest` (`Fit` / `Predict`) | 50,000 samples, 20 trees, `maxDepth=6` | 132.165 ms | 52.285 ms | 378,315 rows/s Fit; 956,295 rows/s Predict |
| `FastRandomForest.PredictRow` | Single-row loop (100,000 calls) | — | 0.527 us/row | 0.0 B/op allocated |
| `FastLinearRegression` | 100,000 samples (`alpha=0.01f`) | 1.997 ms | 0.664 ms | 150,625,094 rows/s Predict |
| `FastLogisticRegression` | 50,000 samples, 50 epochs | 106.461 ms | 0.491 ms | 101,895,252 rows/s Predict |
| `ResidualLogisticRegression` | 50,000 samples, `L2=25.0`, L-BFGS (15 iters) | 10.739 ms | 5.984 ms | 4,655,884 rows/s Fit (2,416.2 KB); 8,356,313 rows/s Predict (88 B); 98.59% train acc |
| `ResidualLogisticRegression.PredictProbability` | Single-row loop (100,000 calls) | — | 0.0214 us/row | 0.0 B/op allocated |
| `FastGradientBoostedClassifier` | 50,000 samples, 40 trees, `maxDepth=3`, `numLeaves=7`, `maxBins=64` | 284.996 ms | 46.236 ms | 175,441 rows/s Fit (4.25 MB); 1,081,399 rows/s Predict (0 B); 88.44% train acc |
| `FastGradientBoostedClassifier.PredictRawMargin` | Single-row loop (100,000 calls) | — | 0.2069 us/row | 0.0 B/op allocated |
| `FastPCA` | 100,000 samples, 8 -> 3 components | 2.069 ms | 1.931 ms | 51,778,595 rows/s Transform |

---

## 4. Histogram GBDT, LinearTreeSHAP & Extended Suite (`Windows 11 x64`)

| Workload | Configuration / Backend | Elapsed Time | Notes / Speedup |
| :--- | :--- | ---: | :--- |
| `FastGradientBoostedClassifier` | 150,000 rows, `D=16`, 30 trees, `L=31` (`GpuTarget.Cpu`) | 685.89 ms | Zen 5 AVX-512 histogram subtraction |
| `FastGradientBoostedClassifier` | 150,000 rows, `D=16`, 30 trees, `L=31` (`GpuTarget.Nvidia`) | **515.16 ms** | **1.33x faster than 16T CPU** (`gbdt_hist_fp32`) |
| `FastGradientBoostedClassifier` | 150,000 rows, `D=16`, 30 trees, `L=31` (`GpuTarget.Amd`) | 778.57 ms | Radeon 890M COv5 `.hsaco` |
| `TreeShapExplainer.ExplainRow` | 10,000 calls on `150k x 16` GBDT | 60.094 us/row | **0.0 B/op** heap allocations |
| `TreeShapExplainer.Explain` (Batch 20k) | `Cpu` / `Nvidia` / `Amd` | 91.54 / **17.53** / 245.44 ms | **5.22x speedup on RTX 4060** (`treeshap_leaf_fp32`) |
| `ElasticNetRegression` (Lasso) | 20,000 rows, `D=128` (GAP vs Dense) | 27.44 / 13.31 ms | Active features = 3 |
| `Hdbscan` | 2,500 rows, `D=8` (`minClusterSize=15`, CPU) | 47.36 ms | Exact Mutual-Reachability MST + stability |
| `IsolationForest` (Extended `extensionLevel=2`) | 2,500 rows, `D=8`, 100 trees (Fit + Score) | 73.80 ms | Hyperplane splits |
| `RandomizedPCA` | 20,000 rows, `D=128 -> 16` (`q=2`) | 298.42 ms | HMT randomized subspace iteration |

---

## 5. Histogram Kernel Microbenchmark (`1,000,000` Samples, 256 Bins)

| Implementation | Time / Call | Throughput | Speedup vs Scalar |
| :--- | ---: | ---: | ---: |
| Scalar Accumulation Loop | 1.077 ms | 928,849,221 elems/s | 1.00x |
| `HistogramKernels.BuildHistogram` (4-Way Unrolled) | 0.704 ms | 1,419,609,636 elems/s | 1.53x |

---

## 6. Apple Silicon M6 — ARM64 NEON & Metal 4 (`Apple11`) Benchmarks (`v2.1.0`)

### Cross-Machine Fleet K-Means CPU SIMD (`50k x 10`)

| Machine | CPU / Backend | `KMeans.Fit` (`50k x 10`) | `KMeans.Predict` Throughput | Notes |
| :--- | :--- | ---: | ---: | :--- |
| **Apple M6** (`macOS 27.3`, 32 GiB UMA) | 12C ARM64 NEON (`AdvSimd.Arm64`) | **`5.24 ms`** | **`383.4 M/s`** (`0.130 ms`) | **#1 across 5-host fleet** (peak `410.8 M/s`, `3.04x` faster than #2) |
| **MinisForum64** (6900HX 8C/16T, Win11) | Zen 3+ AVX2 | `6.57 ms` | `126.0 M/s` (`0.40 ms`) | #2 fleet host |
| **Beast** (R5 5500 6C/12T, Win11) | Zen 3 AVX2 | `7.83 ms` | `94.2 M/s` (`0.53 ms`) | — |
| **Host Laptop** (HX 370 12C/24T, Win11) | Zen 5 AVX-512 | `8.87 ms` | `109.9 M/s` (`0.46 ms`) | — |
| **EVO-X1 Fedora** (HX 370 12C/24T, Linux) | Zen 5 AVX-512 | `13.61 ms` | `82.0 M/s` (`0.61 ms`) | — |

### Metal 4 GPU Compute Kernels (`MetalMlBackend`, Zero-Copy UMA)

| Kernel | Shape | Warmup / Iters | Median | Mean | p95 | Primary Throughput | Secondary |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `gbdt_hist_fp32` | `N=65,536, bins=256` | 5 / 30 | `0.1299 ms` | `0.1302 ms` | `0.1506 ms` | **`504.51 M rows/s`** | `6.559 GB/s` |
| `kmeans_assign_fp32` | `N=65,536, K=32, D=64` | 5 / 25 | `0.5147 ms` | `0.7224 ms` | `1.4584 ms` | **`127.33 M pts/s`** | `32.60 GB/s` |
| `kmeans_reduce_fp32` | `N=65,536, K=32, D=64` | 5 / 25 | `0.5358 ms` | `0.5444 ms` | `0.6100 ms` | **`122.31 M pts/s`** | `31.31 GB/s` |
| `knn_dist_sq_fp32` | `Nq=256, Nc=65,536, D=64` | 3 / 20 | `8.0188 ms` | `8.1192 ms` | `8.8539 ms` | **`2,092.24 M pairs/s`** | `267.81 GFLOPS` |

*Note: `knn_dist_sq_fp32` uses `Nq=256` against `Nc=65,536` to avoid allocating a `16 GiB` full pairwise matrix.*
