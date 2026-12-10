![Glacier.ML Banner](assets/banner.jpg)

# Glacier.ML

[![CI](https://github.com/ian-cowley/Glacier.ML/actions/workflows/dotnet.yml/badge.svg)](https://github.com/ian-cowley/Glacier.ML/actions/workflows/dotnet.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)
![NativeAOT](https://img.shields.io/badge/NativeAOT-Compatible-brightgreen.svg)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)

`Glacier.ML` is a native C# machine learning library for .NET 10+. It runs classical supervised and unsupervised algorithms directly on pinned 2D feature matrices or zero-copy `Glacier.Polaris` DataFrame columns, with multi-core CPU SIMD vectorization and optional bare-metal NVIDIA CUDA offload for K-Means clustering and vector arithmetic.

---

## Install

```bash
dotnet add package Glacier.ML
```

Or build from source:

```bash
git clone https://github.com/ian-cowley/Glacier.ML.git
cd Glacier.ML
dotnet test Glacier.ML.slnx -c Release
```

---

## Quick Start

Train and evaluate directly on a `FeatureMatrix`:

```csharp
using Glacier.ML.Clustering;
using Glacier.ML.Core;
using Glacier.ML.Trees;

using var features = new FeatureMatrix(rows: 10_000, cols: 8);
float[] targets = new float[10_000];
var rng = new Random(42);

for (int r = 0; r < 10_000; r++)
{
    float sum = 0f;
    for (int c = 0; c < 8; c++)
    {
        float val = (float)rng.NextDouble() * 100f;
        features.SetValue(r, c, val);
        sum += val;
    }
    targets[r] = sum > 400f ? 1.0f : 0.0f;
}

var forest = new FastRandomForest(numTrees: 50, maxDepth: 8);
forest.Fit(features, targets);

float[] predictions = new float[10_000];
forest.Predict(features, predictions);
Console.WriteLine($"Accuracy: {Metrics.Accuracy(targets, predictions):P2}");

var kmeans = new KMeans(k: 8, maxIterations: 20, target: GpuTarget.Auto);
kmeans.Fit(features);
```

Zero-copy training directly from a `Glacier.Polaris` `DataFrame`:

```csharp
using Glacier.ML.Interop;
using Glacier.Polaris;

// Non-null float columns share Polaris Series memory directly without copying
var forest = df.FitRandomForest("label", ["f1", "f2", "f3"], numTrees: 100, maxDepth: 8);
var clusters = df.FitKMeans(["x", "y"], k: 8);
var pca = df.FitPCA(["f1", "f2", "f3"], nComponents: 2);
```

---

## What You Can Do

- **Zero-Copy Tabular Interop:** Wrap pinned row-major `float[]` buffers, unmanaged native pointers, or non-null `Glacier.Polaris` `Series<float>` columns in `FeatureMatrix` (`PolarisNullHandling` lets you throw on nulls or materialize `0.0f` / `NaN` sentinels).
- **Preprocessing & Encoding:** Standardize with `StandardScaler` (`z = (x - u) / s`), rescale with `MinMaxScaler`, and encode integer or string categories via `OneHotEncoder`.
- **Tree Ensembles & GBDT:** Train binary `FastDecisionTree`, multi-threaded `FastRandomForest`, and shallow histogram Newton gradient-boosted `FastGradientBoostedClassifier` models (with `initScores`, L1/L2 leaf regularization, subsampling, and early stopping) using flat `DecisionTreeNode` arrays for `0.0 B/op` single-row inference.
- **Linear Models & Decomposition:** Solve Ordinary Least Squares and Ridge regression (`FastLinearRegression`) using double-precision normal equations + Cholesky/Jacobi fallback, fit binary `FastLogisticRegression` or base-logit-offset `ResidualLogisticRegression` (L-BFGS), and extract orthogonal principal components with `FastPCA`.
- **Hardware-Accelerated Clustering:** Fit `KMeans` (`k-means++` initialization, Lloyd iterations, and batched assignment) across AVX-512 / AVX2 CPU cores or NVIDIA CUDA (`GpuTarget.Nvidia` / `GpuTarget.Auto`).

---

## Platform & Compatibility

- **Runtime:** .NET 10 (`net10.0`), Native AOT compatible (`IsAotCompatible=true`).
- **CPU Acceleration:** AVX-512F, AVX2/FMA, and `Vector128` (SSE / ARM64 NEON) intrinsics via `System.Runtime.Intrinsics`.
- **GPU Acceleration:** Direct PTX offload via `Glacier.Gpu` (`nvcuda.dll` / `libcuda.so`) for `KMeans` assignment and `GpuMlAccelerator` persistent ring-buffer vector ops (`VectorAdd`, `VectorFma`). Operations implemented solely on CPU SIMD (`FastLinearRegression`, `FastLogisticRegression`, `FastPCA`, `FastDecisionTree`, `FastRandomForest`) throw `NotSupportedException` if forced to `GpuTarget.Nvidia`; `GpuTarget.Amd` and `GpuTarget.DualGpu` are reserved enum values and currently unsupported.

---

## Benchmarks

Measured in `Release` on Windows 11 with an AMD Ryzen AI 9 HX 370 (AVX-512) and NVIDIA GeForce RTX 4060 Laptop GPU (`8 GB` VRAM, `sm_89`). Reproduce with `dotnet run --project benchmarks/Glacier.ML.Benchmarks/Glacier.ML.Benchmarks.csproj -c Release`:

| Workload | Configuration | Fit / Train | Batch Predict / Transform | Throughput |
| :--- | :--- | ---: | ---: | ---: |
| `KMeans` (CPU AVX-512) | 1M samples, D=8, K=8, 10 iters | 105.624 ms | — | 94,675,184 samples/s |
| `KMeans` (CPU vs RTX 4060) | 100k samples, D=8, K=8, 20 iters | 25.498 ms / 18.087 ms | 0.560 ms / 0.432 ms | 178.5M / 231.5M rows/s |
| `FastRandomForest` | 50k samples, D=8, 20 trees, depth 6 | 103.799 ms | 31.158 ms | 1,604,724 rows/s (`0.252 us` single) |
| `FastLinearRegression` | 100k samples, D=8 | 1.382 ms | 0.374 ms | 267,379,679 rows/s |
| `FastLogisticRegression` | 50k samples, D=8, 50 epochs | 34.787 ms | 0.197 ms | 254,452,926 rows/s |
| `ResidualLogisticRegression` | 50k samples, D=8, L2=25.0, L-BFGS | 9.892 ms | 3.735 ms | 13,386,522 rows/s (`0.0117 us` single) |
| `FastGradientBoostedClassifier` | 50k samples, D=8, 40 trees, depth 3 | 132.786 ms | 24.424 ms | 2,047,167 rows/s (`0.0935 us` single) |
| `FastPCA` | 100k samples, D=8 -> 3 components | 1.192 ms | 1.480 ms | 67,585,834 rows/s |

See [the full benchmark suite](docs/benchmarks.md) for all configurations and `--bdn` BenchmarkDotNet instructions.

---

## Documentation

- [User Manual](docs/manual.md) — Complete API reference for `FeatureMatrix`, preprocessing, estimators, Polaris interop, and GPU targeting
- [Architecture](docs/architecture.md) — Memory layouts, SIMD kernels, CUDA ring-buffer dispatch, and tree storage
- [Benchmarks](docs/benchmarks.md) — Hardware specification, reproduction commands, and full Release results
- [Changelog](CHANGELOG.md) — Version history and release notes

---

## License & Credits

Licensed under the [MIT License](LICENSE).

Developed by Ian Cowley, Antigravity (Google DeepMind) and Claude.
