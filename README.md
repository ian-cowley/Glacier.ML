![Glacier.ML Banner](assets/banner.jpg)

# Glacier.ML

[![CI](https://github.com/ian-cowley/Glacier.ML/actions/workflows/publish-nuget.yml/badge.svg)](https://github.com/ian-cowley/Glacier.ML/actions/workflows/publish-nuget.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)
[![Glacier Ecosystem](https://img.shields.io/badge/Glacier-Ecosystem-0891b2.svg)](https://github.com/ian-cowley/Glacier.Ecosystem)

`Glacier.ML` (`v2.1.0`) brings modern classical & tabular machine learning directly into C# and .NET 10+ with Native AOT zero-reflection execution, SIMD AVX-512/AVX2/ARM64 NEON vectorization, and honest multi-vendor NVIDIA CUDA, AMD ROCm/HIP, and Apple Metal 4 (`Apple11`) hardware acceleration:

- **Histogram GBDT (`FastGradientBoostedClassifier`, `FastGradientBoostedRegressor`):** Zero-copy quantile binning, AVX-512/NEON histogram subtraction, LightGBM GOSS & Exclusive Feature Bundling (EFB), optimal $O(K \log K)$ categorical splits, CatBoost-style symmetric (oblivious) trees, learned `NaN` missing-value branch routing, multiclass softmax, L2/Huber/Quantile Pinball objectives, and CUDA/HIP/Metal histogram kernels (`gbdt_hist_fp32`).
- **Multi-GPU Backends (`GpuMlAccelerator`, `CudaMlBackend`, `HipMlBackend`, `MetalMlBackend`):** Bare-metal NVIDIA CUDA PTX, AMD ROCm/HIP COv5 `.hsaco` (`gfx1100`, `gfx1150`, `gfx1200/1201`, `gfx90a`, `gfx942`, `gfx950`), and Apple Silicon Metal 4 (`Apple11` zero-copy `MTLResourceStorageModeShared` UMA) via `Glacier.Gpu` (`v2.1.0`), plus `DualGpu` workload sharding. Explicit `Nvidia`/`Amd`/`Metal`/`DualGpu` requests fail loudly if unavailable—never masking silent CPU fallback.
- **Explainability, Linear & Calibration:** Exact `0.0 B/op` polynomial `LinearTreeSHAP` (`TreeShapExplainer`, CPU + GPU batch `treeshap_leaf_fp32`), `PermutationImportance`, `OrderedTargetEncoder`, `ElasticNetRegression` (Ridge/Lasso/ElasticNet with GAP safe screening), `MultiClassLogisticRegression`, `QuantileLinearRegression`, L-BFGS `FastLogisticRegression`, and `ResidualLogisticRegression`.
- **Pipelines, HPO & Unsupervised ML:** Zero-reflection `MlPipeline<TModel>`, `KFold`/`StratifiedKFold`/`TimeSeriesSplit` CV, `HalvingSearchCV` & `BayesianTpeSearch`, `SimpleImputer`, `RobustScaler`, `OrdinalEncoder`, `KMeans` / `MiniBatchKMeans`, `Hdbscan`, `IsolationForest` (axis + Extended EIF), `RandomizedPCA`, `Umap`, `TSne`, and AOT `GlacierModelSerializer`.

![Glacier.ML Overview](assets/overview.jpg)

## Quick Start

Install from NuGet:

```bash
dotnet add package Glacier.ML
```

Train a histogram GBDT classifier with `LinearTreeSHAP` explanations and device-resident CUDA/HIP K-Means:

```csharp
using Glacier.ML.Clustering;
using Glacier.ML.Core;
using Glacier.ML.Explainability;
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

var gbdt = new FastGradientBoostedClassifier(
    nEstimators: 60, maxDepth: 4, numLeaves: 15, learningRate: 0.05,
    regLambda: 1.0, regAlpha: 0.0, minChildSamples: 20,
    subsample: 0.85, colsampleByTree: 0.85, maxBins: 64,
    earlyStoppingRounds: 10, seed: 42,
    growthMode: TreeGrowthMode.LeafWise, enableGoss: true, enableEfb: true,
    target: GpuTarget.Auto);
gbdt.Fit(features, targets);

var explainer = new TreeShapExplainer(gbdt);
double[] shapRow = new double[8];
explainer.ExplainRow(features.GetRowSpan(0), shapRow); // 0.0 B/op heap allocations

var kmeans = new KMeans(k: 8, maxIterations: 20, target: GpuTarget.Auto);
kmeans.Fit(features);
```

Zero-copy training from a `Glacier.Polaris` `DataFrame` (including `CategoricalSeries`, `EnumSeries`, `BooleanSeries`, `DecimalSeries`):

```csharp
using Glacier.ML.Interop;
using Glacier.Polaris;

var gbdt = df.FitGradientBoostedClassifier("label", ["f1", "f2", "tier"], nEstimators: 100);
var forest = df.FitRandomForest("label", ["f1", "f2", "f3"], numTrees: 100, maxDepth: 8);
var clusters = df.FitKMeans(["x", "y"], k: 8);
var pca = df.FitPCA(["f1", "f2", "f3"], nComponents: 2);
```

## Key Capabilities

| Area | Estimators & Tools | Mechanics |
| :--- | :--- | :--- |
| **Tabular Interop & Pipelines** | `FeatureMatrix`, `PolarisExtensions`, `MlPipeline<TModel>`, `SimpleImputer`, `StandardScaler`, `RobustScaler`, `MinMaxScaler`, `OneHotEncoder`, `OrdinalEncoder`, `OrderedTargetEncoder` | Zero-copy `ReadOnlyMemory<float>[]` over non-null Polaris columns; AOT-safe pipelines & CV/HPO |
| **Trees & GBDT** | `FastGradientBoostedClassifier`, `FastGradientBoostedRegressor`, `FastDecisionTree`, `FastDecisionTreeRegressor`, `FastRandomForest`, `FastRandomForestRegressor` | AVX-512/NEON histogram subtraction, GOSS, EFB, $O(K \log K)$ categorical splits, learned `NaN`, symmetric trees, CUDA/HIP/Metal |
| **Explainability & Linear** | `TreeShapExplainer`, `PermutationImportance`, `ElasticNetRegression`, `MultiClassLogisticRegression`, `QuantileLinearRegression`, `FastLinearRegression`, `FastLogisticRegression`, `ResidualLogisticRegression` | `0.0 B/op` LinearTreeSHAP (+ GPU batch), GAP safe screening, Cholesky/Jacobi, L-BFGS |
| **Unsupervised & Multi-GPU** | `KMeans`, `MiniBatchKMeans`, `Hdbscan`, `IsolationForest` (EIF), `FastPCA`, `RandomizedPCA`, `Umap`, `TSne`, `GlacierModelSerializer` | Device-resident CUDA PTX, AMD ROCm/HIP `.hsaco`, Apple Metal 4 UMA (`MetalMlBackend`), and DualGpu sharding; zero-reflection binary/JSON save/load |

## Benchmarks (`v2.1.0`)

Measured in `Release` on Windows 11 (`AMD Ryzen AI 9 HX 370`, `NVIDIA GeForce RTX 4060 Laptop GPU` `sm_89`, `AMD Radeon 890M` `gfx1150`) and macOS 27.3 (`Apple M6` 12C ARM64 NEON, 12-core Metal 4 `Apple11`, `32 GiB` UMA):

| Workload | Configuration | Fit / Train | Predict / Batch | Throughput / Notes |
| :--- | :--- | ---: | ---: | :--- |
| `KMeans` (Apple M6 ARM64 NEON) | 50k samples, D=10 | **5.24 ms** | **0.130 ms** | **383.4 M/s** Predict (#1 across 5-host fleet; `3.04x` faster than #2) |
| `KMeans` (CPU AVX-512) | 1M samples, D=8, K=8, 10 iters | 98.381 ms | — | 101.6M samples/s |
| `KMeans` (CPU / CUDA / HIP / DualGpu) | 100k samples, D=8, K=8, 20 iters | 21.16 / 25.51 / 475.63 / 188.10 ms | 0.67 / 1.62 / 10.34 / 9.93 ms | Device-resident E/M kernels |
| `MetalMlBackend` (`gbdt_hist_fp32`) | Apple M6 Metal 4 (`N=65,536, bins=256`) | 0.130 ms | — | **504.51 M rows/s** (`6.559 GB/s` UMA) |
| `MetalMlBackend` (`kmeans_assign` / `reduce`) | Apple M6 Metal 4 (`N=65,536, K=32, D=64`) | 0.515 / 0.536 ms | — | **127.33 / 122.31 M pts/s** (`32.60 / 31.31 GB/s`) |
| `MetalMlBackend` (`knn_dist_sq_fp32`) | Apple M6 Metal 4 (`Nq=256, Nc=65,536, D=64`) | 8.019 ms | — | **2,092.24 M pairs/s** (`267.81 GFLOPS`) |
| `FastGradientBoostedClassifier` (v2) | 150k samples, D=16, 30 trees, L=31 | 685.89 ms (CPU) / **515.16 ms** (RTX 4060) / 778.57 ms (890M) | — | RTX 4060 beats 16T Zen 5 |
| `LinearTreeSHAP` | `ExplainRow` & 20k Batch | — | 60.09 us/row (`0.0 B/op`) | 20k Batch: 91.54 ms (CPU) / **17.53 ms** (RTX 4060, **5.22x**) |
| `FastRandomForest` / `ElasticNet` | 50k x 8 (20t) / 20k x 128 Lasso | 132.165 ms / 27.44 ms | 52.285 ms (`0.527 us` row) | `0.0 B/op` row inference |
| `HDBSCAN` / `Extended IsolationForest` / `RandomizedPCA` | 2.5k x 8 / 2.5k x 8 / 20k x 128->16 | 47.36 / 73.80 / 298.42 ms | — | Exact MST + EIF + HMT SVD |

Reproduce with `dotnet run --project benchmarks/Glacier.ML.Benchmarks/Glacier.ML.Benchmarks.csproj -c Release`, or see [Benchmarks](docs/benchmarks.md) for all configurations.

## Go Deeper

- [Tutorial 01: Getting Started](docs/tutorials/01_getting_started.md) — train a classifier and clusterer from scratch and from a Polaris DataFrame
- [User Manual](docs/manual.md) — `FeatureMatrix`, preprocessing, Histogram GBDT, TreeSHAP, pipelines, HPO, unsupervised estimators, serialization, and GPU targeting
- [Architecture](docs/architecture.md) — memory layouts, SIMD kernels, CUDA/HIP dispatch, and flat tree nodes
- [Benchmarks](docs/benchmarks.md), [Changelog](CHANGELOG.md), and [Demo App](samples/Glacier.ML.Demo/Glacier.ML.Demo.csproj)

## Part of the Glacier Ecosystem

`Glacier.ML` plugs classical machine learning directly into the [Glacier Ecosystem](https://github.com/ian-cowley/Glacier.Ecosystem):

- [Glacier.Polaris](https://github.com/ian-cowley/Glacier.Polaris) — zero-copy `DataFrame` source for `ToFeatureMatrix` and `Fit*` extensions
- [Glacier.Gpu](https://github.com/ian-cowley/Glacier.Gpu) — bare-metal CUDA, AMD ROCm/HIP, and Apple Metal 4 driver dispatch backing `GpuMlAccelerator`
- [Glacier.Sci](https://github.com/ian-cowley/Glacier.Sci) — statistics, signal transforms, and optimization primitives
- [Glacier.Data](https://github.com/ian-cowley/Glacier.Data) — deep-learning data loaders and training loops for neural models

## Credits & Support

Created by **Ian Cowley** — **[Glacier Software](https://glaciersoftware.dev/)** · MIT License ([LICENSE](LICENSE))  
Developed with Antigravity (Google DeepMind) and Claude.

- **Website & Docs:** [glaciersoftware.dev](https://glaciersoftware.dev/)
- **All Repositories:** [github.com/ian-cowley](https://github.com/ian-cowley)
- **GitHub Sponsors:** [github.com/sponsors/ian-cowley](https://github.com/sponsors/ian-cowley)
- **Buy Me a Coffee:** [buymeacoffee.com/glaciersoftware](https://buymeacoffee.com/glaciersoftware)
