![Glacier.ML Banner](assets/banner.jpg)

# Glacier.ML

[![CI](https://github.com/ian-cowley/Glacier.ML/actions/workflows/publish-nuget.yml/badge.svg)](https://github.com/ian-cowley/Glacier.ML/actions/workflows/publish-nuget.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)
[![Glacier Ecosystem](https://img.shields.io/badge/Glacier-Ecosystem-0891b2.svg)](https://github.com/ian-cowley/Glacier.Ecosystem)

`Glacier.ML` brings classical machine learning—gradient-boosted trees, random forests, linear and logistic regression, PCA, and K-Means clustering—directly into C# and .NET 10+. You can train models over pinned feature arrays or zero-copy `Glacier.Polaris` DataFrame columns without serializing features out to Python.

Beneath the API, `FeatureMatrix` keeps non-null `Polaris` float columns contiguous in memory while `HistogramKernels`, `LinearKernels`, and `KMeansKernels` vectorize across AVX-512, AVX2/FMA, and ARM64 NEON intrinsics. Trained trees flatten into contiguous `DecisionTreeNode[]` arrays for `0.0 B/op` single-row inference, and `KMeans` optionally offloads directly to NVIDIA CUDA via `Glacier.Gpu`.

![Glacier.ML Overview](assets/overview.jpg)

## Quick Start

Install from NuGet:

```bash
dotnet add package Glacier.ML
```

Train a Random Forest classifier and K-Means clusterer on a `FeatureMatrix`, or call `Glacier.Polaris` extension methods directly:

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

Zero-copy training from a `Glacier.Polaris` `DataFrame`:

```csharp
using Glacier.ML.Interop;
using Glacier.Polaris;

var forest = df.FitRandomForest("label", ["f1", "f2", "f3"], numTrees: 100, maxDepth: 8);
var clusters = df.FitKMeans(["x", "y"], k: 8);
var pca = df.FitPCA(["f1", "f2", "f3"], nComponents: 2);
```

## Key Capabilities

| Area | Estimators & Tools | Mechanics |
| :--- | :--- | :--- |
| **Tabular Interop & Scaling** | `FeatureMatrix`, `PolarisExtensions`, `StandardScaler`, `MinMaxScaler`, `OneHotEncoder` | Zero-copy `ReadOnlyMemory<float>[]` over non-null Polaris columns |
| **Tree Ensembles & GBDT** | `FastDecisionTree`, `FastRandomForest`, `FastGradientBoostedClassifier` | 256-bin quantile histograms, Newton GBDT (`L1`/`L2`), `0.0 B/op` node arrays |
| **Linear & Decomposition** | `FastLinearRegression`, `FastLogisticRegression`, `ResidualLogisticRegression`, `FastPCA` | Double-precision Gram/Cholesky, Jacobi eigensolver, parallel L-BFGS |
| **Clustering & CUDA** | `KMeans` (`k-means++`, Lloyd), `GpuMlAccelerator` (`VectorAdd`, `VectorFma`) | AVX-512/AVX2/NEON CPU + NVIDIA PTX offload (`GpuTarget.Amd`/`DualGpu` unsupported) |

## Benchmarks

Measured in `Release` on Windows 11 with an AMD Ryzen AI 9 HX 370 (AVX-512) and NVIDIA GeForce RTX 4060 Laptop GPU (`8 GB`, `sm_89`):

| Workload | Configuration | Fit / Train | Batch Predict | Throughput |
| :--- | :--- | ---: | ---: | ---: |
| `KMeans` (CPU AVX-512) | 1M samples, D=8, K=8, 10 iters | 105.624 ms | — | 94.7M samples/s |
| `KMeans` (CPU vs RTX 4060) | 100k samples, D=8, K=8, 20 iters | 25.498 ms / 18.087 ms | 0.560 ms / 0.432 ms | 178.5M / 231.5M rows/s |
| `FastRandomForest` | 50k samples, D=8, 20 trees, depth 6 | 103.799 ms | 31.158 ms | 1.60M rows/s (`0.252 us` single) |
| `FastGradientBoostedClassifier` | 50k samples, D=8, 40 trees, depth 3 | 132.786 ms | 24.424 ms | 2.05M rows/s (`0.0935 us` single) |
| `FastLinearRegression` / `FastPCA` | 100k samples, D=8 | 1.382 ms / 1.192 ms | 0.374 ms / 1.480 ms | 267.4M / 67.6M rows/s |

Reproduce with `dotnet run --project benchmarks/Glacier.ML.Benchmarks/Glacier.ML.Benchmarks.csproj -c Release`, or see [Benchmarks](docs/benchmarks.md) for all configurations.

## Go Deeper

- [Tutorial 01: Getting Started](docs/tutorials/01_getting_started.md) — train a classifier and clusterer from scratch and from a Polaris DataFrame
- [User Manual](docs/manual.md) — `FeatureMatrix`, preprocessing, estimators, Polaris interop, and GPU targeting
- [Architecture](docs/architecture.md) — memory layouts, SIMD kernels, CUDA ring-buffer dispatch, and flat tree nodes
- [Benchmarks](docs/benchmarks.md), [Changelog](CHANGELOG.md), and [Demo App](samples/Glacier.ML.Demo/Glacier.ML.Demo.csproj)

## Part of the Glacier Ecosystem

`Glacier.ML` plugs classical machine learning directly into the [Glacier Ecosystem](https://github.com/ian-cowley/Glacier.Ecosystem):

- [Glacier.Polaris](https://github.com/ian-cowley/Glacier.Polaris) — zero-copy `DataFrame` source for `ToFeatureMatrix` and `Fit*` extensions
- [Glacier.Gpu](https://github.com/ian-cowley/Glacier.Gpu) — bare-metal CUDA driver dispatch backing `GpuMlAccelerator`
- [Glacier.Sci](https://github.com/ian-cowley/Glacier.Sci) — statistics, signal transforms, and optimization primitives
- [Glacier.Data](https://github.com/ian-cowley/Glacier.Data) — deep-learning data loaders and training loops for neural models

## Credits & Support

Created by **Ian Cowley** — **[Glacier Software](https://glaciersoftware.dev/)** · MIT License ([LICENSE](LICENSE))  
Developed with Antigravity (Google DeepMind) and Claude.

- **Website & Docs:** [glaciersoftware.dev](https://glaciersoftware.dev/)
- **All Repositories:** [github.com/ian-cowley](https://github.com/ian-cowley)
- **GitHub Sponsors:** [github.com/sponsors/ian-cowley](https://github.com/sponsors/ian-cowley)
- **Buy Me a Coffee:** [buymeacoffee.com/glaciersoftware](https://buymeacoffee.com/glaciersoftware)
