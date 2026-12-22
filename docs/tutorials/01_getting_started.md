# Tutorial 01: Getting Started with Glacier.ML

This tutorial walks through training a histogram gradient-boosted classifier (`v2.1.0`, targeting `Glacier.Gpu 2.1.0` and `Glacier.Polaris`), computing `0.0 B/op` `LinearTreeSHAP` explanations, and clustering a `Glacier.Polaris` `DataFrame` without copying float columns.

## Prerequisites

- [.NET 10 SDK](https://dotnet.microsoft.com/download)

## Step 1: Create a Project and Install Glacier.ML

```bash
dotnet new console -n MlQuickstart
cd MlQuickstart
dotnet add package Glacier.ML
```

If working inside a local clone:

```bash
dotnet add reference ../Glacier.ML/src/Glacier.ML/Glacier.ML.csproj
```

## Step 2: Train a Gradient-Boosted Classifier and Explain Predictions

Build a pinned `FeatureMatrix`, standardize features with `StandardScaler`, train `FastGradientBoostedClassifier`, and explain a row with `TreeShapExplainer`:

```csharp
using Glacier.ML.Core;
using Glacier.ML.Explainability;
using Glacier.ML.Preprocessing;
using Glacier.ML.Trees;

using var raw = new FeatureMatrix(rows: 2_000, cols: 4);
float[] labels = new float[2_000];
var rng = new Random(42);

for (int r = 0; r < 2_000; r++)
{
    float signal = 0f;
    for (int c = 0; c < 4; c++)
    {
        float v = (float)(rng.NextDouble() * 2.0 - 1.0);
        raw.SetValue(r, c, v);
        signal += v;
    }
    labels[r] = signal > 0f ? 1f : 0f;
}

var scaler = new StandardScaler();
using FeatureMatrix scaled = scaler.FitTransform(raw);

var gbdt = new FastGradientBoostedClassifier(nEstimators: 30, maxDepth: 3, learningRate: 0.1);
gbdt.Fit(scaled, labels);

float[] preds = new float[2_000];
gbdt.Predict(scaled, preds);
Console.WriteLine($"Train Accuracy: {Metrics.Accuracy(labels, preds):P2}");

double margin = gbdt.PredictRawMargin(scaled.GetRowSpan(0));
Console.WriteLine($"Row 0 raw margin: {margin:F4}");

var explainer = new TreeShapExplainer(gbdt);
double[] shap = new double[4];
explainer.ExplainRow(scaled.GetRowSpan(0), shap);
```

## Step 3: Cluster a `Glacier.Polaris` DataFrame Zero-Copy

Non-null `Float32Series` columns in a `Glacier.Polaris` `DataFrame` wrap directly into `FeatureMatrix` without copying:

```csharp
using Glacier.ML.Interop;
using Glacier.Polaris;
using Glacier.Polaris.Data;

using var df = new DataFrame(new ISeries[]
{
    new Float32Series("x", new[] { 0.1f, 0.2f, 5.1f, 5.2f }),
    new Float32Series("y", new[] { 0.0f, 0.1f, 5.0f, 5.3f })
});

var kmeans = df.FitKMeans(["x", "y"], k: 2);
Console.WriteLine($"Fitted {kmeans.K} centroids.");
```

Run `dotnet run -c Release`, or try the bundled demo (`dotnet run --project samples/Glacier.ML.Demo/Glacier.ML.Demo.csproj -c Release`).

## Next Steps

- Continue to [Tutorial 02: Glacier.ML v2.0 Deep Dive](02_v2_deep_dive.md) for GOSS/EFB/Oblivious GBDT, `0 B/op` `TreeShapExplainer`, `MlPipeline`, HPO, `GlacierModelSerializer`, and `GpuTarget` rules.
- Read the [User Manual](../manual.md) for `FastGradientBoostedRegressor`, `MlPipeline<TModel>`, `CrossValidator`, `HyperparameterSearch`, `Hdbscan`, `IsolationForest`, and `GpuTarget` flags.
- Inspect [Architecture](../architecture.md) for `BinnedFeatureStore`, `GbdtCoreEngine`, `CudaMlBackend`, `HipMlBackend`, and `MetalMlBackend` (`Glacier.Gpu 2.1.0`).
- Check [Benchmarks](../benchmarks.md) for `v2.1.0` AVX-512, ARM64 NEON, RTX 4060 CUDA, Radeon 890M ROCm/HIP, and Apple M6 Metal 4 measurements.
