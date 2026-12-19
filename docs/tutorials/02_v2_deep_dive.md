# Tutorial 02: Glacier.ML v2.0 Deep Dive

This tutorial walks through `Glacier.ML` `v2.0` features: histogram GBDT options (`DefaultLeft`, GOSS, EFB, categorical bitsets, `SymmetricOblivious`), `0 B/op` `LinearTreeSHAP`, leakage-free `MlPipeline` and HPO, `GlacierModelSerializer`, and explicit `GpuTarget` honesty rules.

```mermaid
flowchart LR
    Raw["FeatureMatrix / Polaris"] --> Pipe["MlPipeline (Imputer + Scaler)"]
    Pipe --> Model["GBDT / ElasticNet / KMeans"]
    Model --> Shap["TreeShapExplainer (0 B/op)"]
    Model --> Ser["GlacierModelSerializer"]
    Model --> Gpu["Explicit GpuTarget (CUDA / HIP / DualGpu)"]
    style Raw fill:#181a20,stroke:#06b6d4,color:#e2e8f0
    style Pipe fill:#181a20,stroke:#06b6d4,color:#e2e8f0
    style Model fill:#0f1014,stroke:#06b6d4,color:#e2e8f0
    style Shap fill:#181a20,stroke:#06b6d4,color:#e2e8f0
    style Ser fill:#181a20,stroke:#06b6d4,color:#e2e8f0
    style Gpu fill:#181a20,stroke:#06b6d4,color:#e2e8f0
```

## 1. Histogram GBDT Edge Cases and Objectives

`FastGradientBoostedClassifier` and `FastGradientBoostedRegressor` share `GbdtCoreEngine` and `BinnedFeatureStore`. Missing `NaN` values map to `MissingBin = 255` and learn the higher-gain branch direction (`DefaultLeft`).

You can combine LightGBM-style GOSS (`enableGoss`), sparse column bundling (`enableEfb`), Fisher subset splits (`categoricalFeatures`), and CatBoost-style level-wise trees (`TreeGrowthMode.SymmetricOblivious`):

```csharp
using Glacier.ML.Core;
using Glacier.ML.Trees;

var gbdt = new FastGradientBoostedClassifier(
    nEstimators: 30,
    maxDepth: 4,
    numLeaves: 16,
    learningRate: 0.15,
    regLambda: 1.0,
    regAlpha: 0.0,
    minChildSamples: 10,
    subsample: 1.0,
    colsampleByTree: 1.0,
    maxBins: 64,
    earlyStoppingRounds: 0,
    seed: 42,
    numClasses: 2,
    growthMode: TreeGrowthMode.SymmetricOblivious,
    enableGoss: true,
    gossTopRate: 0.25,
    gossOtherRate: 0.15,
    enableEfb: true,
    target: GpuTarget.Cpu);

gbdt.Fit(matrix, labels, categoricalFeatures: new[] { 0 });
```

Pitfall: `enableEfb: true` bundles sparse mutually exclusive features together, so keep `enableEfb: false` if you pass raw high-cardinality integer categories and need untouched single-feature masks. For regression with outliers or uncertainty bands, switch `FastGradientBoostedRegressor` between `GbdtObjective.SquaredError`, `GbdtObjective.Huber`, and `GbdtObjective.QuantilePinball`.

## 2. Exact `0 B/op` LinearTreeSHAP

`TreeShapExplainer` flattens tree paths once at construction time, then evaluates Shapley values in `ExplainRow` with zero heap allocations:

```csharp
using Glacier.ML.Explainability;

var explainer = new TreeShapExplainer(gbdt);
double[] shap = new double[matrix.Columns];
explainer.ExplainRow(matrix.GetRowSpan(0), shap);

double margin = gbdt.PredictRawMargin(matrix.GetRowSpan(0));
double reconstructed = explainer.ExpectedValue + shap.Sum();
```

By the Shapley local accuracy axiom, `ExpectedValue + sum(shap)` matches `PredictRawMargin(row)`. For multi-class GBDT models (`numClasses > 2`), allocate `shap` with length `NumFeatures * NumClasses`; class `c` attributions live at `shap[c * NumFeatures .. (c + 1) * NumFeatures]` and sum with `ExpectedValues[c]` to the class raw margin.

## 3. Leakage-Free `MlPipeline`, Cross-Validation, and HPO

`MlPipeline<TModel>` copies the caller's `FeatureMatrix` into a mutable workspace during `Fit` and `Predict` instead of mutating your input buffers in place. That prevents a preprocessing step from quietly rewriting `NaN` sentinels behind your back:

```csharp
using Glacier.ML.ModelSelection;
using Glacier.ML.Pipelines;
using Glacier.ML.Preprocessing;
using Glacier.ML.Trees;

var pipeline = new MlPipeline<FastGradientBoostedClassifier>(
        new FastGradientBoostedClassifier(20, 3, 7, 0.15, 1.0, 0.0, 5, 1.0, 1.0, 32, 0, 42, target: GpuTarget.Cpu))
    .AddStep(new SimpleImputer(ImputeStrategy.Median))
    .AddStep(new StandardScaler());

pipeline.Fit(rawMatrix, labels);
```

Pair `MlPipeline` with `HyperparameterSearch.HalvingSearchCV` for multi-fidelity pruning or `HyperparameterSearch.BayesianTpeSearch` for sequential `ParameterSpace` tuning.

## 4. Sparse Linear Models, Density Clustering, and Serialization

- **`ElasticNetRegression` + `LbfgsSolver`:** Set `l1Ratio: 1.0f` for Lasso, `0.0f` for Ridge, or intermediate values for ElasticNet with GAP safe feature screening (`useSafeScreening: true`). `LbfgsSolver.Minimize` exposes the shared double-precision optimizer directly.
- **`Hdbscan`, `IsolationForest`, and `Umap`:** `Hdbscan` assigns `-1` to noise and computes GLOSH `OutlierScores`; `IsolationForest` scores rows in `0 B/op` (`extensionLevel: 0`) or via random hyperplanes (`extensionLevel >= 1`).
- **`GlacierModelSerializer`:** Saves and loads binary model files (`GLCR` header, format v2) plus source-generated JSON `ModelManifest` metadata without reflection.

## 5. Honest `GpuTarget` Contracts

`GpuTarget.Auto` picks CUDA or HIP when matrix sizes cross GPU launch thresholds and falls back to multi-core SIMD otherwise. Explicit targets (`GpuTarget.Nvidia`, `GpuTarget.Amd`, `GpuTarget.DualGpu`) treat missing drivers as an error (`PlatformNotSupportedException`), and CPU-only linear/forest classes throw `NotSupportedException` immediately rather than pretending your CPU cores grew Tensor Cores overnight.

## Next Steps

- Inspect [V2DeepUnitAndBoundaryTests.cs](../../tests/Glacier.ML.Tests/V2DeepUnitAndBoundaryTests.cs) for runnable `TreeShapExplainer` multi-class, GOSS/EFB, `LbfgsSolver`, and `GpuTarget` contract assertions.
- Review [Benchmarks](../benchmarks.md) for Zen 5 AVX-512, RTX 4060 CUDA, and Radeon 890M ROCm/HIP timings.
