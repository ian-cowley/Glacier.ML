# Glacier.ML Architecture

`Glacier.ML` (`v2.1.0`) pairs cache-aligned in-memory matrix layouts with hardware-specific SIMD and multi-vendor NVIDIA CUDA, AMD ROCm/HIP, and Apple Silicon Metal 4 kernels (via `Glacier.Gpu 2.1.0`) so classical and tabular estimators train and explain without Python marshaling or per-prediction heap allocations.

---

## High-Level Data Flow

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {
  'background': '#0f1014',
  'primaryColor': '#181a20',
  'primaryTextColor': '#e5e7eb',
  'primaryBorderColor': '#06b6d4',
  'lineColor': '#8b93a3',
  'secondaryColor': '#131419',
  'tertiaryColor': '#1e2028',
  'fontFamily': 'Inter, Segoe UI, sans-serif'
}}}%%
flowchart LR
    Polaris["Glacier.Polaris DataFrame"] -->|ToFeatureMatrix zero-copy| FM["FeatureMatrix (Row-Major Pinned or Columnar)"]
    Raw["float[] / float*"] --> FM
    FM --> Pre["SimpleImputer / StandardScaler / RobustScaler / OrderedTargetEncoder / MlPipeline"]
    FM --> Lin["FastLinearRegression / ElasticNetRegression / FastLogisticRegression / MultiClassLogisticRegression / RandomizedPCA"]
    FM --> Tree["GbdtCoreEngine (BinnedFeatureStore) / FastRandomForest / TreeShapExplainer"]
    FM --> Unsup["KMeans / MiniBatchKMeans / Hdbscan / IsolationForest / Umap / TSne"]
    Tree -->|GpuTarget.Cpu / Auto| SIMD["AVX-512 Histogram Subtraction & LinearTreeSHAP"]
    Tree -->|GpuTarget.Nvidia / Amd / Metal / DualGpu| GPU["GpuMlAccelerator / CudaMlBackend / HipMlBackend / MetalMlBackend (Glacier.Gpu 2.1.0)"]
    Unsup -->|GpuTarget.Nvidia / Amd / Metal / DualGpu| GPU
```

---

## Memory Layouts (`FeatureMatrix`)

- **Row-major pinned (`GC.AllocateArray<float>(..., pinned: true)`):** Stationary layout for row-major scans (`KMeans`, `FastRandomForest.PredictRow`, `IsolationForest.ScoreRow`, `TreeShapExplainer.ExplainRow`).
- **Columnar zero-copy (`ReadOnlyMemory<float>[]`):** Wraps non-null `Glacier.Polaris` `Series<float>` buffers directly without copying (`CategoricalSeries`, `EnumSeries`, `BooleanSeries`, and `DecimalSeries` are supported cleanly).
- **Null isolation:** `PolarisExtensions.ToFeatureMatrix` checks `ValidityMask.HasNulls` up front and applies `PolarisNullHandling` (`Throw`, `ReplaceWithZero`, `ReplaceWithNaN`).

---

## CPU SIMD Kernels & Tree Engine

1. **K-Means & Manifold/Anomaly Kernels (`KMeansKernels`, `Hdbscan`, `IsolationForest`, `Umap`, `TSne`):**
   - Low-dimensional fast paths for `D = 2` and `D = 3` unroll Euclidean distance across `Vector256` / `Vector128` centroid registers; `PredictBatchDecomposed` precomputes $\|c_k\|^2$ (`CentroidNormsSq`).
   - `Hdbscan` computes Mutual-Reachability MSTs and GLOSH outlier scores; `IsolationForest` supports standard and Extended EIF hyperplane splits (`0.0 B/op` `ScoreRow`).
2. **Linear Algebra, GAP Screening, L-BFGS & Randomized SVD:**
   - `FastLinearRegression` and `FastPCA` accumulate Gram/covariance sums in `double` precision and solve via Cholesky or Cyclic Jacobi (`SymmetricEigenSolver.SolveDescending`).
   - `ElasticNetRegression` adds GAP safe screening (`useSafeScreening: true`); `MultiClassLogisticRegression`, `QuantileLinearRegression`, `FastLogisticRegression`, and `ResidualLogisticRegression` share L-BFGS solvers; `RandomizedPCA` implements HMT randomized SVD for wide matrices.
3. **Histogram GBDT (`GbdtCoreEngine`, `BinnedFeatureStore`) & `TreeShapExplainer`:**
   - `FastGradientBoostedClassifier` and `FastGradientBoostedRegressor` share `BinnedFeatureStore` (`0..254` bins + `MissingBin = 255` for `NaN`), AVX-512 histogram subtraction, LightGBM GOSS & Exclusive Feature Bundling (EFB), $O(K \log K)$ Fisher categorical splits, `TreeGrowthMode.SymmetricOblivious`, learned `NaN` branch routing (`DefaultLeft`), and `BinaryLogLoss`/`MultiClassSoftmax`/`SquaredError`/`Huber`/`QuantilePinball` objectives.
   - Trained trees pack into contiguous `DecisionTreeNode[]` arrays for `0.0 B/op` `PredictRawMargin(ReadOnlySpan<float>)`; `TreeShapExplainer` provides `0.0 B/op` polynomial `LinearTreeSHAP` (`ExplainRow`).
4. **Zero-Reflection Pipelines, HPO & AOT Serialization:**
   - `MlPipeline<TModel>`, `CrossValidator` (`KFold`, `StratifiedKFold`, `TimeSeriesSplit`), `HyperparameterSearch` (`HalvingSearchCV`, `BayesianTpeSearch`), and `GlacierModelSerializer` compile cleanly with `IsAotCompatible` and `EnableTrimAnalyzer`.

---

## NVIDIA CUDA, AMD ROCm/HIP & Apple Metal 4 Backends (`Glacier.Gpu 2.1.0`)

`CudaMlBackend`, `HipMlBackend`, `MetalMlBackend`, and `GpuMlAccelerator` target `Glacier.Gpu 2.1.0` (`CuDriver`, `AmdRdnaEngine`/`HipDriver`, and `MetalDriver.NativeRuntime`) with embedded PTX (`glacier_ml_kernels.ptx`), AMD COv5 HSACO (`glacier_ml_kernels.hsaco` for `gfx1100`, `gfx1150`, `gfx1200`, `gfx1201`, `gfx90a`, `gfx942`, `gfx950`), and runtime-compiled Metal Shading Language kernels over zero-copy `MTLResourceStorageModeShared` UMA:

- Device-resident `KMeans` E/M loops and `DualGpu` workload sharding.
- GPU GBDT histograms (`gbdt_hist_fp32`), GPU k-NN distances (`knn_dist_sq_fp32`), GPU batch TreeSHAP (`treeshap_leaf_fp32`, `5.22x` speedup on RTX 4060 for 20k batch), and `PersistentRingBuffer` vector ops (`VectorAdd`, `VectorFma`).
- Explicit `GpuTarget.Nvidia`, `GpuTarget.Amd`, `GpuTarget.Metal`, and `GpuTarget.DualGpu` requests fail loudly with `PlatformNotSupportedException` / `NotSupportedException` when requested hardware is absent rather than silently falling back to CPU.
