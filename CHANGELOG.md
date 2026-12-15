# Changelog

All notable changes to `Glacier.ML` are documented here.

## v2.0.1

- Updated upstream `Glacier.Gpu` NuGet dependency to `2.0.0`.
- Refreshed `docs/architecture.md`, `docs/manual.md`, `docs/benchmarks.md`, and `docs/tutorials/01_getting_started.md` for `v2.0` dual CUDA/HIP backends, Histogram GBDT, `LinearTreeSHAP`, pipelines/HPO, and `2.0.0` dependencies.

## v2.0.0

- **Honest Dual NVIDIA CUDA + AMD ROCm/HIP Backends (`CudaMlBackend`, `HipMlBackend`, `GpuMlAccelerator`):**
  - Compiled dual PTX (`glacier_ml_kernels.ptx`) and AMD COv5 HSACO (`glacier_ml_kernels.hsaco` targeting `gfx1100`, `gfx1150`, `gfx1200`, `gfx1201`, `gfx90a`, `gfx942`, `gfx950`) kernels via `Glacier.Gpu` (`CuDriver` + `AmdRdnaEngine`/`HipDriver`) with 64-bit indexing and Wave32/Wave64 safety.
  - Added device-resident GPU `KMeans` E/M loops, `DualGpu` workload sharding, GPU GBDT histograms (`gbdt_hist_fp32`), GPU k-NN distances (`knn_dist_sq_fp32`), and GPU batch TreeSHAP (`treeshap_leaf_fp32`).
  - Explicit `GpuTarget.Nvidia`, `GpuTarget.Amd`, and `GpuTarget.DualGpu` fail loudly when unavailable or failing—never silently falling back to CPU.
- **Histogram GBDT & Trees (`FastGradientBoostedClassifier`, `FastGradientBoostedRegressor`, `GbdtCoreEngine`):**
  - Upgraded to `BinnedFeatureStore`, AVX-512 histogram subtraction, LightGBM GOSS and Exclusive Feature Bundling (EFB), optimal $O(K \log K)$ Fisher categorical splits, CatBoost-style symmetric (oblivious) trees (`TreeGrowthMode.SymmetricOblivious`), and learned `NaN` branch routing (`DefaultLeft`).
  - Added multiclass softmax (`MultiClassSoftmax`), L2 (`SquaredError`), `Huber`, and `QuantilePinball` objectives, zero-alloc `PredictRawMargin(ReadOnlySpan<float>)`, `OrderedTargetEncoder`, `FastDecisionTreeRegressor`, and `FastRandomForestRegressor` (ExtraTrees + OOB $R^2$ score).
  - Preserved all v1.2.0 `FastGradientBoostedClassifier` signatures.
- **Explainability, Linear, Pipelines, HPO & Unsupervised ML:**
  - Added `TreeShapExplainer` (`0.0 B/op` polynomial `LinearTreeSHAP` + GPU batch offload) and `PermutationImportance`.
  - Added `LbfgsSolver`, `ElasticNetRegression` (Ridge/Lasso/ElasticNet with GAP safe screening), `MultiClassLogisticRegression`, `QuantileLinearRegression`, and L-BFGS + class-weight options on `FastLogisticRegression`.
  - Added `SimpleImputer`, `RobustScaler`, `OrdinalEncoder`, zero-reflection `MlPipeline<TModel>`, `CrossValidator` (`KFold`, `StratifiedKFold`, `TimeSeriesSplit`, `CrossValidate`), and `HyperparameterSearch` (`HalvingSearchCV`, `BayesianTpeSearch`).
  - Added `MiniBatchKMeans`, `Hdbscan`, `IsolationForest` (axis + Extended EIF), `RandomizedPCA`, `Umap`, `TSne`, expanded `Metrics`, `PolarisExtensions` support for `CategoricalSeries`/`EnumSeries`/`BooleanSeries`/`DecimalSeries`, and AOT-safe `GlacierModelSerializer`.

## v1.2.0

- **Residual Logistic Regression (`ResidualLogisticRegression`):** Added L2-regularized binary logistic regression trained via L-BFGS with Armijo backtracking line search on top of fixed per-sample base logit offsets (`baseLogit`).
- **Histogram Newton GBDT (`FastGradientBoostedClassifier`):** Added shallow regularized histogram Newton Gradient Boosted Decision Tree binary classifier supporting per-sample `initScores`, quantile binning, L1/L2 leaf regularization, row/feature subsampling, and validation early stopping.

## v1.1.2

- Aligned `Glacier.Gpu` (`1.3.0`) and `Glacier.Polaris` (`1.2.7`) package dependencies.

## v1.1.1

- Added `Vector256` and `Vector128` SIMD K-Means centroid distance kernels for `D = 2` and `D = 3`.
- Fixed feature subsampling decorrelation across `FastRandomForest` trees.
- Aligned `Glacier.Gpu` and `Glacier.Polaris` package dependencies.

## v1.1.0

- Added explicit `PolarisNullHandling` policy (`Throw`, `ReplaceWithZero`, `ReplaceWithNaN`) in `PolarisExtensions.ToFeatureMatrix`.
- Added bare-metal NVIDIA CUDA PTX K-Means offload and `GpuMlAccelerator` persistent ring-buffer vector operations (`VectorAdd`, `VectorFma`).
- Added double-precision Cyclic Jacobi fallback (`SymmetricEigenSolver.SolveDescending`) for rank-deficient inputs in `FastLinearRegression` and `FastPCA`.
