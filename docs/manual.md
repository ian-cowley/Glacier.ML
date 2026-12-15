# Glacier.ML User Manual (`v2.0.1`)

This manual documents the public API in `Glacier.ML` (`v2.0.1`, targeting `Glacier.Gpu 2.0.0` and `Glacier.Polaris`) as implemented in `src/Glacier.ML`.

---

## 1. Feature Storage (`FeatureMatrix`)

`Glacier.ML.Core.FeatureMatrix` implements `IDisposable` and provides three memory layouts behind a unified API (`Rows`, `Columns`, `FeatureNames`, `IsColumnar`, `IsNative`):

1. **Managed pinned row-major allocation:** `new FeatureMatrix(int rows, int cols, string[]? featureNames = null)` uses `GC.AllocateArray<float>(rows * cols, pinned: true)` so the array stays stationary during unsafe pointer arithmetic and GPU transfers.
2. **Wrapped existing row-major array:** `new FeatureMatrix(float[] data, int rows, int cols, string[]? featureNames = null)` wraps a caller-owned managed array without copying.
3. **Zero-copy columnar slices:** `new FeatureMatrix(ReadOnlyMemory<float>[] columns, string[]? featureNames = null)` (or writable `Memory<float>[]`) points directly at column buffers such as `Glacier.Polaris` `Series<float>`.
4. **Native pointer ownership:** Constructors taking `float* nativeData` wrap unmanaged allocations with an optional `ownsNative` flag or `IDisposable` owner.

Common accessors: `GetValue(row, col)`, `SetValue(row, col, value)`, `GetRow(rowIndex)`, `CopyRowTo(rowIndex, destination)`, `GetRowSpan(rowIndex)`, `GetColumn(colIndex)`, `GetColumnMemory(colIndex)`, and `CopyColumn(colIndex, destination)`.

---

## 2. Polaris DataFrame Interop (`PolarisExtensions`)

`Glacier.ML.Interop.PolarisExtensions` converts `Glacier.Polaris.DataFrame` columns into `FeatureMatrix` instances and provides one-line model fitting extensions:

```csharp
using Glacier.ML.Core;
using Glacier.ML.Interop;
using Glacier.Polaris;

using FeatureMatrix x = df.ToFeatureMatrix(PolarisNullHandling.ReplaceWithNaN, "age", "income", "tier");
int[] categoricalIdx = df.ExtractCategoricalIndices("age", "income", "tier");
```

Supported `PolarisNullHandling` modes: `Throw` *(default)*, `ReplaceWithZero`, `ReplaceWithNaN`.

Supported Polaris column types: `Series<float>` *(zero-copy when non-null)*, `Series<double>`, `Series<int>`, `Series<long>`, `Series<short>`, `Series<uint>`, `Series<byte>`, `BooleanSeries`, `DecimalSeries`, `CategoricalSeries` *(integer codes)*, and `EnumSeries`.

Convenience extension methods:

- `df.FitGradientBoostedClassifier(targetColumn, featureColumns, ...)` *(auto-detects `CategoricalSeries`/`EnumSeries` indices)*
- `df.FitGradientBoostedRegressor(targetColumn, featureColumns, ...)`
- `df.FitRandomForest(targetColumn, featureColumns, ...)`
- `df.FitLinearRegression(targetColumn, featureColumns, ...)`
- `df.FitLogisticRegression(targetColumn, featureColumns, ...)`
- `df.FitKMeans(featureColumns, k = 8, maxIterations = 100, target = GpuTarget.Auto, ...)`
- `df.FitPCA(featureColumns, nComponents = 2, target = GpuTarget.Auto, ...)`

---

## 3. Preprocessing & Encoding (`Glacier.ML.Preprocessing`)

- **`SimpleImputer`:** Imputes `float.NaN` column-wise via `ImputeStrategy.Mean`, `Median`, `MostFrequent`, or `Constant`.
- **`StandardScaler`:** Zero-mean, unit-variance `(x - mean) / std` with SIMD accumulation.
- **`RobustScaler`:** Outlier-resistant `(x - median) / IQR` using configurable quantiles (`0.25f`, `0.75f`).
- **`MinMaxScaler`:** Rescales columns to `[0, 1]`.
- **`OneHotEncoder`:** Binary indicator encoding for `int` / `string?` categories.
- **`OrdinalEncoder`:** Maps `string?` / `int` categories to contiguous integer indices with configurable `unknownValue`.
- **`OrderedTargetEncoder`:** CatBoost-style permutation-ordered target encoding with smoothing to eliminate target leakage.

---

## 4. Linear & Decomposition Estimators

- **`FastLinearRegression`:** OLS (`alpha = 0f`) and Ridge (`alpha > 0f`) via double-precision Gram/Cholesky with Symmetric Jacobi pseudoinverse fallback.
- **`ElasticNetRegression`:** Ridge (`l1Ratio = 0`), Lasso (`l1Ratio = 1`), and ElasticNet coordinate descent with GAP safe feature screening (`useSafeScreening: true`).
- **`FastLogisticRegression`:** Binary logistic regression supporting `LogisticSolver.GradientDescent` and `LogisticSolver.Lbfgs` plus `positiveClassWeight`.
- **`MultiClassLogisticRegression`:** L2-regularized multinomial softmax logistic regression solved via L-BFGS.
- **`QuantileLinearRegression`:** Smoothed L-BFGS linear regression for Quantile (Pinball) and Huber losses.
- **`ResidualLogisticRegression`:** L2-regularized binary logistic regression trained on top of fixed per-sample `baseLogits` via L-BFGS with Armijo backtracking line search.
- **`FastPCA` & `RandomizedPCA`:** Exact covariance + Cyclic Jacobi PCA (`FastPCA`) and Halko-Martinsson-Tropp randomized SVD (`RandomizedPCA`) for wide matrices (`D >= 256`).

---

## 5. Trees, Histogram GBDT & Explainability

### `FastGradientBoostedClassifier` & `FastGradientBoostedRegressor`

Histogram Newton GBDT engines sharing `BinnedFeatureStore` (`0..254` thresholds + reserved `MissingBin = 255` for `NaN`):

- **Objectives (`GbdtObjective`):** `BinaryLogLoss`, `MultiClassSoftmax`, `SquaredError`, `Huber`, `QuantilePinball`.
- **Tree Growth (`TreeGrowthMode`):** `LeafWise` *(LightGBM-style best-first)* and `SymmetricOblivious` *(CatBoost-style shared level splits)*.
- **Histogram GBDT Features:** AVX-512 histogram subtraction, LightGBM **GOSS** (`enableGoss`), **EFB** sparse column bundling (`enableEfb`), optimal $O(K \log K)$ Fisher **categorical splits** (`categoricalFeatures`), **learned `NaN` routing** (`DefaultLeft`), validation early stopping, `0.0 B/op` `PredictRawMargin(ReadOnlySpan<float>)`, and NVIDIA CUDA / AMD ROCm/HIP `gbdt_hist_fp32` histogram kernels.

### `FastDecisionTree`, `FastRandomForest`, `FastDecisionTreeRegressor`, `FastRandomForestRegressor`

Flat contiguous tree node arrays with Hoare partitioning, regression variance splits, optional ExtraTrees randomized thresholds (`useExtraTrees: true`), and Out-of-Bag accuracy / $R^2$ (`computeOobScore: true`).

### `TreeShapExplainer` & `PermutationImportance`

```csharp
using Glacier.ML.Explainability;

var explainer = new TreeShapExplainer(gbdt); // also supports FastGradientBoostedRegressor, FastRandomForest, FastDecisionTree
double[] shap = new double[features.Columns];
explainer.ExplainRow(features.GetRowSpan(0), shap); // 0.0 B/op allocation; ExpectedValue + sum(shap) == margin

double[] batchShap = new double[features.Rows * features.Columns];
explainer.Explain(features, batchShap, GpuTarget.Auto); // CPU SIMD or CUDA/HIP treeshap_leaf_fp32

double[] permImp = PermutationImportance.Compute(gbdt, features, targets, (yt, yp) => Metrics.Accuracy(yt, yp));
```

---

## 6. Pipelines, Cross-Validation & Hyperparameter Search

- **`MlPipeline<TModel>`:** Reflection-free typed pipeline chaining any number of `ITransformer` steps (`SimpleImputer`, `RobustScaler`, `StandardScaler`, `MinMaxScaler`) into an `IEstimator<TModel>`.
- **`CrossValidator`:** `KFold`, `StratifiedKFold`, `TimeSeriesSplit`, and `CrossValidate<TModel>` returning fold scores and out-of-fold predictions.
- **`HyperparameterSearch`:** `HalvingSearchCV` (multi-fidelity Successive Halving / ASHA) and `BayesianTpeSearch` (Tree-structured Parzen Estimator) over `ParameterSpace` (`AddFloat`, `AddInt`, `AddChoice`).

---

## 7. Clustering, Anomaly Detection & Manifold Learning

- **`KMeans` & `MiniBatchKMeans`:** Deterministic `k-means++` (`seed`, `nInit`, `Inertia`), CPU AVX-512/AVX2/NEON, and device-resident NVIDIA CUDA / AMD ROCm/HIP / Dual-GPU E/M execution.
- **`Hdbscan`:** Density-based clustering via GPU/CPU k-NN core distances, Mutual-Reachability MST, stability cluster extraction, and GLOSH outlier scores.
- **`IsolationForest`:** Standard (`extensionLevel = 0`, `0.0 B/op` `ScoreRow`) and Extended Isolation Forest (`extensionLevel >= 1` hyperplane splits).
- **`Umap` & `TSne`:** GPU-accelerated k-NN/pairwise distances + low-dimensional embeddings (`FitTransform`).

---

## 8. Hardware Target Matrix (`GpuTarget`) & Serialization

Explicit GPU targets (`Nvidia`, `Amd`, `DualGpu`) **always** run on the requested GPU hardware and **throw immediately** (`PlatformNotSupportedException` / `NotSupportedException`) if unavailable or incompatible—never silently falling back to CPU.

| Component | `Auto` | `Cpu` | `Nvidia` (CUDA PTX) | `Amd` (ROCm/HIP `.hsaco`) | `DualGpu` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `KMeans` | CPU SIMD / CUDA / HIP | Multi-core AVX-512/AVX2 | Device-resident CUDA E/M | Device-resident HIP E/M | CUDA + HIP sharded E/M |
| `FastGradientBoostedClassifier` / `Regressor` | CPU (`<100k`) / CUDA / HIP | AVX-512 histogram sub | `gbdt_hist_fp32` | `gbdt_hist_fp32` | Supported (CUDA hist) |
| `TreeShapExplainer.Explain` | CPU / CUDA / HIP | Parallel LinearTreeSHAP | `treeshap_leaf_fp32` | `treeshap_leaf_fp32` | CUDA + HIP sharded |
| `Hdbscan` / `Umap` / `TSne` | CPU / CUDA / HIP | Multi-core k-NN | `knn_dist_sq_fp32` | `knn_dist_sq_fp32` | CUDA k-NN |
| `GpuMlAccelerator.VectorAdd` / `VectorFma` | RingBuffer / HIP / SIMD | Vector512 / Vector256 | Persistent RingBuffer / PTX | HIP COv5 HSACO | 50/50 CUDA + HIP split |
| Linear / PCA / Forests / EIF | CPU SIMD / parallel | Multi-core CPU | Throws `NotSupportedException` | Throws `NotSupportedException` | Throws `NotSupportedException` |

### `GlacierModelSerializer`

Native AOT-safe binary serialization (plus source-generated `ModelManifest` JSON) for `FastLinearRegression`, `FastLogisticRegression`, `ResidualLogisticRegression`, `FastDecisionTree`, `FastRandomForest`, `FastGradientBoostedClassifier`, `FastGradientBoostedRegressor`, and `KMeans`.

---

## 9. Evaluation Metrics (`Glacier.ML.Core.Metrics`)

- **Classification:** `Accuracy`, `LogLoss`, `MultiClassLogLoss`, `RocAuc`, `PrAuc`, `Precision`, `Recall`, `F1Score`, `ConfusionMatrix`
- **Regression:** `MeanSquaredError`, `Rmse`, `Mae`, `R2Score`, `PinballLoss`, `HuberLoss`
- **Clustering:** `SilhouetteScore`
