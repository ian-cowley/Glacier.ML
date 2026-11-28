# Glacier.ML User Manual

This manual documents the public API in `Glacier.ML` as implemented in `src/Glacier.ML`.

---

## 1. Feature Storage (`FeatureMatrix`)

`Glacier.ML.Core.FeatureMatrix` implements `IDisposable` and provides three memory layouts behind a unified API (`Rows`, `Columns`, `FeatureNames`, `IsColumnar`, `IsNative`):

1. **Managed pinned row-major allocation:** `new FeatureMatrix(int rows, int cols, string[]? featureNames = null)` uses `GC.AllocateArray<float>(rows * cols, pinned: true)` so the array stays stationary during unsafe pointer arithmetic and CUDA transfers.
2. **Wrapped existing row-major array:** `new FeatureMatrix(float[] data, int rows, int cols, string[]? featureNames = null)` wraps a caller-owned managed array without copying.
3. **Zero-copy columnar slices:** `new FeatureMatrix(ReadOnlyMemory<float>[] columns, string[]? featureNames = null)` (or writable `Memory<float>[]`) points directly at column buffers such as `Glacier.Polaris` `Series<float>`.
4. **Native pointer ownership:** Constructors taking `float* nativeData` wrap unmanaged allocations with an optional `ownsNative` flag or `IDisposable` owner.

Common accessors:

- `GetValue(row, col)` / `SetValue(row, col, value)`
- `GetRow(rowIndex)` / `CopyRowTo(rowIndex, destination)` / `GetRowSpan(rowIndex)`
- `GetColumn(colIndex)` / `GetColumnMemory(colIndex)` / `CopyColumn(colIndex, destination)`

Always call `Dispose()` (or `using var matrix = ...`) when the matrix owns native memory or large pinned buffers.

---

## 2. Polaris DataFrame Interop (`PolarisExtensions`)

`Glacier.ML.Interop.PolarisExtensions` converts `Glacier.Polaris.DataFrame` columns into `FeatureMatrix` instances and provides one-line model fitting extensions:

```csharp
using Glacier.ML.Core;
using Glacier.ML.Interop;
using Glacier.Polaris;

using FeatureMatrix x = df.ToFeatureMatrix(PolarisNullHandling.ReplaceWithZero, "age", "income", "score");
```

Supported `PolarisNullHandling` modes:

| Enum Value | Behavior on `ValidityMask.HasNulls` |
| :--- | :--- |
| `PolarisNullHandling.Throw` *(default)* | Throws `InvalidOperationException` reporting null count |
| `PolarisNullHandling.ReplaceWithZero` | Materializes a copy with null positions replaced by `0.0f` |
| `PolarisNullHandling.ReplaceWithNaN` | Materializes a copy with null positions replaced by `float.NaN` |

Supported Polaris column types: `Series<float>` (zero-copy when non-null), `Series<double>`, `Series<int>`, and `Series<long>`.

Convenience extension methods:

- `df.FitRandomForest(targetColumn, featureColumns, numTrees = 100, maxDepth = 8, subsampleRatio = 0.8f, nullHandling = PolarisNullHandling.Throw)`
- `df.FitKMeans(featureColumns, k = 8, maxIterations = 100, target = GpuTarget.Auto, nullHandling = PolarisNullHandling.Throw)`
- `df.FitPCA(featureColumns, nComponents = 2, target = GpuTarget.Auto, nullHandling = PolarisNullHandling.Throw)` (plus overloads accepting `PolarisNullHandling` before column names)

---

## 3. Preprocessing & Encoding

### `StandardScaler`

Removes column means and scales to unit variance (`z = (x - u) / s`) using double-precision SIMD accumulation during `Fit(FeatureMatrix)`. When a column's standard deviation is `<= 1e-8f`, a safe scale of `1.0f` is stored to avoid division by zero.

```csharp
using Glacier.ML.Preprocessing;

var scaler = new StandardScaler();
scaler.Fit(matrix);
scaler.Transform(matrix); // in-place for row-major or writable columnar FeatureMatrix

float[] singleOut = new float[matrix.Columns];
scaler.TransformRow(singleInputRow, singleOut);
```

### `MinMaxScaler`

Rescales each feature column to `[0, 1]` via `(x - min) / (max - min)`:

```csharp
var minMax = new MinMaxScaler();
minMax.Fit(matrix);
minMax.Transform(matrix);
minMax.TransformRow(singleInputRow, singleOut);
```

### `OneHotEncoder`

Encodes categorical `int` or `string?` arrays into columns of a `FeatureMatrix` starting at `startCol`:

```csharp
var encoder = new OneHotEncoder();
encoder.Fit(categoryStrings.AsSpan());
using var encoded = new FeatureMatrix(categoryStrings.Length, encoder.NumCategories);
encoder.Transform(categoryStrings.AsSpan(), encoded, startCol: 0);
```

---

## 4. Linear & Decomposition Estimators

### `FastLinearRegression` (OLS & Ridge)

Solves Ordinary Least Squares (`alpha = 0.0f`) or L2-regularized Ridge Regression (`alpha > 0.0f`) using double-precision normal equations (`X^T X` solved via Cholesky with Symmetric Cyclic Jacobi pseudoinverse fallback).

```csharp
using Glacier.ML.Linear;

var ols = new FastLinearRegression(alpha: 0.0f, fitIntercept: true, target: GpuTarget.Auto);
ols.Fit(features, targets);
ols.Predict(features, predictions);
float yHat = ols.PredictRow(singleSample);
```

Properties: `Weights`, `Intercept`, `Alpha`, `FitIntercept`, `Target`, `NFeatures`.

### `FastLogisticRegression`

Binary classifier (`target > 0.5f` -> `1.0f`, else `0.0f`) trained with multi-core batch gradient descent (`rows >= 1024`) or sequential SGD (`rows < 1024`) on SIMD CPU.

```csharp
var clf = new FastLogisticRegression(
    learningRate: 0.05f,
    epochs: 50,
    l2Regularization: 0.001f,
    target: GpuTarget.Auto);

clf.Fit(features, targets);
clf.Predict(features, predictions);        // 0.0f or 1.0f class labels
float p = clf.PredictProbability(row);   // Sigmoid probability in (0, 1)
float label = clf.PredictRow(row);
```

### `FastPCA`

Principal Component Analysis using double-precision centered covariance accumulation and a Symmetric Cyclic Jacobi eigensolver (`SymmetricEigenSolver.SolveDescending`).

```csharp
using Glacier.ML.Decomposition;

var pca = new FastPCA(nComponents: 3, target: GpuTarget.Auto);
pca.Fit(features);

float[] reduced = new float[features.Rows * pca.NComponents];
pca.Transform(features, reduced);

float[] reconstructed = new float[features.Rows * pca.NFeatures];
pca.InverseTransform(reduced, reconstructed, features.Rows);
```

Inspect `pca.Components`, `pca.Mean`, `pca.ExplainedVariance`, and `pca.ExplainedVarianceRatio`.

---

## 5. Trees & Ensembles

### `FastDecisionTree`

Binary classification tree stored as a flat array of `DecisionTreeNode` structs:

```csharp
using Glacier.ML.Trees;

var tree = new FastDecisionTree(maxDepth: 6, minSamplesSplit: 2);
tree.Fit(features, targets);
tree.Predict(features, predictions);
float yHat = tree.PredictRow(singleSample);
float yCol = tree.PredictRowColumnar(columnarFeatures, rowIndex: 0);
```

### `FastRandomForest`

Multi-threaded bootstrap-aggregated ensemble with $\sqrt{p}$ feature subsampling per tree:

```csharp
var forest = new FastRandomForest(
    numTrees: 100,
    maxDepth: 8,
    minSamplesSplit: 2,
    subsampleRatio: 0.8f);

forest.Fit(features, targets);
forest.Predict(features, predictions);
float label = forest.PredictRow(singleSample);
float prob = forest.PredictProbability(singleSample);
```

---

## 6. Clustering (`KMeans`) & `GpuTarget`

`Glacier.ML.Clustering.KMeans` uses deterministic `k-means++` initialization (seed `42`) followed by Lloyd assignment and centroid updates:

```csharp
using Glacier.ML.Clustering;

var kmeans = new KMeans(k: 8, maxIterations: 100, tolerance: 1e-4f, target: GpuTarget.Auto);
kmeans.Fit(features);

int[] assignments = new int[features.Rows];
kmeans.Predict(features, assignments); // or pass explicit GpuTarget override
int cluster = kmeans.PredictRow(singleSample);
```

### Hardware Target Support Matrix (`GpuTarget`)

| Class | `Auto` | `Cpu` | `Nvidia` | `Amd` / `DualGpu` |
| :--- | :--- | :--- | :--- | :--- |
| `KMeans` | CPU SIMD or CUDA when beneficial | Multi-core AVX-512 / AVX2 / NEON | Bare-metal CUDA PTX offload | Throws `NotSupportedException` |
| `FastLinearRegression`, `FastLogisticRegression`, `FastPCA` | CPU SIMD | Multi-core CPU SIMD | Throws `NotSupportedException` | Throws `NotSupportedException` |
| `FastDecisionTree`, `FastRandomForest` | CPU multi-threaded | CPU multi-threaded | N/A | N/A |

Direct low-level CUDA helpers are available on `Glacier.ML.Compute.GpuMlAccelerator`: `ComputeGramMatrix`, `ProjectFeatures`, `AssignClustersGpu`, `VectorAdd`, `VectorFma`, `GetRingBuffer()`, and `ShutdownRingBuffer()`.

---

## 7. Evaluation Metrics (`Metrics`)

`Glacier.ML.Core.Metrics` provides vectorized evaluation metrics over `ReadOnlySpan<float>`:

- `Metrics.Accuracy(actual, predicted)` — Classification accuracy (`> 0.5f` thresholding)
- `Metrics.MeanSquaredError(actual, predicted)` — Regression MSE
- `Metrics.R2Score(actual, predicted)` — Coefficient of determination ($R^2$)
