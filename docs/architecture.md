# Glacier.ML Architecture

`Glacier.ML` pairs cache-aligned in-memory matrix layouts with hardware-specific SIMD and bare-metal CUDA kernels so classical estimators train without Python marshaling or per-prediction heap allocations.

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
    FM --> Pre["StandardScaler / MinMaxScaler / OneHotEncoder"]
    FM --> Lin["FastLinearRegression / FastLogisticRegression / ResidualLogisticRegression / FastPCA"]
    FM --> Tree["FastDecisionTree / FastRandomForest / FastGradientBoostedClassifier (Flat Node Array)"]
    FM --> KM["KMeans (D=2, D=3, Arbitrary D)"]
    KM -->|GpuTarget.Cpu / Auto| SIMD["KMeansKernels (AVX-512 / AVX2 / NEON)"]
    KM -->|GpuTarget.Nvidia / Auto| CUDA["GpuMlAccelerator (PTX + Persistent Ring Buffer)"]
```

---

## Memory Layouts (`FeatureMatrix`)

- **Row-major pinned (`GC.AllocateArray<float>(..., pinned: true)`):** Optimal for algorithms that read full feature vectors per sample (`KMeans` arbitrary $D$, `FastRandomForest` `PredictRow`, row-major `StandardScaler` streaming).
- **Columnar zero-copy (`ReadOnlyMemory<float>[]`):** Wraps `Glacier.Polaris` `Series<float>` buffers directly without transposing rows. Column-oriented training paths (`FastDecisionTree.BuildTreeInPlaceColumnar`, columnar Gram accumulation in `FastLinearRegression` and `FastPCA`, columnar `KMeans`) iterate sequentially down each column to keep hardware prefetchers saturated.
- **Null isolation:** `PolarisExtensions.ToFeatureMatrix` checks `ValidityMask.HasNulls` up front. Non-null `float` columns incur zero copies; nullable columns materialize a sanitized copy according to `PolarisNullHandling`.

---

## CPU SIMD Kernels

1. **K-Means (`KMeansKernels`):**
   - Low-dimensional fast paths for `D = 2` and `D = 3` unroll Euclidean distance across `Vector256` / `Vector128` centroid registers.
   - `PredictBatchDecomposed` precomputes $\|c_k\|^2$ (`CentroidNormsSq`) and uses triangle-inequality / dot-product decomposition for higher dimensions.
2. **Linear Algebra, Regularization & L-BFGS (`LinearKernels`, `SymmetricEigenSolver`, `ResidualLogisticRegression`):**
   - `FastLinearRegression` and `FastPCA` accumulate Gram/covariance sums in `double` precision to prevent catastrophic cancellation in float32, then solve via Cholesky factorization or fall back to a Cyclic Jacobi eigensolver (`SymmetricEigenSolver.SolveDescending`) for rank-deficient inputs.
   - `ResidualLogisticRegression` standardizes selected rows into a contiguous `float[]` buffer once, evaluates the offset log-loss objective and gradient in parallel (`n >= 16,384`), and converges via two-loop L-BFGS with Armijo backtracking.
3. **Histogram Tree Splitting & GBDT (`HistogramKernels`, `SplitFinder`, `FastGradientBoostedClassifier`):**
   - `FastDecisionTree` and `FastRandomForest` discretize continuous features into 256 bins (`byte[]`) and evaluate Gini impurity splits across flat sample-index partitions so `FastRandomForest` never allocates sub-matrices during bootstrap sampling.
   - `FastGradientBoostedClassifier` builds per-column quantile bin thresholds once (sampling up to `65,536` rows per column), accumulates first- and second-order Newton gradients (`grad`, `hess`), applies L1 soft-thresholding (`_regAlpha`) and L2 leaf damping (`_regLambda`) via leaf-wise best-first splitting, and optionally truncates to `BestIteration` via validation log-loss early stopping.
   - Trained trees in all tree models pack into contiguous `DecisionTreeNode[]` arrays (value struct with feature index, threshold, left/right child indices, or leaf value) for `0.0 B/op` single-row traversal.

---

## Bare-Metal NVIDIA CUDA Offload (`GpuMlAccelerator`)

When `GpuTarget.Nvidia` (or `GpuTarget.Auto` with large batches) is selected and `nvcuda.dll` / `libcuda.so` initializes cleanly:

- `KernelCompiler.NormalizePtxDirectives` targets the runtime SM architecture (`sm_XX`) and loads embedded PTX (`GpuMlKernels.PtxSource`).
- `GpuMlStreamContext` pools reusable pinned host staging buffers, device allocations, and CUDA streams across calls (`RentContext` / `ReturnContext`).
- For low-latency vector ops (`VectorAdd`, `VectorFma`), `GpuMlAccelerator` reuses a `PersistentRingBuffer` over unified device-mapped memory via `Glacier.Gpu.Engine` (`NvidiaSassEngine`), deterministically torn down on `AppDomain.CurrentDomain.ProcessExit` or `ShutdownRingBuffer()`.
