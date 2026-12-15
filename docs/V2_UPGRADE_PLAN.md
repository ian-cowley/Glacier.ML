# Glacier.ML v2.0.0 Upgrade Plan (2026)

**Status:** Phase 1 Research & Architecture Blueprint  
**Target Package:** `Glacier.ML` (`net10.0`, `IsAotCompatible=true`, `TreatWarningsAsErrors=true`)  
**Reference Hardware:** AMD Ryzen AI 9 HX 370 (Zen 5, AVX-512), NVIDIA GeForce RTX 4060 Laptop GPU (`sm_89`, 8 GB), AMD Radeon 890M iGPU (`gfx1150`, RDNA 3.5 Wave32)

---

## 1. Executive Summary

`Glacier.ML` v1.2.0 delivers fast CPU SIMD linear algebra, k-means clustering, and a first-generation histogram Newton binary GBDT (`FastGradientBoostedClassifier`) directly over `Glacier.Polaris` columnar memory. That foundation is narrow. Tree models only support binary classification (`target > 0.5f`), GBDT lacks histogram subtraction, GOSS, EFB, categorical partitioning, symmetric trees, learned missing-value (`NaN`) routing, and GPU execution, and `FeatureMatrix`/`PolarisExtensions` throw on categorical, string, boolean, and wide integer/decimal Polaris columns. On the GPU side, `GpuMlAccelerator` compiles only a single 32-bit-indexed PTX kernel (`kmeans_assign_fp32`), throws `NotSupportedException` for `GpuTarget.Amd` and `GpuTarget.DualGpu`, and silently falls back to CPU execution even when the caller explicitly requests `GpuTarget.Nvidia` and a CUDA call fails.

This blueprint upgrades `Glacier.ML` from a narrow single-target toolkit into a production tabular ML engine on `.NET 10` Native AOT:

- **P0 (Core Correctness, Honest Hardware & GBDT Parity):** Fix silent `GpuTarget.Nvidia` CPU fallback bugs, implement dual NVIDIA CUDA (`CuDriver` / PTX+CUBIN) and AMD ROCm/HIP (`AmdRdnaEngine` / COv5 HSACO via `Glacier.Gpu`) backends, add histogram subtraction + learned `NaN` routing + multiclass/regression objectives (CrossEntropy, L2, Huber, Quantile/Pinball) + LightGBM GOSS/EFB/optimal categorical splits + CatBoost-style oblivious trees + ordered target encoding, eliminate heap allocations in GBDT/Polaris hot paths, and extend `PolarisExtensions` to ingest `CategoricalSeries` and `EnumSeries`.
- **P1 (Tabular Ecosystem, Explainability & Linear/Unsupervised Expansion):** Add exact polynomial-arithmetic `LinearTreeSHAP` + GPU batch TreeSHAP, `Pipeline` / `ColumnTransformer`, `KFold` / `StratifiedKFold` / `TimeSeriesSplit`, `HalvingSearchCV` / TPE Bayesian HPO, Ridge/Lasso/ElasticNet coordinate descent with GAP safe screening, multinomial L-BFGS logistic regression, `RandomizedPCA`, `IsolationForest` / `ExtendedIsolationForest`, `HDBSCAN`, and `UMAP` / `t-SNE`, plus AOT-safe model serialization and expanded `Metrics`.
- **P2 (Scale-Out & Advanced Kernels):** Out-of-core quantized binning (`ExtMem` style chunked sketching for datasets exceeding RAM/VRAM), dual-GPU `HeterogeneousEngine` bagging/HPO partitioning, GPU-accelerated `UMAP` / `HDBSCAN` NN-Descent graph construction, and isotonic/Platt probability calibration.

---

## 2. Deep Current-State Audit

All findings below are verified against the current `Glacier.ML` source, tests, benchmarks, and docs.

### 2.1 Build, Packaging & Native AOT Surface

| File | Verified State | Gaps & Friction |
| :--- | :--- | :--- |
| `src/Glacier.ML/Glacier.ML.csproj` (`L1–L35`) | Targets `net10.0`, `IsAotCompatible=true`, `AllowUnsafeBlocks=true`, `TreatWarningsAsErrors=true`, `LangVersion=preview`. Conditionally links local `Glacier.Polaris` / `Glacier.Gpu` or NuGet packages (`Directory.Packages.props` `L13–L14`: `Glacier.Gpu 1.5.0`, `Glacier.Polaris 1.2.7`). | Missing `<EnableTrimAnalyzer>true</EnableTrimAnalyzer>` (used in `Glacier.Gpu`/`Glacier.Inference`). `src/` has zero runtime reflection today, but `tests/` relies on reflection (`GetField("_data", NonPublic | Instance)` in `PolarisInteropTests.cs` `L124, L164`, `LinearModelTests.cs` `L78`, `LinearRegressionTests.cs` `L159`). `CHANGELOG.md` `L12` still lists `Glacier.Gpu (1.3.0)`. |
| `.github/workflows/publish-nuget.yml` (`L42`) | Runs `dotnet test ... --filter "Hardware!=Gpu"`. | GPU tests (`[Trait("Hardware", "Gpu")]`) never run in CI, and there are zero AMD HIP hardware tests anywhere. |

### 2.2 Core Memory & `Glacier.Polaris` Interop

| Component & Location | Current Behavior | Verified Limitations & Bugs |
| :--- | :--- | :--- |
| `FeatureMatrix` (`src/Glacier.ML/Core/FeatureMatrix.cs` `L11–L417`) | Supports pinned row-major `float[]` (`L71`), zero-copy `ReadOnlyMemory<float>[]` / writable `Memory<float>[]` columnar (`L93–L137`), and unmanaged `float*` (`L142–L162`). | `GetRow(int rowIndex)` (`L232–L251`) allocates `new float[_cols]` on every call when `IsColumnar` is true (`L239`). No representation for categorical columns (`uint` codes + cardinality metadata) or packed quantized `byte[]` feature stores. |
| `PolarisExtensions` (`src/Glacier.ML/Interop/PolarisExtensions.cs` `L15–L251`) | Converts `Series<float>` (zero-copy when `!ValidityMask.HasNulls`, `L76–L82`), `Series<double>`, `Series<int>`, `Series<long>` (`L90–L113`) with `PolarisNullHandling` (`Throw`, `ReplaceWithZero`, `ReplaceWithNaN`). | Rejects `CategoricalSeries`, `EnumSeries`, `Series<bool>`, `Series<byte>`, `Series<short>`, `Series<uint>`, `DecimalSeries`, and `TimeSeries` (`L116`). Only exposes `FitRandomForest`, `FitKMeans`, `FitPCA`. **Doc/code drift:** `docs/manual.md` `L50–L52` documents optional `subsampleRatio` and `nullHandling` parameters on `FitRandomForest`/`FitKMeans`/`FitPCA` that do not exist in `PolarisExtensions.cs` (`L136–L250`). |
| `IEstimator` / `IPredictor` / `ITransformer` (`src/Glacier.ML/Core/IEstimator.cs` `L8–L37`) | Defines single-target `float` contracts (`Fit`, `Predict`, `PredictRow`, `Transform`). | No `IPredictor<T>`, no `IProbabilisticClassifier` (`PredictProbabilities` / `PredictLogits`), no `IRegressor`, no `IMultiOutputPredictor`, no `ISampleWeightedEstimator`, and `FastGradientBoostedClassifier` does not implement `IEstimator` or `IPredictor` at all. |
| `Metrics` (`src/Glacier.ML/Core/Metrics.cs` `L11–L114`) | SIMD AVX-512/AVX2 `MeanSquaredError` (`L41–L84`); scalar `Accuracy` (`L17–L35`) and `R2Score` (`L90–L113`). | Missing `LogLoss`, `MultiClassLogLoss`, `RocAuc`, `PrAuc`, `F1Score`, `Precision`, `Recall`, `Mae`, `Rmse`, `PinballLoss`, `HuberLoss`, `SilhouetteScore`, and `ConfusionMatrix`. |

### 2.3 Trees, Histograms & GBDT

| Component & Location | Current Behavior | Verified Limitations & Gaps |
| :--- | :--- | :--- |
| `DecisionTreeNode` (`src/Glacier.ML/Trees/DecisionTreeNode.cs` `L8–L43`) | 24-byte `StructLayout(Sequential, Pack = 4)` value struct (`FeatureIndex`, `Threshold`, `LeftChild`, `RightChild`, `LeafValue`, `IsLeaf`). | No `DefaultLeft` / missing-value direction bit, no categorical bitmask/bitset offset, no vector leaf index for multiclass. |
| `HistogramKernels` (`src/Glacier.ML/Trees/HistogramKernels.cs` `L14–L294`) | Scalar binary search `DiscretizeFeature` (`L21–L77`; routes `NaN` to rightmost bin `numThresholds`) and 4-way unrolled stack-histogram `BuildHistogram` (`L83–L293`) with AVX-512/AVX2/NEON final reduction (`1.26x` over scalar in `docs/benchmarks.md` `L74–L75`). | Single `float[] gradients` channel only; lacks paired `(grad, hess)` `double`/`float` accumulation, lacks sample-indexed gather (`int[] sampleOrder` slice) without copying contiguous temp buffers, and lacks `SubtractHistogram(parent, smallerChild, largerChild)`. |
| `SplitFinder` (`src/Glacier.ML/Trees/SplitFinder.cs` `L33–L309`) | Exact scan for `count <= 32` (`L77–L159`), 256-sample quantile + `ArrayPool` copy + histogram Gini scan for `count > 32` (`L161–L284`). | Binary Gini classification only (`target > 0.5f`). Re-bins per node per feature instead of pre-binning once. No regression (variance/L2/Huber), no multiclass, no categorical $O(K \log K)$ Fisher split. |
| `FastDecisionTree` (`src/Glacier.ML/Trees/FastDecisionTree.cs` `L12–L346`) & `FastRandomForest` (`src/Glacier.ML/Trees/FastRandomForest.cs` `L13–L174`) | Flat `DecisionTreeNode[]` arrays, in-place Hoare sample-index partitioning (`L148–L165`), `0.0 B/op` `PredictRow`. `FastRandomForest` fits trees in parallel with `sqrt(p)` feature subsampling (`L63–L101`). | Binary classification only (`> 0.5f ? 1f : 0f`). `FastDecisionTree` duplicates columnar (`L96–L185`) and row-major (`L187–L276`) build loops. `NaN` always routes right (`val <= threshold` is `false`). `FastRandomForest` hardcodes seed `42 + t * 31` (`L73`), lacks OOB scoring, regression, multiclass, and ExtraTrees mode. |
| `FastGradientBoostedClassifier` (`src/Glacier.ML/Trees/FastGradientBoostedClassifier.cs` `L15–L898`) | Leaf-wise Newton GBDT (`numLeaves`, `maxDepth`, `initScores`, `regAlpha`, `regLambda`, row/col subsample, validation early stopping). | **1)** Binary log-loss only (`L177–L179`). **2)** No histogram subtraction: `FindFeatureBestBinSplit` (`L590–L656`) scans all `count` rows at every leaf. **3)** No GOSS, no EFB, no categorical splits, no symmetric (oblivious) trees, no learned `NaN` routing (`FindBin` `L775–L795` puts `NaN` in rightmost bin and `L635` scans `b < thresholdCount` so `NaN` always goes right). **4)** `BuildQuantileBins` (`L674–L688`) and `PredictRawMargins` (`L266–L270`) copy columns with `.ToArray()`, causing `4.53 MB` Fit allocations in 50k rows (`docs/benchmarks.md` `L64`). **5)** `PredictRawMargin(ReadOnlySpan<double>)` (`L328`) forces `double` callers; no `float` span overload. **6)** CPU-only. |

### 2.4 Linear Models, Decomposition, Preprocessing & Clustering

| Component & Location | Current Behavior | Verified Limitations & Gaps |
| :--- | :--- | :--- |
| `FastLinearRegression` (`src/Glacier.ML/Linear/FastLinearRegression.cs` `L19–L547`) | Double-precision Gram (`X^T X`) + Cholesky + `SymmetricEigenSolver` fallback (`L353–L444`). Supports OLS and Ridge (`alpha > 0`). | `O(N D^2 + D^3)` explodes for wide `D` (`D > 2,000`). No Lasso (L1), ElasticNet (L1+L2), sample weights, multi-target regression, or GPU offload (`_target = Nvidia` throws `NotSupportedException`). |
| `FastLogisticRegression` (`src/Glacier.ML/Linear/FastLogisticRegression.cs` `L15–L336`) | Batch GD (`rows >= 1024`) or SGD (`rows < 1024`) with decaying step `lr / (1 + 0.01 * epoch)`. | First-order GD only (poor convergence on unscaled/correlated features vs L-BFGS). Binary only; no multinomial softmax, no L1/ElasticNet, no class weights. |
| `ResidualLogisticRegression` (`src/Glacier.ML/Linear/ResidualLogisticRegression.cs` `L14–L604`) | Two-loop L-BFGS with Armijo backtracking (`L133–L250`), parallel objective/grad (`n >= 16,384`, `L441–L495`). | `EvaluateObjectiveAndGradient` (`L463–L475`) runs scalar loops over `zFlat` instead of SIMD FMA, and L-BFGS solver + standardization code is private instead of shared across linear/GLM estimators. |
| `FastPCA` (`src/Glacier.ML/Decomposition/FastPCA.cs` `L15–L498`) | Exact centered covariance + `SymmetricEigenSolver.SolveDescending` (`O(D^3)`). | No Randomized SVD / Truncated SVD / Incremental PCA for wide/tall datasets. Uses `Vector<float>` instead of `Vector512`. CPU-only. |
| `StandardScaler`, `MinMaxScaler`, `OneHotEncoder` (`src/Glacier.ML/Preprocessing/*.cs`) | SIMD `StandardScaler` & `MinMaxScaler` over row-major or writable columnar matrices; `OneHotEncoder` for `int`/`string?`. | `OneHotEncoder` does not implement `ITransformer`, silently maps unknown categories to zero vector (`L94–L97`), and lacks `HandleUnknown` error/ignore modes or sparse/grouped output. Missing `RobustScaler`, `SimpleImputer`, `OrdinalEncoder`, `OrderedTargetEncoder`, `QuantileTransformer`. |
| `KMeans` (`src/Glacier.ML/Clustering/KMeans.cs` `L14–L729`) & `KMeansKernels` (`L14–L492`) | `k-means++` init (hardcoded seed `42`), Lloyd loop, empty-cluster reseeding. Calls `GpuMlAccelerator.AssignClustersGpu` on row-major `Fit`/`Predict`. | Columnar `FitColumnar` (`L423–L635`) and columnar `Predict` (`L340–L378`) never dispatch to GPU. `k-means++` and M-step centroid updates always run on CPU. `AssignClustersGpu` copies `N*D` samples `HtoD` on every Lloyd iteration instead of keeping samples device-resident. `KMeansKernels.PredictBatchDecomposed` (`L344–L491`) is dead code in `KMeans` due to float32 cancellation (`L340`). |

### 2.5 GPU Acceleration & Honest Hardware Reporting (`Compute/`)

`GpuMlAccelerator` (`src/Glacier.ML/Compute/GpuMlAccelerator.cs`, `L23–L934`) and `GpuMlKernels` (`L3–L199`):
1. **Honest Fallback Violations (P0 Bug):**
   - `AssignClustersGpu` (`L195–L196`) returns `false` if `ExecuteNvidiaKMeansAssign` catches an error or exceeds `int.MaxValue` elements (`L225`). `KMeans.Fit` (`L147–L154`) and `KMeans.Predict` (`L380–L385`) treat `false` as "run CPU fallback" even when `_target == GpuTarget.Nvidia`!
   - `VectorAdd` (`L658–L661`) and `VectorFma` (`L695–L698`) call `ExecuteRingBufferVectorOp(...)` and, if it returns `false` under `GpuTarget.Nvidia`, silently execute `VectorAddSimd` / `VectorFmaSimd` on the CPU without throwing or surfacing an error.
2. **Zero AMD ROCm/HIP Support:** `IsAmdAvailable` is hardcoded `false` (`L67`), `GpuTarget.Amd` and `GpuTarget.DualGpu` throw `NotSupportedException` everywhere (`L185`, `L641`, `L678`). Meanwhile, `Glacier.Gpu` already ships `HipDriver`, `AmdRdnaEngine` (Wave32 `gfx1150` + Wave64 `gfx942`), and `HeterogeneousEngine`.
3. **Single-Kernel Bottleneck:** `GpuMlKernels.PtxSource` contains only `kmeans_assign_fp32` (`.version 7.5`, `.target sm_75`, 32-bit `mul.lo.s32` indexing limiting `N * D <= int.MaxValue`). `PersistentRingBuffer` vector ops copy entire host spans through unified device-mapped memory under a global `s_ringBufferLock` (`L713–L748`), and `GpuMlStreamContext` instances pooled in `s_streamPool` (`L28–L40`) are never disposed at shutdown.

---

## 3. 2026 SOTA Analysis

### 3.1 Tabular GBDT: LightGBM, XGBoost 3.x & CatBoost Synthesis

Modern tabular accuracy and throughput converge on combining specific mechanisms from all three dominant GBDT engines rather than picking one heuristic in isolation:

- **LightGBM (Histogram Subtraction, GOSS, EFB, Optimal Categorical Splits):** Pre-binning continuous columns into `uint8` (`max_bin <= 255`) or `uint16` histograms makes split finding $O(\#\text{bins})$ instead of $O(\#\text{data})$ and halves node histogram build cost via parent-child subtraction ($H_{\text{right}} = H_{\text{parent}} - H_{\text{left}}$; only the smaller child is built). **GOSS** retains top-$a$ large-gradient rows and uniformly samples $b$ small-gradient rows, scaling small-gradient statistics by $\frac{1-a}{b}$ to reduce row scan cost without biasing split gain. **EFB** greedily colors nearly mutually exclusive sparse/one-hot columns (allowing a bounded conflict ratio) and merges them by offsetting bin indices into a single dense bundle. For categorical features with $k$ levels, sorting categories by $\frac{\sum g}{\sum h + \lambda}$ turns the $2^{k-1}-1$ partition search into an $O(k \log k)$ scan ([LightGBM Docs & Analysis](https://lightgbm.readthedocs.io/en/latest/Features.html)).
- **XGBoost 3.0–3.4 (GPU Quantile Sketching, `ExtMemQuantileDMatrix`, Missing-Value Routing, Expectile/Quantile Objectives):** XGBoost 3.x overhauled GPU histogram pipelines and quantile sketching (`v3.3`) to cut VRAM usage on wide tables, uses compressed ELLPACK/quantile storage with dynamic histogram caching for GPU execution, and reworked external-memory caching (`ExtMemQuantileDMatrix`) using host RAM as an intermediate cache ([XGBoost 3.0 Release](https://xgboost.readthedocs.io/en/stable/changes/v3.0.0.html), [XGBoost 3.3 Notes](https://xgboost.ai/2026/02/06/xgboost-3.3.0.html)). Critically, every node learns its optimal `default_left` direction for `NaN`/missing values by evaluating split gain with the missing bin placed in the left vs. right child. XGBoost 3.3 also added `reg:expectileerror` alongside quantile (`pinball`) regression for uncertainty intervals.
- **CatBoost (Oblivious / Symmetric Trees & Ordered Target Encoding):** Symmetric trees enforce the exact same `(feature, threshold)` split across every node at depth $d$, creating a $2^d$-leaf complete binary tree. That structure acts as strong regularization against overfitting and enables branchless, bit-parallel SIMD inference (`idx = (idx << 1) | (x[f[d]] > t[d])`), making CPU scoring substantially faster than pointer-chasing asymmetric trees. CatBoost's **ordered target encoding** prevents target leakage by computing category target statistics using only rows preceding row $i$ in random training permutations, which directly beats naive target encoding on high-cardinality IDs ([CatBoost Paper / Architecture](https://arxiv.org/abs/1706.09516)).

### 3.2 Fast Exact Explainability (`LinearTreeSHAP` & GPU `GPUTreeSHAP`)

Computing exact Shapley values for trees dropped from exponential to polynomial time with TreeSHAP, and two 2022–2026 developments dominate production explainability:
- **Linear TreeSHAP (Yu et al.):** Formulates exact TreeSHAP via polynomial arithmetic along root-to-leaf paths, eliminating recursive `EXTEND`/`UNWIND` tracking overhead and cutting complexity to linear-in-depth per leaf while remaining exact and zero-allocation-friendly in C# ([Linear TreeSHAP](https://arxiv.org/abs/2209.08192)).
- **GPU TreeSHAP (`shap-cuda` / RAPIDS `GPUTreeShap`):** Maps independent `(row, tree)` path dynamic programming onto SIMT GPU threads (achieving 90x–180x speedups over multi-core CPU in `shap[cuda]` benchmarks on large ensembles), which maps cleanly onto `Glacier.Gpu` CUDA + AMD HIP kernels ([GPUTreeShap](https://arxiv.org/abs/2010.13972)).

### 3.3 Dual NVIDIA CUDA + AMD ROCm/HIP Execution in Glacier

Following `Glacier.Gpu` and the Glacier MOAT porting invariants (`.agents/skills/glacier-cuda-to-rocm/SKILL.md`):
- **Single Kernel Source, Dual Binary Targets:** Write compute kernels in C++/HIP with a thin `hip_compat.cuh` shim (`GLACIER_WAVE_SIZE` via `__AMDGCN_WAVEFRONT_SIZE` / `warpSize`, 64-bit ballot masks, dynamic warp reductions with `warpSize >> 1` instead of hardcoded `32`).
- **Prebuilt Multi-Arch Binaries:** Compile `.cubin`/`.ptx` for NVIDIA (`sm_75`, `sm_86`, `sm_89`, `sm_90`, `sm_120`) and **Code Object V5** (`.hsaco` via `-mcode-object-version=5`) for AMD RDNA3/3.5/4 Wave32 (`gfx1100`, `gfx1150`, `gfx1200`) and CDNA Wave64 (`gfx90a`, `gfx942`). COv5 is mandatory on Windows `amdhip64_7.dll` / `amdhip64_6.dll` (COv6 fails with error `303`).
- **Isolated Driver Classes & Windows Quirk Handling:** Separate `CudaMlBackend` (`CuDriver`) and `HipMlBackend` (`HipDriver` / `AmdRdnaEngine`) behind a common `IMlGpuBackend` interface so CoreCLR/AOT never resolves missing vendor DLLs eagerly, and route AMD context sync through `hipDeviceSynchronize()` (avoiding Windows `hipCtxSynchronize` error `801`).

### 3.4 Sparse Linear Models, HPO, Anomaly Detection & Manifold Learning

- **Ridge / Lasso / ElasticNet with GAP Safe Screening:** Cyclic coordinate descent with soft-thresholding and incremental residual maintenance runs $O(N)$ per coordinate pass (`glmnet`, `scikit-learn`, `skglm`). Pairing warm-started regularization paths with **GAP Safe Screening Rules** discards features provably equal to zero using dual-gap spheres, yielding 2x–4x speedups with zero optimality loss ([GAP Safe Rules](https://arxiv.org/abs/1505.00865)).
- **Multi-Fidelity HPO (`ASHA` + `TPE`):** Synchronous `HalvingGridSearchCV` idles fast workers; **ASHA** (Asynchronous Successive Halving) combined with **TPE** (Tree-structured Parzen Estimator) Bayesian sampling (`Optuna` default) prunes weak trials early while concentrating evaluations in high-performing hyperparameter regions ([ASHA](https://arxiv.org/abs/1810.05934), [Optuna TPE](https://arxiv.org/abs/2304.11127)).
- **HDBSCAN (`Dual-Tree Boruvka`):** Avoids $O(N^2)$ pairwise distance materialization by building mutual-reachability Minimum Spanning Trees via Dual-Tree Boruvka over KD-trees/Ball-trees ([scikit-learn / fast_hdbscan](https://arxiv.org/abs/1705.07321)), extracting variable-density clusters plus soft cluster membership probabilities and noise (`-1`).
- **Isolation Forest & Extended Isolation Forest (EIF):** Standard axis-aligned Isolation Forest introduces rectangular bias artifacts; **EIF** splits on random hyperplanes ($(\vec{x} - \vec{p}) \cdot \vec{n} \le 0$) to eliminate axis-parallel ghost regions ([EIF, Hariri et al.](https://arxiv.org/abs/1811.02141)). Both require only subsampled shallow random trees (`psi=256`) and score in $O(\text{trees} \cdot \log \psi)$.
- **UMAP (`NN-Descent` + Fuzzy Simplicial Set SGD):** Builds an approximate k-NN graph via **NN-Descent** (Dong et al., $O(N^{1.14})$ empirical complexity) or GPU brute-force tiled distance for large `N`, initializes via spectral layout / `RandomizedPCA`, and optimizes low-dimensional embeddings with negative-sampled SGD.

---

## 4. Target Architecture

### 4.1 Layered Architecture & Hardware Dispatch

```mermaid
flowchart TB
    Polaris["Glacier.Polaris DataFrame<br/>(Series&lt;T&gt;, CategoricalSeries, EnumSeries, ValidityMask)"] -->|Zero-copy spans + Categorical schema| Store["TabularDataset / FeatureMatrix<br/>(Contiguous Float + Quantized uint8/uint16 Bins + Bitmask)"]
    Raw["Span&lt;float&gt; / float*"] --> Store

    Store --> Pre["Preprocessing &amp; Pipelines<br/>(Standard/MinMax/RobustScaler, SimpleImputer,<br/>OneHot, OrderedTargetEncoder, ColumnTransformer, Pipeline)"]
    Pre --> Estimators

    subgraph Estimators["Estimators &amp; Unsupervised Models (Native AOT, Zero-Alloc Predict)"]
        GBDT["FastGradientBoostedModel<br/>(Leaf-wise / Symmetric Oblivious / GOSS / EFB / NaN-routing)<br/>Objectives: BinaryLogLoss, MultiClassSoftmax, L2, Huber, Pinball"]
        Trees["FastDecisionTree / FastRandomForest / ExtraTrees<br/>(Classifier + Regressor + OOB)"]
        Linear["FastLinearRegression / ElasticNet / FastLogisticRegression<br/>(Cholesky, Jacobi, L-BFGS, Coordinate Descent + GAP Safe)"]
        Unsup["KMeans / HDBSCAN / IsolationForest (EIF)<br/>RandomizedPCA / UMAP / TSNE"]
    end

    Estimators --> Explain["Explainability &amp; Tuning<br/>(LinearTreeSHAP, PermutationImportance,<br/>StratifiedKFold, HalvingSearchCV, TpeSearchCV)"]
    Estimators --> Dispatch{"IMlGpuBackend &amp; SIMD Dispatcher"}

    Dispatch -->|GpuTarget.Cpu / Auto small| CPU["AVX-512 / AVX2 / NEON Kernels<br/>(HistogramKernels, LinearKernels, KMeansKernels)"]
    Dispatch -->|GpuTarget.Nvidia / Auto| CUDA["CudaMlBackend (Glacier.Gpu CuDriver)<br/>PTX/CUBIN (sm_75..sm_120) + Persistent Device Slabs"]
    Dispatch -->|GpuTarget.Amd / Auto| HIP["HipMlBackend (Glacier.Gpu AmdRdnaEngine)<br/>COv5 HSACO (gfx1150 Wave32 / gfx942 Wave64)"]
    Dispatch -->|GpuTarget.DualGpu| DUAL["HeterogeneousMlCoordinator<br/>(Bagging / CV / HPO Shard Scheduler)"]
```

### 4.2 Unified GBDT Quantized Data & Training Flow

```mermaid
flowchart LR
    RawCols["Columnar Spans + ValidityMask"] --> EFB["1. EFB Sparse Bundling<br/>(Greedy graph coloring, bin offset)"]
    EFB --> Sketch["2. Quantile Sketch &amp; Categorical Map<br/>(BinnedFeatureStore: byte[][] + missing bin 255)"]
    Sketch --> Round["3. Boosting Round t"]
    Round --> Grad["Compute g_i, h_i<br/>(LogLoss / Softmax / L2 / Huber / Pinball)"]
    Grad --> GOSS["Optional GOSS Subsample<br/>(Top-a + b*rand, weight (1-a)/b)"]
    GOSS --> Hist["Build Parent / Smaller-Child Histogram<br/>(CPU AVX-512 8-way or CUDA/HIP Shared-Mem Atomics)"]
    Hist --> Sub["Histogram Subtraction<br/>H_large = H_parent - H_small"]
    Sub --> Split["Best Split Search<br/>- Numeric: Scan bins + try NaN Left vs Right<br/>- Categorical: Sort by sumG/(sumH+lambda), O(K log K)"]
    Split --> Grow{"Growth Mode"}
    Grow -->|Leaf-wise| Leaf["Pop max-gain leaf"]
    Grow -->|Symmetric| Sym["Single best (feat, thresh, nanDir) per depth"]
    Leaf --> Update["Update margins &amp; Early Stop Check"]
    Sym --> Update
```

---

## 5. Prioritized Workstreams (P0 / P1 / P2)

All public types and hot paths must satisfy: `<IsAotCompatible>true</IsAotCompatible>`, `<EnableTrimAnalyzer>true</EnableTrimAnalyzer>`, zero runtime `System.Reflection` in `src/`, `[LibraryImport]` only for any native interop (preferring `Glacier.Gpu` drivers), and `0.0 B/op` per-row inference (`PredictRow`, `PredictProbability`, `TransformRow`).

### P0 Workstreams — Correctness, Honest Dual-GPU Acceleration & SOTA GBDT Core

#### P0.1 Honest `GpuTarget` Semantics & Dual CUDA + AMD ROCm/HIP Backend (`Compute/`)
- **Files to edit/create:**
  - `src/Glacier.ML/Core/GpuTarget.cs` (update XML docs; keep enum values `Auto=0, Nvidia=1, Amd=2, DualGpu=3, Cpu=4` backward-compatible).
  - `src/Glacier.ML/Compute/IMlGpuBackend.cs` (new internal/public abstraction: `IsAvailable`, `BackendKind`, `AllocateDeviceBuffer<T>`, `KMeansAssign`, `KMeansAccumulateCentroids`, `BuildGbdtHistogram`, `BatchDot`, `GramMatrix`, `VectorAdd`, `VectorFma`).
  - `src/Glacier.ML/Compute/CudaMlBackend.cs` (extracted from `GpuMlAccelerator.cs`, uses `Glacier.Gpu.Drivers.CuDriver` + `KernelCompiler`, 64-bit pointer arithmetic replacing `mul.lo.s32`).
  - `src/Glacier.ML/Compute/HipMlBackend.cs` (new; uses `Glacier.Gpu.Engines.AmdRdnaEngine` + `HipDriver` with `hipDeviceSynchronize()` and embedded COv5 `glacier_ml_kernels.hsaco` for `gfx1150`/`gfx1100`/`gfx1200`/`gfx90a`/`gfx942`).
  - `src/Glacier.ML/Compute/GpuMlAccelerator.cs` (refactor into dispatcher + persistent device slab cache; fix `IsAmdAvailable` and strict error propagation).
  - `native/kernels/glacier_ml_kernels.cu` + `native/kernels/hip_compat.cuh` + compiled `Kernels/glacier_ml_kernels.cubin` / `.ptx` / `.hsaco` embedded resources.
- **Strict Honesty Contract:**
  - If `target == GpuTarget.Nvidia` and CUDA initialization or kernel launch fails, **throw `InvalidOperationException` or `PlatformNotSupportedException`**—never silently execute CPU SIMD (`VectorAddSimd`, `VectorFmaSimd`, or `KMeans` CPU loop). Same for `GpuTarget.Amd` and `GpuTarget.DualGpu`.
  - Under `GpuTarget.Auto`, prefer CUDA (dGPU) or HIP (iGPU/dGPU) based on problem size threshold and dispatch latency (noting `hipModuleLaunchKernel` ~`690 us` dispatch cost vs `~25 us` CUDA on `gfx1150` per EVO-X1 measurements—only auto-offload to HIP when compute exceeds crossover `N * D >= 250_000` or `N * K * D >= 1_000_000`).
  - Fix `GpuMlStreamContext` disposal on `AppDomain.CurrentDomain.ProcessExit` (`ShutdownRingBuffer` + drain `s_streamPool`).

#### P0.2 Unified `FastGradientBoostedModel` (Replacing/Extending `FastGradientBoostedClassifier`)
- **Files to edit/create:**
  - `src/Glacier.ML/Trees/BoostedTreeNode.cs` (new compact blittable 28/32-byte struct with `FeatureIndex`, `Threshold`, `LeftChild`, `RightChild`, `LeafValue`, `DefaultLeft` (`bool`), `NodeType` (`Numeric`, `CategoricalBitset`, `Leaf`), `CatMaskOffset`). Keep `DecisionTreeNode` intact for binary `FastDecisionTree`/`FastRandomForest` compatibility, or add `DefaultLeft` flag cleanly without breaking public fields.
  - `src/Glacier.ML/Trees/GbdtObjective.cs` (enum + strategy kernels for `BinaryLogLoss`, `MultiClassSoftmax`, `SquaredError` (L2), `Huber` (`huberDelta`), `QuantilePinball` (`quantileAlpha`)).
  - `src/Glacier.ML/Trees/BinnedFeatureStore.cs` (pre-binned `byte[]` matrix built in one zero-copy pass over `FeatureMatrix` without `.ToArray()` column copies; reserves bin `255` as `Missing/NaN`, tracks EFB `FeatureBundle[]` offsets, and tracks categorical cardinality `K <= 255` + `uint[]` codes).
  - `src/Glacier.ML/Trees/HistogramKernels.cs` (add paired `BuildGradientHessianHistogram` using `double` accumulators over `sampleOrder[offset..end]`, `SubtractHistogram(parent, child, sibling)` with `Vector512<double>` / `Vector256<double>`, and SIMD-accelerated `DiscretizeFeature`).
  - `src/Glacier.ML/Trees/FastGradientBoostedClassifier.cs` (upgrade in place, keeping existing constructor & public methods 100% source-compatible while adding `IEstimator<FastGradientBoostedClassifier>`, `IPredictor`, `TreeGrowthMode.LeafWise | SymmetricOblivious`, `EnableGoss`, `EnableEfb`, `GpuTarget`, learned `NaN` routing, `PredictRawMargin(ReadOnlySpan<float>)`, and multiclass `PredictProbabilities(FeatureMatrix, int numClasses, Span<double>)`).
  - `src/Glacier.ML/Trees/FastGradientBoostedRegressor.cs` (new class sharing the internal Newton histogram engine for `SquaredError`, `Huber`, `QuantilePinball`, implementing `IEstimator<FastGradientBoostedRegressor>` and `IPredictor`).
- **Algorithmic & SIMD/GPU Specs:**
  - **Histogram Subtraction:** At each split, build the histogram only for the smaller child (`min(leftCount, rightCount)`) and compute `H_larger = H_parent - H_smaller` via `Vector512<double>`/`Vector256<double>`.
  - **Learned Missing-Value Routing:** Every split evaluates both `NaN -> Left` (prefix scan starting with `bin[255]`) and `NaN -> Right` (suffix/excluding `bin[255]`) in the same O(bins) pass, storing `DefaultLeft` on the node.
  - **Optimal Categorical Splits:** For categorical features, sort active categories by `sumG / (sumH + regLambda)` (with `L2` smoothing + `minDataPerGroup`) and scan linearly in $O(K \log K)$, storing a compact bitmask (`ulong` for `K <= 64`, or slice in flat `uint[] _categoricalBitsets` for `K > 64`).
  - **Symmetric (Oblivious) Trees:** Optional `TreeGrowthMode.SymmetricOblivious` mode evaluates every level's aggregate `(feature, bin, defaultLeft)` across all $2^d$ nodes at depth $d$, storing `SymmetricTreeLevel[depth]` for branchless SIMD batch inference.
  - **GPU GBDT Histogram Kernel (`glacier_ml_kernels.cu`):** Keep quantized `uint8` `d_bins` resident on GPU VRAM for the full `Fit` call; launch CUDA/HIP histogram accumulation using shared-memory per-block `(float g, float h)` histograms (avoiding global atomic contention on `256` bins, Wave32/Wave64 safe shared-memory reduction) and transfer only `256 * 2 * sizeof(float)` histograms back or perform split-gain reduction on device.

#### P0.3 Ordered Target Encoding, Multi-Task Trees & `PolarisExtensions` Overhaul
- **Files to edit/create:**
  - `src/Glacier.ML/Preprocessing/OrderedTargetEncoder.cs` (CatBoost-style multi-permutation online smoothed target statistic `(cumSum + prior * m) / (cumCount + m)` computed strictly on prior rows in each permutation during `FitTransform`, plus full-train lookup map for `Transform`).
  - `src/Glacier.ML/Trees/FastDecisionTreeRegressor.cs` & `src/Glacier.ML/Trees/FastRandomForestRegressor.cs` (variance/MSE splitting using pre-binned histograms + subtraction; `FastRandomForest` gains `maxFeaturesMode`, `seed`, `useExtraTrees`, and `OutOfBagScore`).
  - `src/Glacier.ML/Interop/PolarisExtensions.cs` (add `CategoricalSeries`, `EnumSeries`, `Series<bool>`, `Series<byte>`, `Series<short>`, `Series<uint>`, `DecimalSeries` conversion; add `FitGradientBoostedClassifier`, `FitGradientBoostedRegressor`, `FitLinearRegression`, `FitLogisticRegression`; align `FitRandomForest`/`FitKMeans`/`FitPCA` optional parameters with `docs/manual.md`).
  - `src/Glacier.ML/Clustering/KMeans.cs` (keep `d_samples` resident on GPU across all Lloyd iterations via `GpuMlAccelerator` device handle; add GPU M-step atomic centroid sum+count kernel for both CUDA and HIP; fix `FitColumnar` / `Predict` GPU offload by optionally uploading columnar transpose once per `Fit` when `GpuTarget` is GPU-enabled; add configurable `seed` and `nInit` restarts).

### P1 Workstreams — Explainability, Pipelines, HPO & Classical ML Completeness

#### P1.1 Fast Exact TreeSHAP (`Explainability/`)
- **Files to create:**
  - `src/Glacier.ML/Explainability/TreeShapExplainer.cs`
  - `src/Glacier.ML/Explainability/PermutationImportance.cs`
- **Specs:**
  - Implement **Linear TreeSHAP** (polynomial-arithmetic exact path traversal using `stackalloc double[maxDepth + 1]` buffers so `ExplainRow(ReadOnlySpan<float> row, Span<double> shapValues)` runs at **`0.0 B/op`** heap allocations).
  - Support `FastDecisionTree`, `FastRandomForest`, `FastGradientBoostedClassifier`, and `FastGradientBoostedRegressor` (including `DefaultLeft` missing routing and symmetric trees).
  - Add batch `Explain(FeatureMatrix x, Span<double> shapOut, GpuTarget target = GpuTarget.Auto)` with CUDA/HIP GPU kernel (`treeshap_path_fp32`) for ensembles with `N * T >= 100_000`.
  - Add **local-accuracy conservation invariant** tests: $\phi_0 + \sum_j \phi_j(x) = f(x)$ within `1e-4`.

#### P1.2 Regularized Linear Models & Multinomial L-BFGS (`Linear/`)
- **Files to edit/create:**
  - `src/Glacier.ML/Linear/LbfgsSolver.cs` (extract and SIMD-vectorize the two-loop L-BFGS + Armijo backtracking engine currently embedded inside `ResidualLogisticRegression.cs` `L133–L250`, using `Vector512`/`Vector256` FMA in objective/gradient evaluation).
  - `src/Glacier.ML/Linear/ElasticNetRegression.cs` (covers **Lasso** `l1Ratio=1`, **Ridge** `l1Ratio=0`, and **ElasticNet** `0 < l1Ratio < 1` via cyclic coordinate descent with incremental residual updates, warm-started $\alpha$ paths, and **GAP Safe Screening Rules** using dual-gap sphere bounds).
  - `src/Glacier.ML/Linear/FastLogisticRegression.cs` (upgrade `Fit` to optionally use `LbfgsSolver` alongside SGD/batch GD; add `MultiClassLogisticRegression` using cross-entropy softmax + L-BFGS; add `classWeight` support).
  - `src/Glacier.ML/Linear/QuantileLinearRegression.cs` (Huber / Quantile IRLS + proximal solver).

#### P1.3 Pipelines, Imputers, Cross-Validation & Hyperparameter Search (`Pipelines/`, `ModelSelection/`)
- **Files to create:**
  - `src/Glacier.ML/Preprocessing/SimpleImputer.cs` (`Mean`, `Median`, `MostFrequent`, `Constant` + optional missing-indicator bit columns, SIMD-accelerated).
  - `src/Glacier.ML/Preprocessing/RobustScaler.cs` (median / IQR scaling) & `OrdinalEncoder.cs`.
  - `src/Glacier.ML/Pipelines/MlPipeline.cs` (AOT-safe typed builder `MlPipeline.Create().Add(new SimpleImputer(...)).Add(new StandardScaler()).Fit(df, ...)` — zero reflection, zero `dynamic`, zero `Expression.Compile`, works with `ITransformer` + `IEstimator<TModel>`).
  - `src/Glacier.ML/ModelSelection/CrossValidator.cs` (`KFold`, `StratifiedKFold`, `TimeSeriesSplit`, returning `CvResult` with fold scores and out-of-fold predictions without copying `FeatureMatrix` via row-index views).
  - `src/Glacier.ML/ModelSelection/HyperparameterSearch.cs` (`ParameterSpace` with `FloatParam`, `IntParam`, `CategoricalParam`; `HalvingSearchCV` implementing synchronous/asynchronous Successive Halving (`ASHA`); `BayesianTpeSearch` implementing Tree-structured Parzen Estimator sampling).

#### P1.4 Unsupervised & Anomaly Detection Suite (`Clustering/`, `Anomaly/`, `Decomposition/`, `Manifold/`)
- **Files to create:**
  - `src/Glacier.ML/Clustering/MiniBatchKMeans.cs` & `Hdbscan.cs` (KD-tree / Dual-Tree Boruvka mutual-reachability MST, hierarchical stability extraction, soft outlier/membership scores, and noise label `-1`).
  - `src/Glacier.ML/Anomaly/IsolationForest.cs` (supports both axis-aligned `IsolationTree` and hyperplane `ExtendedIsolationForest` mode to eliminate axis-parallel bias artifacts; flat node array `0.0 B/op` `ScoreRow`).
  - `src/Glacier.ML/Decomposition/RandomizedPCA.cs` (Halko-Martinsson-Tropp randomized range finder with subspace power iterations + Jacobi/QR on small $k \times k$ sketch, unlocking fast PCA for $D \ge 1000$).
  - `src/Glacier.ML/Manifold/Umap.cs` & `TSne.cs` (`NN-Descent` k-NN graph on CPU SIMD + tiled CUDA/HIP distance kernel for large `N`, spectral/RandomizedPCA initialization, negative-sampled SGD layout).

#### P1.5 AOT-Safe Model Serialization & Expanded Metrics (`Serialization/`, `Core/Metrics.cs`)
- **Files to create/edit:**
  - `src/Glacier.ML/Serialization/GlacierModelSerializer.cs` (versioned compact binary format + `[JsonSerializable]` source-generated metadata manifest — 100% Native AOT compatible, zero `BinaryFormatter`, zero reflection).
  - `src/Glacier.ML/Core/Metrics.cs` (add `LogLoss`, `MultiClassLogLoss`, `RocAuc`, `PrAuc`, `F1Score`, `Mae`, `Rmse`, `PinballLoss`, `HuberLoss`, `SilhouetteScore`).

### P2 Workstreams — Out-of-Core Scale, Dual-GPU Co-Execution & Calibration
- **P2.1 Chunked Out-of-Core Binning (`QuantileSketcher`):** Streaming GK/weighted quantile sketch over Polaris lazy/chunked batches so `BinnedFeatureStore` can fit >RAM tables without loading full `float[,]` matrices.
- **P2.2 `GpuTarget.DualGpu` Heterogeneous Orchestrator:** Partition `FastRandomForest` trees, `KFold` CV folds, or `ASHA` HPO trials across `NvidiaSassEngine` (RTX 4060) and `AmdRdnaEngine` (Radeon 890M) concurrently via `Glacier.Gpu.Engines.HeterogeneousEngine`, weighted by measured throughput.
- **P2.3 Probability Calibration:** `PlattCalibrator` (via `LbfgsSolver`) and `IsotonicCalibrator` (Pool Adjacent Violators Algorithm, $O(N)$ after sort).

---

## 6. Cross-Repo Contracts (`Glacier.Polaris` & `Glacier.Gpu`)

`Glacier.ML` must not require breaking changes to `Glacier.Polaris` or `Glacier.Gpu`. All integration uses their existing public APIs verified in this audit:

### 6.1 Contract with `Glacier.Polaris`
- **Zero-Copy Numeric Columns:** `Series<T>.Memory` (`Glacier.Polaris/src/Glacier.Polaris/Data/Series.cs` `L47–L54`) and `ValidityMask` (`L56–L63`) remain the zero-copy contract. When `!series.ValidityMask.HasNulls`, `Series<float>.Memory` wraps directly into `FeatureMatrix` without copying.
- **Native Categorical & Enum Ingestion:** `CategoricalSeries : Series<uint>` (`CategoricalSeries.cs` `L7–L10`) exposes `Memory` (`uint` codes) and `RevMap` (`string[]`), while `EnumSeries : Series<uint>` (`EnumSeries.cs` `L7–L9`) exposes `Memory` (`uint` codes) and `Categories` (`string[]`). `PolarisExtensions` will consume these directly as categorical features in `BinnedFeatureStore` (`uint` codes + `ValidityMask` nulls mapped to bin `255`) without one-hot explosion.
- **Required Polaris Version:** Keep compatibility with `Glacier.Polaris >= 1.2.7`. No changes to `Glacier.Polaris` are needed for P0/P1. (P2 chunked streaming can optionally consume `LazyFrame` batch enumeration if exposed later.)

### 6.2 Contract with `Glacier.Gpu`
- **NVIDIA CUDA Path:** Uses `CuDriver` (`Init`, `DeviceGet`, `DeviceGetAttribute`, `CtxCreate`, `CtxSetCurrent`, `ModuleLoadData`, `ModuleGetFunction`, `LaunchKernel`, `MemAlloc`, `MemFree`, `MemcpyHtoDAsync`, `MemcpyDtoHAsync`, `StreamCreate`, `StreamSynchronize`) and `KernelCompiler.NormalizePtxDirectives` (`Glacier.Gpu/Compilation/KernelCompiler.cs` `L45–L67`), plus `NvidiaSassEngine.GetOrCreateRingBuffer` for persistent vector ops.
- **AMD ROCm/HIP Path:** Uses `AmdRdnaEngine` (`Glacier.Gpu/Engines/AmdRdnaEngine.cs` `L21–L250`) and `HipDriver` (`Glacier.Gpu/Drivers/HipDriver.cs` `L17–L250`), explicitly respecting:
  - COv5 `.hsaco` loading via `AmdRdnaEngine.LoadModule(ReadOnlySpan<byte>)` and `LaunchKernel`.
  - Runtime wavefront query via `HIP_DEVICE_ATTRIBUTE_WARP_SIZE` (`87`) and `DeviceInfo.WarpSize` (`32` on Radeon 890M `gfx1150`, `64` on CDNA `gfx90a`/`gfx942`).
  - `hipDeviceSynchronize()` / `HipDriver.StreamSynchronize()` instead of `hipCtxSynchronize()` (which returns `801` on Windows `amdhip64*.dll`).
  - `NativeDriverResolver.TryLoadHipLibrary` priority order (`amdhip64_7.dll` -> `amdhip64_6.dll` -> `amdhip64.dll`), already implemented inside `Glacier.Gpu 1.5.0`.
- **No Unsolicited Changes to `Glacier.Gpu`:** `Glacier.Gpu 1.5.0` already exposes every primitive needed by P0 and P1. If `TaskOpCode` in `Glacier.Gpu.RingBuffer` remains limited to `VectorAdd` / `VectorFma` (`TaskOpCode.cs` `L8–L24`), `Glacier.ML` dispatches its specialized ML kernels (`kmeans_assign_fp32`, `kmeans_reduce_fp32`, `gbdt_hist_fp32`, `treeshap_fp32`, `knn_dist_fp32`) directly through `CuDriver.LaunchKernel` and `AmdRdnaEngine.LaunchKernel` rather than modifying `Glacier.Gpu`'s persistent worker megakernel.

---

## 7. Verification & Benchmark Contracts

Every P0/P1 deliverable must pass automated verification on real local hardware before merge—**no mocked GPU pass states, no silent CPU fallbacks under explicit GPU targets**.

### 7.1 Hardware Verification Matrix

| Target Hardware | Verification Scope | Mandatory Numerical & Functional Gates |
| :--- | :--- | :--- |
| **AMD Ryzen AI 9 HX 370 (Zen 5 AVX-512)** | Full `dotnet test -c Release` suite, Native AOT publish (`dotnet publish -c Release /p:PublishAot=true` on a smoke harness), zero-alloc `GC.GetAllocatedBytesForCurrentThread()` checks on `PredictRow`, `TreeShapExplainer.ExplainRow`, `TransformRow`. | `0` warnings (`TreatWarningsAsErrors=true`), `0` AOT/trimming warnings (`IL2xxx`/`IL3xxx`), `0.0 B/op` per-row inference/SHAP, exact TreeSHAP additivity error `< 1e-4`, `python scripts/security_check.py Glacier.ML` exit `0`. |
| **NVIDIA GeForce RTX 4060 (`sm_89`, `nvcuda.dll`)** | `[Trait("Hardware", "Gpu")]` CUDA suite: `KMeans` (`Fit`/`Predict`), `FastGradientBoostedClassifier` (`GpuTarget.Nvidia`), `TreeShapExplainer`, `Umap` k-NN, `VectorAdd`/`VectorFma`. | `MaxRelErr <= 1e-3` vs CPU double/float reference, zero `NaN`/`Inf`, and explicit verification that `GpuMlAccelerator` **throws** (does not silently fall back to CPU) when given invalid/failing GPU state under `GpuTarget.Nvidia`. |
| **AMD Radeon 890M (`gfx1150` Wave32, `amdhip64*.dll`)** | `[Trait("Hardware", "Gpu")]` HIP suite: COv5 `.hsaco` load + dispatch via `AmdRdnaEngine` for `KMeans`, `FastGradientBoostedClassifier`, `TreeShapExplainer`, `Umap` k-NN. Also cross-compile gate on EVO-X1 (`hipcc --genco -mcode-object-version=5` for `gfx1150`, `gfx1100`, `gfx1200`, `gfx90a`, `gfx942`). | `MaxRelErr <= 1e-3` and `CosineSimilarity >= 0.9995` vs CPU & RTX 4060 CUDA; zero `hipErrorNoBinaryForGpu` or `303` COv6 load errors; explicit throw on forced failure under `GpuTarget.Amd`. |

### 7.2 Benchmark Suite Contracts (`benchmarks/Glacier.ML.Benchmarks`)

Expand `Program.cs` and add dedicated `[MemoryDiagnoser]` BenchmarkDotNet classes for:
1. **GBDT Training & Inference Parity:** `50k` and `500k` rows (`D=32`, mixed numeric + categorical + 10% `NaN`): compare v1.2 baseline vs. histogram subtraction + GOSS + EFB vs. RTX 4060 CUDA vs. Radeon 890M HIP, plus symmetric-tree vs. leaf-wise `PredictRow` latency (`ns/row`).
2. **Linear TreeSHAP:** `10k` rows x `100` trees (`maxDepth=6`): CPU `0.0 B/op` per-row vs. batch CPU parallel vs. CUDA/HIP GPU.
3. **Unsupervised & Linear:** `ElasticNet` with GAP safe screening on `D=2000` sparse features, `HDBSCAN` on `50k` rows, `IsolationForest` (`EIF`) on `100k` rows, `RandomizedPCA` on `50k x 1024`, and `KMeans` (`1M x 8`, `K=64`) resident GPU vs. CPU AVX-512.

---

## 8. Risks & Mitigations

| Risk | Concrete Impact | Mitigation |
| :--- | :--- | :--- |
| **HIP dispatch latency (`~690 us`) on Radeon 890M UMA** | Small-node GBDT leaves (`count < 8,192`) or small K-Means batches will run slower on Radeon 890M HIP than Zen 5 AVX-512. | Set empirical crossover gates in `GpuTarget.Auto` (use CPU AVX-512 for small nodes/batches and offload only large root/top-level histograms or `N * D >= 250k` workloads to HIP); document exact crossover curves in `docs/benchmarks.md`. |
| **Windows `amdhip64.dll` COv6 & `hipCtxSynchronize` failures** | Default ROCm 7.2 `hipcc` emits COv6 (error `303` on Windows), and `hipCtxSynchronize` returns error `801`. | Enforce `-mcode-object-version=5` in the `.hsaco` build script, use `Glacier.Gpu`'s `amdhip64_7.dll`-first probe order, and synchronize exclusively via `HipDriver.StreamSynchronize` / `HipDriver.DeviceSynchronize`. |
| **Wave32 vs Wave64 shared-memory / shuffle bugs** | Hardcoding `32` warp masks breaks `gfx90a`/`gfx942` Wave64; 32-bit ballots truncate upper lanes. | Enforce `GLACIER_WAVE_SIZE` + `uint64_t` ballot masks in `hip_compat.cuh` and compile-gate all 5 architectures (`gfx1150`, `gfx1100`, `gfx1200`, `gfx90a`, `gfx942`) on EVO-X1. |
| **Public API churn breaking downstream Glacier repos (`Glacier.Predict` / `Glacier.Sci`)** | `Glacier.Predict` already uses `ResidualLogisticRegression` and `FastGradientBoostedClassifier` signatures from v1.2.0. | Preserve all existing constructors and public method signatures in `FastGradientBoostedClassifier`, `ResidualLogisticRegression`, `FastLinearRegression`, `FastRandomForest`, `KMeans`, and `PolarisExtensions` (add overloads/new classes rather than breaking parameters). |
| **AOT / Trimming regressions from Pipelines or Serialization** | Reflection-based parameter bags or `JsonSerializer` without contexts fail Native AOT trimming (`IL2026`/`IL3050`). | Enforce `<EnableTrimAnalyzer>true</EnableTrimAnalyzer>`, ban `System.Reflection` from `src/Glacier.ML`, build strongly-typed `MlPipeline` stages, and use binary / `[JsonSerializable]` serialization exclusively. |
| **CI blind spots for GPU & Native AOT** | GitHub `ubuntu-latest` runners lack RTX 4060 / Radeon 890M GPUs (`--filter "Hardware!=Gpu"`). | Run `[Trait("Hardware", "Gpu")]` locally on dual-GPU hardware as a mandatory Phase 3 `verifier` gate, and add an AOT smoke-publish check to the local verification script. |

---

## Immediate Next Actions (Phase 2/3 Handoff)

1. Confirm Wave 1 (`P0.1`–`P0.3`) implementation scope with `@architect` alongside `Glacier.Onnx` and `Glacier.Desktop` shared contracts.
2. Start Phase 3 P0 implementation by locking `GpuMlAccelerator` honest-target semantics (`P0.1`) and `BinnedFeatureStore` + `HistogramKernels` subtraction (`P0.2`) before adding higher-level estimators.
