# Changelog

All notable changes to `Glacier.ML` are documented here.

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
