# Changelog

All notable changes to `Glacier.ML` are documented here.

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
