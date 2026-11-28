# Glacier.ML Empirical Benchmarks

All measurements on this page were executed directly in `Release` mode (`-c Release`) using `benchmarks/Glacier.ML.Benchmarks`.

---

## Reference Workstation

- **CPU:** AMD Ryzen AI 9 HX 370 (12C/24T Zen 5, AVX-512)
- **Discrete GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, `sm_89`)
- **Integrated GPU:** AMD Radeon 890M Graphics (RDNA 3.5)
- **RAM:** 31 GB
- **OS:** Windows 11 (`10.0.26300.0`)
- **Runtime:** `.NET 10.0.15` (`.NET SDK 11.0.100`, Release x64)

---

## How to Reproduce

Run the direct Release benchmark suite:

```bash
dotnet run --project benchmarks/Glacier.ML.Benchmarks/Glacier.ML.Benchmarks.csproj -c Release
```

Or run the full BenchmarkDotNet suite with memory diagnostics (`[MemoryDiagnoser]`):

```bash
dotnet run --project benchmarks/Glacier.ML.Benchmarks/Glacier.ML.Benchmarks.csproj -c Release -- --bdn --filter *
```

---

## 1. K-Means CPU SIMD Scaling (`maxIterations = 10`, `GpuTarget.Cpu`)

| Workload | Dimensions (`D`) | Clusters (`K`) | Total Fit Time (10 iters) | Time / Iteration | Throughput |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 50,000 samples | 8 | 8 | 9.543 ms | 0.954 ms | 52,396,072 samples/s |
| 1,000,000 samples | 8 | 8 | 87.785 ms | 8.778 ms | 113,915,197 samples/s |
| Spatial 2D (500,000 samples) | 2 | 4 | 132.663 ms | 13.266 ms | 37,689,342 samples/s |
| Spatial 3D (500,000 samples) | 3 | 8 | 43.971 ms | 4.397 ms | 113,712,603 samples/s |

---

## 2. K-Means Hardware Comparison (100,000 Samples, `D=8`, `K=8`, 20 Iterations)

| Target | Fit Time | Batch Predict Time | Predict Throughput |
| :--- | ---: | ---: | ---: |
| CPU AVX-512 (`GpuTarget.Cpu`) | 24.974 ms | 0.575 ms | 173,792,145 rows/s |
| NVIDIA RTX 4060 (`GpuTarget.Nvidia`) | 18.132 ms | 0.431 ms | 231,803,431 rows/s |

---

## 3. Supervised & Decomposition Workloads (`D=8`)

| Estimator / Kernel | Dataset / Configuration | Fit Time | Predict / Transform Time | Throughput & Allocations |
| :--- | :--- | ---: | ---: | :--- |
| `FastRandomForest` (`Fit` / `Predict`) | 50,000 samples, 20 trees, `maxDepth=6` | 76.100 ms | 29.686 ms | 657,035 rows/s Fit; 1,684,318 rows/s Predict |
| `FastRandomForest.PredictRow` | Single-row loop (100,000 calls) | — | 0.251 us/row | 0.0 B/op allocated |
| `FastLinearRegression` | 100,000 samples (`alpha=0.01f`) | 1.800 ms | 0.498 ms | 200,682,320 rows/s Predict |
| `FastLogisticRegression` | 50,000 samples, 50 epochs | 31.118 ms | 0.201 ms | 249,128,052 rows/s Predict |
| `FastPCA` | 100,000 samples, 8 -> 3 components | 1.117 ms | 1.452 ms | 68,875,267 rows/s Transform |

---

## 4. Histogram Kernel Microbenchmark (`1,000,000` Samples, 256 Bins)

| Implementation | Time / Call | Throughput | Speedup vs Scalar |
| :--- | ---: | ---: | ---: |
| Scalar Accumulation Loop | 0.362 ms | 2,759,541,806 elems/s | 1.00x |
| `HistogramKernels.BuildHistogram` (4-Way Unrolled) | 0.418 ms | 2,391,263,280 elems/s | 0.87x |

*Note: On Zen 5 (Ryzen AI 9 HX 370), single-array scalar accumulation already saturates L1 store forwarding at ~2.76B elements/sec; the 4-way split accumulator trades slightly higher instruction overhead to avoid store-to-load forwarding stalls on older microarchitectures when duplicate bin indices repeat consecutively.*
