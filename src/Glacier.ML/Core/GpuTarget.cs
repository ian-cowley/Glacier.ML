namespace Glacier.ML.Core;

/// <summary>
/// Specifies the hardware execution target for Glacier.ML accelerated operations.
/// </summary>
public enum GpuTarget
{
    /// <summary>
    /// Automatically selects the available GPU backend (Apple Metal on macOS; NVIDIA CUDA or AMD ROCm/HIP elsewhere)
    /// when supported and above crossover thresholds, otherwise SIMD CPU.
    /// </summary>
    Auto = 0,

    /// <summary>
    /// Requires bare-metal NVIDIA CUDA acceleration. Fails loudly with an exception if CUDA is unavailable or errors; never falls back silently to CPU.
    /// </summary>
    Nvidia = 1,

    /// <summary>
    /// Requires AMD ROCm/HIP acceleration via <c>Glacier.Gpu.Engines.AmdRdnaEngine</c>. Fails loudly if HIP is unavailable or errors; never falls back silently to CPU.
    /// </summary>
    Amd = 2,

    /// <summary>
    /// Requires dual-GPU co-execution across both NVIDIA CUDA and AMD ROCm/HIP. Fails loudly if either GPU backend is unavailable.
    /// </summary>
    DualGpu = 3,

    /// <summary>
    /// Forces CPU-only execution with AVX-512 / AVX2 / NEON SIMD vectorization.
    /// </summary>
    Cpu = 4,

    /// <summary>
    /// Requires bare-metal Apple Silicon Metal 3/4 acceleration via <c>Glacier.Gpu.Drivers.MetalDriver</c>.
    /// Fails loudly with an exception if Metal is unavailable or errors; never falls back silently to CPU.
    /// </summary>
    Metal = 5
}
