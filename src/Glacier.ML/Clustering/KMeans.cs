using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using Glacier.ML.Compute;
using Glacier.ML.Core;

namespace Glacier.ML.Clustering;

/// <summary>
/// Hardware-accelerated k-means clustering engine for .NET 10.
/// Supports device-resident NVIDIA CUDA (<see cref="GpuTarget.Nvidia"/>), AMD ROCm/HIP (<see cref="GpuTarget.Amd"/>),
/// dual-GPU co-execution (<see cref="GpuTarget.DualGpu"/>), <see cref="GpuTarget.Auto"/>, and multi-core SIMD CPU (<see cref="GpuTarget.Cpu"/>).
/// </summary>
public sealed class KMeans : IUnsupervisedEstimator<KMeans>
{
    private readonly int _k;
    private readonly int _maxIterations;
    private readonly float _tolerance;
    private readonly GpuTarget _target;
    private readonly int _seed;
    private readonly int _nInit;
    private float[] _centroids = Array.Empty<float>();
    private float[] _centroidNormsSq = Array.Empty<float>();
    private int _dimensions;

    public int K => _k;
    public int MaxIterations => _maxIterations;
    public float Tolerance => _tolerance;
    public GpuTarget Target => _target;
    public int Seed => _seed;
    public int NInit => _nInit;
    public float[] Centroids => _centroids;
    public float[] CentroidNormsSq => _centroidNormsSq;
    public int Dimensions => _dimensions;
    public double Inertia { get; private set; }

    public KMeans(int k = 8, int maxIterations = 100, float tolerance = 1e-4f, GpuTarget target = GpuTarget.Auto)
        : this(k, maxIterations, tolerance, target, seed: 42, nInit: 1)
    {
    }

    public KMeans(int k, int maxIterations, float tolerance, GpuTarget target, int seed, int nInit = 1)
    {
        if (k <= 0) throw new ArgumentOutOfRangeException(nameof(k), "Number of clusters k must be positive.");
        if (maxIterations <= 0) throw new ArgumentOutOfRangeException(nameof(maxIterations), "MaxIterations must be positive.");
        if (!float.IsFinite(tolerance) || tolerance < 0f)
            throw new ArgumentOutOfRangeException(nameof(tolerance), "Tolerance must be finite and non-negative.");
        if (nInit <= 0) throw new ArgumentOutOfRangeException(nameof(nInit), "NInit must be positive.");

        _k = k;
        _maxIterations = maxIterations;
        _tolerance = tolerance;
        _target = target;
        _seed = seed;
        _nInit = nInit;
    }

    KMeans IUnsupervisedEstimator<KMeans>.Fit(FeatureMatrix features)
    {
        Fit(features);
        return this;
    }

    public void Fit(FeatureMatrix features)
    {
        ArgumentNullException.ThrowIfNull(features);
        if (features.Rows <= 0)
            throw new ArgumentException("FeatureMatrix must contain at least one row.", nameof(features));

        if (features.IsColumnar)
        {
            if (_target is GpuTarget.Nvidia or GpuTarget.Amd or GpuTarget.Metal or GpuTarget.DualGpu)
            {
                FitColumnarViaGpuStaging(features);
                return;
            }

            FitColumnar(features);
            return;
        }

        FitRowMajor(features, features.Span);
    }

    private void FitColumnarViaGpuStaging(FeatureMatrix features)
    {
        int rows = features.Rows;
        int cols = features.Columns;
        int total = checked(rows * cols);
        float[] staged = ArrayPool<float>.Shared.Rent(total);
        try
        {
            for (int c = 0; c < cols; c++)
            {
                ReadOnlySpan<float> col = features.GetColumn(c);
                for (int r = 0; r < rows; r++)
                {
                    staged[(long)r * cols + c] = col[r];
                }
            }
            FitRowMajor(features, staged.AsSpan(0, total));
        }
        finally
        {
            ArrayPool<float>.Shared.Return(staged);
        }
    }

    private void FitRowMajor(FeatureMatrix features, ReadOnlySpan<float> rowMajorData)
    {
        int rows = features.Rows;
        int cols = features.Columns;
        _dimensions = cols;
        int k = Math.Min(_k, rows);

        using IGpuKMeansSession? gpuSession = GpuMlAccelerator.TryCreateKMeansSession(rowMajorData, rows, k, cols, _target);

        float[]? bestCentroids = null;
        double bestInertia = double.PositiveInfinity;

        int[] assignments = new int[rows];
        double[] newCentroids = new double[k * cols];
        float[] gpuCentroidSums = gpuSession != null ? new float[k * cols] : Array.Empty<float>();
        int[] clusterCounts = new int[k];

        int numThreads = Math.Min(Environment.ProcessorCount, Math.Max(1, rows / 512));
        double[][] threadCentroids = gpuSession == null && numThreads > 1 ? new double[numThreads][] : Array.Empty<double[]>();
        int[][] threadCounts = gpuSession == null && numThreads > 1 ? new int[numThreads][] : Array.Empty<int[]>();
        if (gpuSession == null && numThreads > 1)
        {
            for (int t = 0; t < numThreads; t++)
            {
                threadCentroids[t] = new double[k * cols];
                threadCounts[t] = new int[k];
            }
        }

        double[] minDistances = new double[rows];

        for (int initIdx = 0; initIdx < _nInit; initIdx++)
        {
            float[] candidateCentroids = new float[k * cols];
            var rng = new Random(_seed + initIdx * 7919);

            // k-means++ initialization
            int firstIdx = rng.Next(0, rows);
            rowMajorData.Slice((int)((long)firstIdx * cols), cols).CopyTo(candidateCentroids.AsSpan(0, cols));
            Array.Fill(minDistances, double.MaxValue);

            for (int c = 1; c < k; c++)
            {
                int centroidOffset = (c - 1) * cols;
                if (rows >= 1024)
                {
                    unsafe
                    {
                        fixed (float* pData = rowMajorData)
                        fixed (float* pCent = candidateCentroids)
                        {
                            nint dataAddr = (nint)pData;
                            nint centAddr = (nint)(pCent + centroidOffset);
                            Parallel.For(0, rows, r =>
                            {
                                var rowSpan = new ReadOnlySpan<float>((float*)dataAddr + (long)r * cols, cols);
                                var centSpan = new ReadOnlySpan<float>((float*)centAddr, cols);
                                double d = KMeansKernels.EuclideanDistanceSquared(rowSpan, centSpan);
                                if (d < minDistances[r]) minDistances[r] = d;
                            });
                        }
                    }
                }
                else
                {
                    ReadOnlySpan<float> lastCentroid = candidateCentroids.AsSpan(centroidOffset, cols);
                    for (int r = 0; r < rows; r++)
                    {
                        double d = KMeansKernels.EuclideanDistanceSquared(rowMajorData.Slice((int)((long)r * cols), cols), lastCentroid);
                        if (d < minDistances[r]) minDistances[r] = d;
                    }
                }

                double sumDist = 0;
                for (int r = 0; r < rows; r++) sumDist += minDistances[r];

                double targetDist = rng.NextDouble() * sumDist;
                double cumulative = 0;
                int chosenIdx = rows - 1;
                for (int r = 0; r < rows; r++)
                {
                    cumulative += minDistances[r];
                    if (cumulative >= targetDist)
                    {
                        chosenIdx = r;
                        break;
                    }
                }

                rowMajorData.Slice((int)((long)chosenIdx * cols), cols).CopyTo(candidateCentroids.AsSpan(c * cols, cols));
            }

            _centroids = candidateCentroids;

            for (int iter = 0; iter < _maxIterations; iter++)
            {
                Array.Clear(clusterCounts);

                if (gpuSession != null)
                {
                    gpuSession.Assign(_centroids, assignments);
                    gpuSession.Reduce(assignments, gpuCentroidSums, clusterCounts);
                    for (int i = 0; i < k * cols; i++) newCentroids[i] = gpuCentroidSums[i];
                }
                else
                {
                    Array.Clear(newCentroids);
                    unsafe
                    {
                        fixed (float* pData = rowMajorData)
                        fixed (float* pCent = _centroids)
                        {
                            nint dataAddr = (nint)pData;
                            nint centAddr = (nint)pCent;
                            Parallel.For(0, rows, r =>
                            {
                                assignments[r] = KMeansKernels.FindNearestCentroid((float*)dataAddr + (long)r * cols, (float*)centAddr, k, cols);
                            });

                            if (numThreads > 1)
                            {
                                Parallel.For(0, numThreads, t =>
                                {
                                    Array.Clear(threadCentroids[t]);
                                    Array.Clear(threadCounts[t]);
                                    int startRow = t * rows / numThreads;
                                    int endRow = (t == numThreads - 1) ? rows : (t + 1) * rows / numThreads;
                                    double[] localCentroids = threadCentroids[t];
                                    int[] localCounts = threadCounts[t];
                                    float* pRaw = (float*)dataAddr;

                                    for (int r = startRow; r < endRow; r++)
                                    {
                                        int cluster = assignments[r];
                                        localCounts[cluster]++;
                                        int offset = cluster * cols;
                                        float* row = pRaw + (long)r * cols;
                                        for (int d = 0; d < cols; d++)
                                        {
                                            localCentroids[offset + d] += row[d];
                                        }
                                    }
                                });

                                for (int t = 0; t < numThreads; t++)
                                {
                                    double[] tCent = threadCentroids[t];
                                    int[] tCnt = threadCounts[t];
                                    for (int c = 0; c < k; c++) clusterCounts[c] += tCnt[c];
                                    for (int i = 0; i < k * cols; i++) newCentroids[i] += tCent[i];
                                }
                            }
                            else
                            {
                                float* pRaw = (float*)dataAddr;
                                for (int r = 0; r < rows; r++)
                                {
                                    int cluster = assignments[r];
                                    clusterCounts[cluster]++;
                                    int offset = cluster * cols;
                                    float* row = pRaw + (long)r * cols;
                                    for (int d = 0; d < cols; d++) newCentroids[offset + d] += row[d];
                                }
                            }
                        }
                    }
                }

                double maxShift = 0.0;
                bool hasEmptyCluster = false;
                for (int c = 0; c < k; c++)
                {
                    int count = clusterCounts[c];
                    if (count == 0)
                    {
                        hasEmptyCluster = true;
                        continue;
                    }

                    int offset = c * cols;
                    double shift = 0.0;
                    for (int d = 0; d < cols; d++)
                    {
                        float updated = (float)(newCentroids[offset + d] / count);
                        double diff = (double)updated - _centroids[offset + d];
                        shift += diff * diff;
                        _centroids[offset + d] = updated;
                    }
                    if (shift > maxShift) maxShift = shift;
                }

                if (hasEmptyCluster)
                {
                    double reseedShift = RelocateEmptyClustersRowMajor(rowMajorData, assignments, clusterCounts, k, rows, cols);
                    if (reseedShift > maxShift) maxShift = reseedShift;
                }

                if (maxShift < _tolerance)
                    break;
            }

            if (gpuSession != null)
            {
                gpuSession.Assign(_centroids, assignments);
            }
            else
            {
                unsafe
                {
                    fixed (float* pData = rowMajorData)
                    fixed (float* pCent = _centroids)
                    {
                        nint dataAddr = (nint)pData;
                        nint centAddr = (nint)pCent;
                        Parallel.For(0, rows, r =>
                        {
                            assignments[r] = KMeansKernels.FindNearestCentroid((float*)dataAddr + (long)r * cols, (float*)centAddr, k, cols);
                        });
                    }
                }
            }

            double inertia = ComputeInertiaRowMajor(rowMajorData, _centroids, assignments, rows, cols);
            if (inertia < bestInertia || bestCentroids == null)
            {
                bestInertia = inertia;
                bestCentroids = (float[])_centroids.Clone();
            }
        }

        _centroids = bestCentroids!;
        Inertia = bestInertia;
        UpdateCentroidNorms();
    }

    private static double ComputeInertiaRowMajor(ReadOnlySpan<float> data, float[] centroids, int[] assignments, int rows, int cols)
    {
        double total = 0.0;
        for (int r = 0; r < rows; r++)
        {
            int c = assignments[r];
            total += KMeansKernels.EuclideanDistanceSquared(
                data.Slice((int)((long)r * cols), cols),
                centroids.AsSpan(c * cols, cols));
        }
        return total;
    }

    private double RelocateEmptyClustersRowMajor(
        ReadOnlySpan<float> rowMajorData,
        int[] assignments,
        int[] clusterCounts,
        int k,
        int rows,
        int cols)
    {
        double maxShift = 0.0;
        bool[] claimed = new bool[rows];

        for (int c = 0; c < k; c++)
        {
            if (clusterCounts[c] > 0) continue;

            int bestRow = -1;
            double maxErr = 0.0;
            for (int r = 0; r < rows; r++)
            {
                if (claimed[r]) continue;
                int assignedCluster = assignments[r];
                double err = KMeansKernels.EuclideanDistanceSquared(
                    rowMajorData.Slice((int)((long)r * cols), cols),
                    _centroids.AsSpan(assignedCluster * cols, cols));
                if (err > maxErr)
                {
                    maxErr = err;
                    bestRow = r;
                }
            }

            if (bestRow >= 0 && maxErr > 0.0)
            {
                claimed[bestRow] = true;
                int offset = c * cols;
                ReadOnlySpan<float> sample = rowMajorData.Slice((int)((long)bestRow * cols), cols);
                double shift = 0.0;
                for (int d = 0; d < cols; d++)
                {
                    float updated = sample[d];
                    double diff = (double)updated - _centroids[offset + d];
                    shift += diff * diff;
                    _centroids[offset + d] = updated;
                }
                if (shift > maxShift) maxShift = shift;
            }
        }

        return maxShift;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void Predict(FeatureMatrix features, Span<int> clusterAssignments)
    {
        Predict(features, clusterAssignments, _target);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void Predict(FeatureMatrix features, Span<int> clusterAssignments, GpuTarget target)
    {
        ArgumentNullException.ThrowIfNull(features);
        if (_dimensions <= 0 || _centroids.Length == 0)
            throw new InvalidOperationException("KMeans must be fit before calling Predict.");

        int rows = features.Rows;
        int cols = features.Columns;
        if (rows == 0) return;

        if (cols != _dimensions)
            throw new ArgumentException($"Expected {_dimensions} features but got {cols}.", nameof(features));

        int k = _centroids.Length / _dimensions;
        if (k == 0)
            throw new InvalidOperationException("KMeans has no fitted centroids.");
        if (clusterAssignments.Length < rows)
            throw new ArgumentException("Cluster assignments span must be at least as large as the number of rows.", nameof(clusterAssignments));

        if (features.IsColumnar)
        {
            if (target is GpuTarget.Nvidia or GpuTarget.Amd or GpuTarget.Metal or GpuTarget.DualGpu)
            {
                int total = checked(rows * cols);
                float[] staged = ArrayPool<float>.Shared.Rent(total);
                try
                {
                    for (int c = 0; c < cols; c++)
                    {
                        ReadOnlySpan<float> col = features.GetColumn(c);
                        for (int r = 0; r < rows; r++) staged[(long)r * cols + c] = col[r];
                    }
                    GpuMlAccelerator.AssignClustersGpu(staged.AsSpan(0, total), _centroids, clusterAssignments, rows, k, cols, target);
                    return;
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(staged);
                }
            }

            ReadOnlyMemory<float>[] colMemories = new ReadOnlyMemory<float>[cols];
            for (int d = 0; d < cols; d++) colMemories[d] = features.GetColumnMemory(d);

            unsafe
            {
                fixed (int* pAssign = clusterAssignments)
                fixed (float* pCent = _centroids)
                {
                    nint assignAddr = (nint)pAssign;
                    nint centAddr = (nint)pCent;
                    Parallel.For(0, rows, r =>
                    {
                        float[]? rented = cols > 256 ? ArrayPool<float>.Shared.Rent(cols) : null;
                        try
                        {
                            Span<float> rowBuf = cols <= 256 ? stackalloc float[cols] : rented.AsSpan(0, cols);
                            for (int d = 0; d < cols; d++) rowBuf[d] = colMemories[d].Span[r];
                            fixed (float* pRow = rowBuf)
                            {
                                ((int*)assignAddr)[r] = KMeansKernels.FindNearestCentroid(pRow, (float*)centAddr, k, cols);
                            }
                        }
                        finally
                        {
                            if (rented != null) ArrayPool<float>.Shared.Return(rented);
                        }
                    });
                }
            }
            return;
        }

        if (GpuMlAccelerator.AssignClustersGpu(features.Span, _centroids, clusterAssignments, rows, k, cols, target))
        {
            return;
        }

        unsafe
        {
            fixed (float* pData = features.Span)
            fixed (float* pCent = _centroids)
            fixed (int* pAssign = clusterAssignments)
            {
                if (rows < 512 || Environment.ProcessorCount <= 1)
                {
                    KMeansKernels.PredictBatchExact(pData, pCent, 0, rows, cols, k, pAssign);
                    return;
                }

                int blockSize = rows < 2048 ? 512 : 1024;
                int numBlocks = (rows + blockSize - 1) / blockSize;
                nint dataAddr = (nint)pData;
                nint centAddr = (nint)pCent;
                nint assignAddr = (nint)pAssign;

                Parallel.For(0, numBlocks, b =>
                {
                    int startRow = b * blockSize;
                    int endRow = Math.Min(startRow + blockSize, rows);
                    KMeansKernels.PredictBatchExact((float*)dataAddr, (float*)centAddr, startRow, endRow, cols, k, (int*)assignAddr);
                });
            }
        }
    }

    private void FitColumnar(FeatureMatrix features)
    {
        int rows = features.Rows;
        int cols = features.Columns;
        _dimensions = cols;
        int k = Math.Min(_k, rows);

        ReadOnlyMemory<float>[] colMemories = new ReadOnlyMemory<float>[cols];
        for (int d = 0; d < cols; d++) colMemories[d] = features.GetColumnMemory(d);

        float[]? bestCentroids = null;
        double bestInertia = double.PositiveInfinity;
        int[] assignments = new int[rows];
        double[] newCentroids = new double[k * cols];
        int[] clusterCounts = new int[k];
        double[] minDistances = new double[rows];

        int numThreads = Math.Min(Environment.ProcessorCount, Math.Max(1, rows / 512));
        double[][] threadCentroids = numThreads > 1 ? new double[numThreads][] : Array.Empty<double[]>();
        int[][] threadCounts = numThreads > 1 ? new int[numThreads][] : Array.Empty<int[]>();
        for (int t = 0; t < numThreads && numThreads > 1; t++)
        {
            threadCentroids[t] = new double[k * cols];
            threadCounts[t] = new int[k];
        }

        for (int initIdx = 0; initIdx < _nInit; initIdx++)
        {
            _centroids = new float[k * cols];
            var rng = new Random(_seed + initIdx * 7919);

            int firstIdx = rng.Next(0, rows);
            for (int d = 0; d < cols; d++) _centroids[d] = colMemories[d].Span[firstIdx];
            Array.Fill(minDistances, double.MaxValue);

            for (int c = 1; c < k; c++)
            {
                int centroidOffset = (c - 1) * cols;
                Parallel.For(0, rows, r =>
                {
                    double d = 0.0;
                    for (int dim = 0; dim < cols; dim++)
                    {
                        double diff = (double)colMemories[dim].Span[r] - _centroids[centroidOffset + dim];
                        d += diff * diff;
                    }
                    if (d < minDistances[r]) minDistances[r] = d;
                });

                double sumDist = 0;
                for (int r = 0; r < rows; r++) sumDist += minDistances[r];

                double targetDist = rng.NextDouble() * sumDist;
                double cumulative = 0;
                int chosenIdx = rows - 1;
                for (int r = 0; r < rows; r++)
                {
                    cumulative += minDistances[r];
                    if (cumulative >= targetDist) { chosenIdx = r; break; }
                }

                int nextOffset = c * cols;
                for (int d = 0; d < cols; d++) _centroids[nextOffset + d] = colMemories[d].Span[chosenIdx];
            }

            for (int iter = 0; iter < _maxIterations; iter++)
            {
                Array.Clear(newCentroids);
                Array.Clear(clusterCounts);

                unsafe
                {
                    fixed (float* pCent = _centroids)
                    {
                        nint centAddr = (nint)pCent;
                        Parallel.For(0, rows, r =>
                        {
                            float[]? rented = cols > 256 ? ArrayPool<float>.Shared.Rent(cols) : null;
                            try
                            {
                                Span<float> rowBuf = cols <= 256 ? stackalloc float[cols] : rented.AsSpan(0, cols);
                                for (int d = 0; d < cols; d++) rowBuf[d] = colMemories[d].Span[r];
                                fixed (float* pRow = rowBuf)
                                {
                                    assignments[r] = KMeansKernels.FindNearestCentroid(pRow, (float*)centAddr, k, cols);
                                }
                            }
                            finally
                            {
                                if (rented != null) ArrayPool<float>.Shared.Return(rented);
                            }
                        });
                    }
                }

                if (numThreads > 1)
                {
                    Parallel.For(0, numThreads, t =>
                    {
                        Array.Clear(threadCentroids[t]);
                        Array.Clear(threadCounts[t]);
                        int startRow = t * rows / numThreads;
                        int endRow = (t == numThreads - 1) ? rows : (t + 1) * rows / numThreads;
                        double[] localCentroids = threadCentroids[t];
                        int[] localCounts = threadCounts[t];

                        for (int r = startRow; r < endRow; r++) localCounts[assignments[r]]++;
                        for (int d = 0; d < cols; d++)
                        {
                            ReadOnlySpan<float> colSpan = colMemories[d].Span;
                            for (int r = startRow; r < endRow; r++) localCentroids[assignments[r] * cols + d] += colSpan[r];
                        }
                    });

                    for (int t = 0; t < numThreads; t++)
                    {
                        double[] tCent = threadCentroids[t];
                        int[] tCnt = threadCounts[t];
                        for (int c = 0; c < k; c++) clusterCounts[c] += tCnt[c];
                        for (int i = 0; i < k * cols; i++) newCentroids[i] += tCent[i];
                    }
                }
                else
                {
                    for (int r = 0; r < rows; r++) clusterCounts[assignments[r]]++;
                    for (int d = 0; d < cols; d++)
                    {
                        ReadOnlySpan<float> colSpan = colMemories[d].Span;
                        for (int r = 0; r < rows; r++) newCentroids[assignments[r] * cols + d] += colSpan[r];
                    }
                }

                double maxShift = 0.0;
                bool hasEmptyCluster = false;
                for (int c = 0; c < k; c++)
                {
                    int count = clusterCounts[c];
                    if (count == 0) { hasEmptyCluster = true; continue; }

                    int offset = c * cols;
                    double shift = 0.0;
                    for (int d = 0; d < cols; d++)
                    {
                        float updated = (float)(newCentroids[offset + d] / count);
                        double diff = (double)updated - _centroids[offset + d];
                        shift += diff * diff;
                        _centroids[offset + d] = updated;
                    }
                    if (shift > maxShift) maxShift = shift;
                }

                if (hasEmptyCluster)
                {
                    double reseedShift = RelocateEmptyClustersColumnar(colMemories, assignments, clusterCounts, k, rows, cols);
                    if (reseedShift > maxShift) maxShift = reseedShift;
                }

                if (maxShift < _tolerance) break;
            }

            double inertia = 0.0;
            for (int r = 0; r < rows; r++)
            {
                int centOff = assignments[r] * cols;
                for (int d = 0; d < cols; d++)
                {
                    double diff = (double)colMemories[d].Span[r] - _centroids[centOff + d];
                    inertia += diff * diff;
                }
            }

            if (inertia < bestInertia || bestCentroids == null)
            {
                bestInertia = inertia;
                bestCentroids = (float[])_centroids.Clone();
            }
        }

        _centroids = bestCentroids!;
        Inertia = bestInertia;
        UpdateCentroidNorms();
    }

    private double RelocateEmptyClustersColumnar(
        ReadOnlyMemory<float>[] colMemories,
        int[] assignments,
        int[] clusterCounts,
        int k,
        int rows,
        int cols)
    {
        double maxShift = 0.0;
        bool[] claimed = new bool[rows];

        for (int c = 0; c < k; c++)
        {
            if (clusterCounts[c] > 0) continue;

            int bestRow = -1;
            double maxErr = 0.0;
            for (int r = 0; r < rows; r++)
            {
                if (claimed[r]) continue;
                int centOffset = assignments[r] * cols;
                double err = 0.0;
                for (int d = 0; d < cols; d++)
                {
                    double diff = (double)colMemories[d].Span[r] - _centroids[centOffset + d];
                    err += diff * diff;
                }
                if (err > maxErr) { maxErr = err; bestRow = r; }
            }

            if (bestRow >= 0 && maxErr > 0.0)
            {
                claimed[bestRow] = true;
                int offset = c * cols;
                double shift = 0.0;
                for (int d = 0; d < cols; d++)
                {
                    float updated = colMemories[d].Span[bestRow];
                    double diff = (double)updated - _centroids[offset + d];
                    shift += diff * diff;
                    _centroids[offset + d] = updated;
                }
                if (shift > maxShift) maxShift = shift;
            }
        }

        return maxShift;
    }

    private void UpdateCentroidNorms()
    {
        if (_dimensions <= 0 || _centroids.Length == 0) return;

        int k = Math.Min(_k, _centroids.Length / _dimensions);
        if (_centroidNormsSq.Length != k) _centroidNormsSq = new float[k];

        for (int c = 0; c < k; c++)
        {
            double sum = 0.0;
            int offset = c * _dimensions;
            for (int d = 0; d < _dimensions; d++)
            {
                double v = _centroids[offset + d];
                sum += v * v;
            }
            _centroidNormsSq[c] = (float)sum;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public unsafe int PredictRow(ReadOnlySpan<float> row)
    {
        if (_dimensions <= 0 || _centroids.Length == 0)
            throw new InvalidOperationException("KMeans must be fit before calling PredictRow.");
        if (row.Length != _dimensions)
            throw new ArgumentException($"Expected {_dimensions} features but got {row.Length}.", nameof(row));

        int actualK = _centroids.Length / _dimensions;
        fixed (float* pRow = row)
        fixed (float* pCent = _centroids)
        {
            return KMeansKernels.FindNearestCentroid(pRow, pCent, actualK, _dimensions);
        }
    }

    internal void RestoreState(float[] centroids, int dimensions, double inertia)
    {
        _centroids = (float[])centroids.Clone();
        _dimensions = dimensions;
        Inertia = inertia;
        UpdateCentroidNorms();
    }
}
