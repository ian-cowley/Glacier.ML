using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using Glacier.ML.Core;

namespace Glacier.ML.Clustering;

/// <summary>
/// Streaming Mini-Batch K-Means clusterer for large datasets with online per-cluster count updates.
/// </summary>
public sealed class MiniBatchKMeans : IUnsupervisedEstimator<MiniBatchKMeans>
{
    private readonly int _k;
    private readonly int _batchSize;
    private readonly int _maxIterations;
    private readonly int _seed;

    private float[] _centroids = Array.Empty<float>();
    private int[] _counts = Array.Empty<int>();
    private int _dimensions;

    public int K => _k;
    public int BatchSize => _batchSize;
    public int Dimensions => _dimensions;
    public float[] Centroids => _centroids;

    public MiniBatchKMeans(int k = 8, int batchSize = 1024, int maxIterations = 100, int seed = 42)
    {
        if (k <= 0) throw new ArgumentOutOfRangeException(nameof(k));
        if (batchSize <= 0) throw new ArgumentOutOfRangeException(nameof(batchSize));
        if (maxIterations <= 0) throw new ArgumentOutOfRangeException(nameof(maxIterations));

        _k = k;
        _batchSize = batchSize;
        _maxIterations = maxIterations;
        _seed = seed;
    }

    MiniBatchKMeans IUnsupervisedEstimator<MiniBatchKMeans>.Fit(FeatureMatrix features)
    {
        Fit(features);
        return this;
    }

    public void Fit(FeatureMatrix features)
    {
        ArgumentNullException.ThrowIfNull(features);
        int rows = features.Rows;
        int cols = features.Columns;
        if (rows <= 0 || cols <= 0) throw new ArgumentException("FeatureMatrix must be non-empty.");

        _dimensions = cols;
        int k = Math.Min(_k, rows);
        int bSize = Math.Min(_batchSize, rows);
        _centroids = new float[k * cols];
        _counts = new int[k];

        var rng = new Random(_seed);
        // Initialize k centroids from distinct random rows
        for (int c = 0; c < k; c++)
        {
            int r = rng.Next(rows);
            features.CopyRowTo(r, _centroids.AsSpan(c * cols, cols));
        }

        int[] batchIdx = new int[bSize];
        int[] batchAssign = new int[bSize];
        float[] rowBuf = new float[cols];

        for (int iter = 0; iter < _maxIterations; iter++)
        {
            for (int i = 0; i < bSize; i++) batchIdx[i] = rng.Next(rows);

            for (int i = 0; i < bSize; i++)
            {
                features.CopyRowTo(batchIdx[i], rowBuf);
                batchAssign[i] = KMeansKernels.FindNearestCentroid(rowBuf, _centroids, k, cols);
            }

            for (int i = 0; i < bSize; i++)
            {
                int c = batchAssign[i];
                _counts[c]++;
                float eta = 1.0f / _counts[c];
                features.CopyRowTo(batchIdx[i], rowBuf);
                int cOff = c * cols;
                for (int d = 0; d < cols; d++)
                {
                    _centroids[cOff + d] = (1.0f - eta) * _centroids[cOff + d] + eta * rowBuf[d];
                }
            }
        }
    }

    public void Predict(FeatureMatrix features, Span<int> assignments)
    {
        ArgumentNullException.ThrowIfNull(features);
        if (_dimensions <= 0 || _centroids.Length == 0)
            throw new InvalidOperationException("MiniBatchKMeans must be fit first.");
        if (features.Columns != _dimensions)
            throw new ArgumentException($"Expected {_dimensions} features.", nameof(features));
        if (assignments.Length < features.Rows)
            throw new ArgumentException("Assignments span too small.", nameof(assignments));

        int k = _centroids.Length / _dimensions;
        float[] rowBuf = new float[_dimensions];
        for (int r = 0; r < features.Rows; r++)
        {
            features.CopyRowTo(r, rowBuf);
            assignments[r] = KMeansKernels.FindNearestCentroid(rowBuf, _centroids, k, _dimensions);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public int PredictRow(ReadOnlySpan<float> row)
    {
        if (_dimensions <= 0 || _centroids.Length == 0)
            throw new InvalidOperationException("MiniBatchKMeans must be fit first.");
        if (row.Length != _dimensions)
            throw new ArgumentException($"Expected {_dimensions} features.", nameof(row));
        return KMeansKernels.FindNearestCentroid(row, _centroids, _centroids.Length / _dimensions, _dimensions);
    }
}
