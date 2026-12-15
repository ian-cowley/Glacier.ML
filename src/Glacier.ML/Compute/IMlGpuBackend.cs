using System;
using Glacier.ML.Core;

namespace Glacier.ML.Compute;

internal interface IGpuKMeansSession : IDisposable
{
    void Assign(ReadOnlySpan<float> centroids, Span<int> assignments);
    void Reduce(ReadOnlySpan<int> assignments, Span<float> centroidSums, Span<int> clusterCounts);
}

internal interface IGpuGbdtSession : IDisposable
{
    void UploadIterationState(ReadOnlySpan<float> grad, ReadOnlySpan<float> hess, ReadOnlySpan<int> sampleOrder);
    void BuildHistogram(int featureIndex, int offset, int count, Span<float> outBinG, Span<float> outBinH, Span<int> outBinC);
}

internal interface IMlGpuBackend
{
    GpuTarget Kind { get; }
    bool IsAvailable { get; }
    string DeviceName { get; }
    int WarpSize { get; }
    int MultiprocessorCount { get; }

    void VectorAdd(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> destination);
    void VectorFma(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> destination, float scalar);
    void KMeansAssign(ReadOnlySpan<float> samples, ReadOnlySpan<float> centroids, Span<int> assignments, int n, int k, int d);

    IGpuKMeansSession CreateKMeansSession(ReadOnlySpan<float> samples, int n, int k, int d);
    IGpuGbdtSession CreateGbdtSession(byte[][] trBins, int nRows, int nFeat);

    void ComputeTreeShapLeaf(
        ReadOnlySpan<float> samples,
        int nRows,
        int nCols,
        int nLeaves,
        ReadOnlySpan<int> leafCondStart,
        ReadOnlySpan<int> leafCondLen,
        ReadOnlySpan<float> leafValues,
        ReadOnlySpan<int> condFeat,
        ReadOnlySpan<float> condMin,
        ReadOnlySpan<float> condMax,
        ReadOnlySpan<byte> condAllowNan,
        ReadOnlySpan<float> condQ,
        ReadOnlySpan<float> shapWeights,
        Span<float> outShap);

    void ComputeKnnDistSq(
        ReadOnlySpan<float> queries,
        ReadOnlySpan<float> corpus,
        Span<float> outDistSq,
        int nQueries,
        int nCorpus,
        int d,
        int queryOffset);
}
