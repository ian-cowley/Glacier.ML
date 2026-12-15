using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using Glacier.ML.Core;

namespace Glacier.ML.Anomaly;

/// <summary>
/// Isolation Forest &amp; Extended Isolation Forest (EIF, Hariri et al.) anomaly detector.
/// Supports axis-aligned splits (<c>extensionLevel = 0</c>) for <c>0.0 B/op</c> single-row scoring
/// and random hyperplane splits (<c>extensionLevel &gt;= 1</c>) to eliminate axis-parallel bias artifacts.
/// </summary>
public sealed class IsolationForest : IUnsupervisedEstimator<IsolationForest>, IPredictor
{
    private readonly struct IsoNode
    {
        public readonly int FeatureIndex; // -1 for leaf
        public readonly float Threshold;
        public readonly int LeftChild;
        public readonly int RightChild;
        public readonly int Size;
        public readonly int HyperplaneOffset; // >= 0 in EIF mode

        public IsoNode(int feat, float thresh, int left, int right, int size, int hpOffset)
        {
            FeatureIndex = feat;
            Threshold = thresh;
            LeftChild = left;
            RightChild = right;
            Size = size;
            HyperplaneOffset = hpOffset;
        }
    }

    private readonly int _nEstimators;
    private readonly int _maxSamples;
    private readonly float _contamination;
    private readonly int _extensionLevel;
    private readonly int _seed;

    private IsoNode[][] _trees = Array.Empty<IsoNode[]>();
    private float[][] _treeHyperplanes = Array.Empty<float[]>();
    private int _nFeatures;
    private float _cNorm;
    private float _thresholdScore = 0.5f;

    public int NEstimators => _nEstimators;
    public int MaxSamples => _maxSamples;
    public int ExtensionLevel => _extensionLevel;
    public float Contamination => _contamination;
    public float ThresholdScore => _thresholdScore;

    public IsolationForest(
        int nEstimators = 100,
        int maxSamples = 256,
        float contamination = 0.05f,
        int extensionLevel = 0,
        int seed = 42)
    {
        if (nEstimators <= 0) throw new ArgumentOutOfRangeException(nameof(nEstimators));
        if (maxSamples < 2) throw new ArgumentOutOfRangeException(nameof(maxSamples));
        if (!float.IsFinite(contamination) || contamination <= 0f || contamination >= 0.5f)
            throw new ArgumentOutOfRangeException(nameof(contamination), "Contamination must be in (0, 0.5).");
        if (extensionLevel < 0) throw new ArgumentOutOfRangeException(nameof(extensionLevel));

        _nEstimators = nEstimators;
        _maxSamples = maxSamples;
        _contamination = contamination;
        _extensionLevel = extensionLevel;
        _seed = seed;
    }

    IsolationForest IUnsupervisedEstimator<IsolationForest>.Fit(FeatureMatrix features)
    {
        Fit(features);
        return this;
    }

    public void Fit(FeatureMatrix features)
    {
        ArgumentNullException.ThrowIfNull(features);
        int n = features.Rows;
        int d = features.Columns;
        if (n <= 0 || d <= 0) throw new ArgumentException("FeatureMatrix must be non-empty.");

        _nFeatures = d;
        int psi = Math.Min(_maxSamples, n);
        int maxDepth = Math.Max(1, (int)Math.Ceiling(Math.Log2(psi)));
        _cNorm = AveragePathLength(psi);

        float[] data = new float[checked(n * d)];
        for (int r = 0; r < n; r++) features.CopyRowTo(r, data.AsSpan(r * d, d));

        _trees = new IsoNode[_nEstimators][];
        _treeHyperplanes = new float[_nEstimators][];

        int extLvl = Math.Min(_extensionLevel, d - 1);

        Parallel.For(0, _nEstimators, t =>
        {
            var rng = new Random(_seed + t * 131);
            int[] sampleIdx = new int[psi];
            for (int i = 0; i < psi; i++) sampleIdx[i] = rng.Next(n);

            var nodes = new List<IsoNode>(psi * 2);
            var hyperplanes = new List<float>();

            int Build(int offset, int count, int depth)
            {
                if (depth >= maxDepth || count <= 1)
                {
                    int idx = nodes.Count;
                    nodes.Add(new IsoNode(-1, 0f, -1, -1, count, -1));
                    return idx;
                }

                if (extLvl == 0)
                {
                    int feat = rng.Next(d);
                    float minV = float.PositiveInfinity, maxV = float.NegativeInfinity;
                    for (int i = 0; i < count; i++)
                    {
                        float v = data[sampleIdx[offset + i] * d + feat];
                        if (v < minV) minV = v;
                        if (v > maxV) maxV = v;
                    }
                    if (!float.IsFinite(minV) || maxV <= minV)
                    {
                        int idx = nodes.Count;
                        nodes.Add(new IsoNode(-1, 0f, -1, -1, count, -1));
                        return idx;
                    }

                    float split = minV + (float)rng.NextDouble() * (maxV - minV);
                    int l = offset, r = offset + count - 1;
                    while (l <= r)
                    {
                        if (data[sampleIdx[l] * d + feat] <= split) l++;
                        else { (sampleIdx[l], sampleIdx[r]) = (sampleIdx[r], sampleIdx[l]); r--; }
                    }
                    int lc = l - offset;
                    if (lc == 0 || lc == count)
                    {
                        int idx = nodes.Count;
                        nodes.Add(new IsoNode(-1, 0f, -1, -1, count, -1));
                        return idx;
                    }

                    int nodeIdx = nodes.Count;
                    nodes.Add(default);
                    int leftId = Build(offset, lc, depth + 1);
                    int rightId = Build(l, count - lc, depth + 1);
                    nodes[nodeIdx] = new IsoNode(feat, split, leftId, rightId, count, -1);
                    return nodeIdx;
                }
                else
                {
                    // Extended Isolation Forest: random hyperplane normal (extLvl+1 active dims) + intercept point p in bounding box
                    float[] normal = new float[d];
                    int[] dims = new int[d];
                    for (int j = 0; j < d; j++) dims[j] = j;
                    int activeDims = extLvl + 1;
                    for (int j = 0; j < activeDims; j++)
                    {
                        int swap = j + rng.Next(d - j);
                        (dims[j], dims[swap]) = (dims[swap], dims[j]);
                        double u1 = Math.Max(1e-12, rng.NextDouble());
                        double u2 = rng.NextDouble();
                        normal[dims[j]] = (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2));
                    }

                    float minProj = float.PositiveInfinity, maxProj = float.NegativeInfinity;
                    for (int i = 0; i < count; i++)
                    {
                        int rOff = sampleIdx[offset + i] * d;
                        float proj = 0f;
                        for (int j = 0; j < activeDims; j++)
                        {
                            int dj = dims[j];
                            proj += data[rOff + dj] * normal[dj];
                        }
                        if (proj < minProj) minProj = proj;
                        if (proj > maxProj) maxProj = proj;
                    }

                    if (!float.IsFinite(minProj) || maxProj <= minProj)
                    {
                        int idx = nodes.Count;
                        nodes.Add(new IsoNode(-1, 0f, -1, -1, count, -1));
                        return idx;
                    }

                    float splitProj = minProj + (float)rng.NextDouble() * (maxProj - minProj);
                    int l = offset, r = offset + count - 1;
                    while (l <= r)
                    {
                        int rOff = sampleIdx[l] * d;
                        float proj = 0f;
                        for (int j = 0; j < activeDims; j++) { int dj = dims[j]; proj += data[rOff + dj] * normal[dj]; }
                        if (proj <= splitProj) l++;
                        else { (sampleIdx[l], sampleIdx[r]) = (sampleIdx[r], sampleIdx[l]); r--; }
                    }

                    int lc = l - offset;
                    if (lc == 0 || lc == count)
                    {
                        int idx = nodes.Count;
                        nodes.Add(new IsoNode(-1, 0f, -1, -1, count, -1));
                        return idx;
                    }

                    int hpOff = hyperplanes.Count;
                    for (int j = 0; j < d; j++) hyperplanes.Add(normal[j]);

                    int nodeIdx = nodes.Count;
                    nodes.Add(default);
                    int leftId = Build(offset, lc, depth + 1);
                    int rightId = Build(l, count - lc, depth + 1);
                    nodes[nodeIdx] = new IsoNode(0, splitProj, leftId, rightId, count, hpOff);
                    return nodeIdx;
                }
            }

            Build(0, psi, 0);
            _trees[t] = nodes.ToArray();
            _treeHyperplanes[t] = hyperplanes.ToArray();
        });

        // Calibrate anomaly score threshold from training contamination quantile
        float[] trainScores = new float[n];
        ScoreSamples(features, trainScores);
        Array.Sort(trainScores);
        int qIdx = Math.Clamp((int)Math.Floor((1.0f - _contamination) * (n - 1)), 0, n - 1);
        _thresholdScore = trainScores[qIdx];
    }

    public void ScoreSamples(FeatureMatrix features, Span<float> anomalyScores)
    {
        ArgumentNullException.ThrowIfNull(features);
        if (_trees.Length == 0 || _nFeatures <= 0)
            throw new InvalidOperationException("IsolationForest must be fit first.");
        if (features.Columns != _nFeatures)
            throw new ArgumentException($"Expected {_nFeatures} features.", nameof(features));
        if (anomalyScores.Length < features.Rows)
            throw new ArgumentException("AnomalyScores span too small.");

        float[] rowBuf = new float[_nFeatures];
        for (int r = 0; r < features.Rows; r++)
        {
            features.CopyRowTo(r, rowBuf);
            anomalyScores[r] = ScoreRow(rowBuf);
        }
    }

    /// <summary>
    /// Returns the anomaly score in (0, 1] (closer to 1.0 = stronger anomaly; ~0.5 = normal).
    /// Allocates <c>0.0 B/op</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float ScoreRow(ReadOnlySpan<float> row)
    {
        if (_trees.Length == 0 || _nFeatures <= 0)
            throw new InvalidOperationException("IsolationForest must be fit first.");
        if (row.Length != _nFeatures)
            throw new ArgumentException($"Expected {_nFeatures} features.", nameof(row));

        double totalPath = 0.0;
        for (int t = 0; t < _trees.Length; t++)
        {
            IsoNode[] nodes = _trees[t];
            float[] hp = _treeHyperplanes[t];
            int idx = 0;
            int depth = 0;

            while (nodes[idx].FeatureIndex >= 0)
            {
                ref readonly IsoNode node = ref nodes[idx];
                bool goLeft;
                if (node.HyperplaneOffset >= 0)
                {
                    float proj = 0f;
                    int hpOff = node.HyperplaneOffset;
                    for (int j = 0; j < _nFeatures; j++) proj += row[j] * hp[hpOff + j];
                    goLeft = proj <= node.Threshold;
                }
                else
                {
                    goLeft = row[node.FeatureIndex] <= node.Threshold;
                }

                idx = goLeft ? node.LeftChild : node.RightChild;
                depth++;
            }

            totalPath += depth + AveragePathLength(nodes[idx].Size);
        }

        double meanPath = totalPath / _trees.Length;
        return (float)Math.Pow(2.0, -meanPath / Math.Max(1e-6, _cNorm));
    }

    /// <summary>
    /// Predicts <c>-1.0f</c> for anomalies and <c>1.0f</c> for inliers.
    /// </summary>
    public void Predict(FeatureMatrix features, Span<float> predictions)
    {
        ScoreSamples(features, predictions);
        for (int i = 0; i < features.Rows; i++)
        {
            predictions[i] = predictions[i] > _thresholdScore ? -1.0f : 1.0f;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float PredictRow(ReadOnlySpan<float> row)
        => ScoreRow(row) > _thresholdScore ? -1.0f : 1.0f;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float AveragePathLength(int n)
    {
        if (n <= 1) return 0f;
        if (n == 2) return 1f;
        double h = Math.Log(n - 1.0) + 0.57721566490153286;
        return (float)(2.0 * h - (2.0 * (n - 1.0) / n));
    }
}
