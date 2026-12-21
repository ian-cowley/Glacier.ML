using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using Glacier.ML.Compute;
using Glacier.ML.Core;

namespace Glacier.ML.Clustering;

/// <summary>
/// Hierarchical Density-Based Spatial Clustering of Applications with Noise (HDBSCAN).
/// Computes core distances via SIMD/GPU k-NN, constructs the exact Mutual Reachability Minimum Spanning Tree,
/// condenses the hierarchy by <c>minClusterSize</c>, and extracts stability-optimal clusters plus GLOSH outlier scores.
/// </summary>
public sealed class Hdbscan : IUnsupervisedEstimator<Hdbscan>
{
    private readonly int _minClusterSize;
    private readonly int _minSamples;
    private readonly GpuTarget _target;

    public int MinClusterSize => _minClusterSize;
    public int MinSamples => _minSamples;
    public int[] Labels { get; private set; } = Array.Empty<int>();
    public float[] Probabilities { get; private set; } = Array.Empty<float>();
    public float[] OutlierScores { get; private set; } = Array.Empty<float>();
    public int ClusterCount { get; private set; }

    public Hdbscan(int minClusterSize = 5, int minSamples = 0, GpuTarget target = GpuTarget.Auto)
    {
        if (minClusterSize < 2) throw new ArgumentOutOfRangeException(nameof(minClusterSize));
        if (minSamples < 0) throw new ArgumentOutOfRangeException(nameof(minSamples));
        _minClusterSize = minClusterSize;
        _minSamples = minSamples == 0 ? minClusterSize : minSamples;
        _target = target;
    }

    Hdbscan IUnsupervisedEstimator<Hdbscan>.Fit(FeatureMatrix features)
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

        if (n < _minClusterSize)
        {
            Labels = new int[n];
            Array.Fill(Labels, -1);
            Probabilities = new float[n];
            OutlierScores = new float[n];
            ClusterCount = 0;
            return;
        }

        float[] data = new float[checked(n * d)];
        for (int r = 0; r < n; r++) features.CopyRowTo(r, data.AsSpan(r * d, d));

        // 1. Compute core distance = distance to k-th nearest neighbor (k = min(minSamples, n - 1))
        int kCore = Math.Min(_minSamples, n - 1);
        float[] coreDist = new float[n];
        ComputeCoreDistances(data, n, d, kCore, coreDist, _target);

        // 2. Construct Mutual Reachability MST via O(N) memory Prim's algorithm
        var mstEdges = BuildMutualReachabilityMst(data, coreDist, n, d);
        Array.Sort(mstEdges, (a, b) => a.Weight.CompareTo(b.Weight));

        // 3. Build single-linkage dendrogram via Union-Find
        int[] parent = new int[2 * n - 1];
        int[] size = new int[2 * n - 1];
        for (int i = 0; i < n; i++) { parent[i] = i; size[i] = 1; }

        int FindRoot(int x)
        {
            while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
            return x;
        }

        int[] leftChild = new int[n - 1];
        int[] rightChild = new int[n - 1];
        double[] mergeLambda = new double[n - 1];
        int[] mergeSize = new int[n - 1];

        for (int e = 0; e < mstEdges.Length; e++)
        {
            int ra = FindRoot(mstEdges[e].U);
            int rb = FindRoot(mstEdges[e].V);
            int nodeId = n + e;
            leftChild[e] = ra;
            rightChild[e] = rb;
            double dist = Math.Max(mstEdges[e].Weight, 1e-12);
            mergeLambda[e] = 1.0 / dist;
            mergeSize[e] = size[ra] + size[rb];

            parent[ra] = nodeId;
            parent[rb] = nodeId;
            parent[nodeId] = nodeId;
            size[nodeId] = mergeSize[e];
        }

        // 4. Condense tree and compute Excess-of-Mass stability
        ExtractCondensedClusters(n, leftChild, rightChild, mergeLambda, mergeSize);
    }

    private static void ComputeCoreDistances(float[] data, int n, int d, int kCore, float[] coreDist, GpuTarget target)
    {
        if (kCore <= 0)
        {
            Array.Clear(coreDist);
            return;
        }

        if (target is GpuTarget.Nvidia or GpuTarget.Amd or GpuTarget.Metal or GpuTarget.DualGpu ||
            (target == GpuTarget.Auto && (long)n * n * d >= 8_000_000 && n <= 16384 && GpuMlAccelerator.IsGpuAvailable))
        {
            int batch = Math.Min(n, 2048);
            float[] distSqBlock = new float[batch * n];
            float[] rowDists = new float[n];
            bool allOk = true;
            for (int start = 0; start < n; start += batch)
            {
                int qCount = Math.Min(batch, n - start);
                if (!GpuMlAccelerator.TryComputeKnnDistSq(data, data, distSqBlock, qCount, n, d, start, target))
                {
                    if (target != GpuTarget.Auto)
                        throw new InvalidOperationException($"GPU k-NN distance computation failed for explicit target {target}.");
                    allOk = false;
                    break;
                }
                for (int q = 0; q < qCount; q++)
                {
                    Array.Copy(distSqBlock, q * n, rowDists, 0, n);
                    Array.Sort(rowDists);
                    coreDist[start + q] = MathF.Sqrt(Math.Max(0f, rowDists[kCore]));
                }
            }
            if (allOk) return;
        }

        Parallel.For(0, n, i =>
        {
            float[] dists = new float[n];
            var xi = data.AsSpan(i * d, d);
            for (int j = 0; j < n; j++)
            {
                dists[j] = i == j ? 0f : KMeansKernels.EuclideanDistanceSquared(xi, data.AsSpan(j * d, d));
            }
            Array.Sort(dists);
            coreDist[i] = MathF.Sqrt(Math.Max(0f, dists[kCore]));
        });
    }

    private readonly record struct MstEdge(int U, int V, float Weight);

    private static MstEdge[] BuildMutualReachabilityMst(float[] data, float[] coreDist, int n, int d)
    {
        var edges = new MstEdge[n - 1];
        bool[] inTree = new bool[n];
        float[] minW = new float[n];
        int[] minPartner = new int[n];

        Array.Fill(minW, float.PositiveInfinity);
        int curr = 0;
        inTree[0] = true;

        for (int step = 0; step < n - 1; step++)
        {
            var xCurr = data.AsSpan(curr * d, d);
            float cCurr = coreDist[curr];

            int nextNode = -1;
            float bestW = float.PositiveInfinity;

            for (int j = 0; j < n; j++)
            {
                if (inTree[j]) continue;
                float rawDist = MathF.Sqrt(Math.Max(0f, KMeansKernels.EuclideanDistanceSquared(xCurr, data.AsSpan(j * d, d))));
                float mrDist = MathF.Max(rawDist, MathF.Max(cCurr, coreDist[j]));
                if (mrDist < minW[j])
                {
                    minW[j] = mrDist;
                    minPartner[j] = curr;
                }
                if (minW[j] < bestW)
                {
                    bestW = minW[j];
                    nextNode = j;
                }
            }

            if (nextNode < 0) break;
            inTree[nextNode] = true;
            edges[step] = new MstEdge(minPartner[nextNode], nextNode, bestW);
            curr = nextNode;
        }

        return edges;
    }

    private void ExtractCondensedClusters(int n, int[] leftChild, int[] rightChild, double[] mergeLambda, int[] mergeSize)
    {
        int rootNode = 2 * n - 2;
        var condensedEntries = new List<(int parentCluster, int child, double lambda, int size)>();
        var clusterIdMap = new Dictionary<int, int> { [rootNode] = 0 };
        int nextClusterId = 1;

        var pointCluster = new int[n];
        var pointLambda = new double[n];
        Array.Fill(pointCluster, 0);

        void AssignLeavesToCluster(int startNode, int cluster, double lam)
        {
            var leafStack = new Stack<int>();
            leafStack.Push(startNode);
            while (leafStack.Count > 0)
            {
                int node = leafStack.Pop();
                if (node < n)
                {
                    pointCluster[node] = cluster;
                    pointLambda[node] = lam;
                    continue;
                }
                int eIdx = node - n;
                leafStack.Push(rightChild[eIdx]);
                leafStack.Push(leftChild[eIdx]);
            }
        }

        var condenseStack = new Stack<(int Node, int Cluster)>();
        condenseStack.Push((rootNode, 0));
        while (condenseStack.Count > 0)
        {
            var (node, currentCluster) = condenseStack.Pop();
            if (node < n) continue;

            int eIdx = node - n;
            int lc = leftChild[eIdx];
            int rc = rightChild[eIdx];
            double lam = mergeLambda[eIdx];
            int lcSize = lc < n ? 1 : mergeSize[lc - n];
            int rcSize = rc < n ? 1 : mergeSize[rc - n];

            bool lcBig = lcSize >= _minClusterSize;
            bool rcBig = rcSize >= _minClusterSize;

            if (lcBig && rcBig)
            {
                int cL = nextClusterId++;
                int cR = nextClusterId++;
                clusterIdMap[lc] = cL;
                clusterIdMap[rc] = cR;
                condensedEntries.Add((currentCluster, cL, lam, lcSize));
                condensedEntries.Add((currentCluster, cR, lam, rcSize));
                condenseStack.Push((rc, cR));
                condenseStack.Push((lc, cL));
            }
            else if (!lcBig && !rcBig)
            {
                AssignLeavesToCluster(lc, currentCluster, lam);
                AssignLeavesToCluster(rc, currentCluster, lam);
            }
            else if (lcBig)
            {
                AssignLeavesToCluster(rc, currentCluster, lam);
                condenseStack.Push((lc, currentCluster));
            }
            else
            {
                AssignLeavesToCluster(lc, currentCluster, lam);
                condenseStack.Push((rc, currentCluster));
            }
        }

        int numClusters = nextClusterId;
        double[] birthLambda = new double[numClusters];
        double[] stability = new double[numClusters];
        var children = new List<int>[numClusters];
        for (int c = 0; c < numClusters; c++) children[c] = new List<int>();

        foreach (var entry in condensedEntries)
        {
            birthLambda[entry.child] = entry.lambda;
            children[entry.parentCluster].Add(entry.child);
            stability[entry.parentCluster] += (entry.lambda - birthLambda[entry.parentCluster]) * entry.size;
        }

        for (int i = 0; i < n; i++)
        {
            int c = pointCluster[i];
            stability[c] += Math.Max(0.0, pointLambda[i] - birthLambda[c]);
        }

        // Bottom-up Excess of Mass selection (skipping root cluster 0 unless single-cluster fallback)
        bool[] selected = new bool[numClusters];
        double[] subtreeStab = (double[])stability.Clone();

        void UnselectDescendants(int root)
        {
            var stack = new Stack<int>();
            stack.Push(root);
            while (stack.Count > 0)
            {
                int cur = stack.Pop();
                selected[cur] = false;
                foreach (int ch in children[cur]) stack.Push(ch);
            }
        }

        for (int c = numClusters - 1; c >= 1; c--)
        {
            if (children[c].Count == 0)
            {
                selected[c] = true;
                continue;
            }

            double childSum = 0.0;
            foreach (int ch in children[c]) childSum += subtreeStab[ch];

            if (stability[c] > childSum)
            {
                selected[c] = true;
                UnselectDescendants(c);
                selected[c] = true;
                subtreeStab[c] = stability[c];
            }
            else
            {
                selected[c] = false;
                subtreeStab[c] = childSum;
            }
        }

        // Map selected cluster IDs to 0..C-1; ancestor-check each point
        var parentCluster = new int[numClusters];
        Array.Fill(parentCluster, -1);
        foreach (var entry in condensedEntries) parentCluster[entry.child] = entry.parentCluster;

        var denseMap = new int[numClusters];
        Array.Fill(denseMap, -1);
        int finalCount = 0;
        for (int c = 1; c < numClusters; c++)
        {
            if (selected[c]) denseMap[c] = finalCount++;
        }

        Labels = new int[n];
        Probabilities = new float[n];
        OutlierScores = new float[n];
        double[] maxLam = new double[Math.Max(1, finalCount)];

        for (int i = 0; i < n; i++)
        {
            int c = pointCluster[i];
            int assigned = -1;
            int walker = c;
            while (walker > 0)
            {
                if (denseMap[walker] >= 0) { assigned = denseMap[walker]; break; }
                walker = parentCluster[walker];
            }
            Labels[i] = assigned;
            if (assigned >= 0 && pointLambda[i] > maxLam[assigned]) maxLam[assigned] = pointLambda[i];
        }

        for (int i = 0; i < n; i++)
        {
            int lbl = Labels[i];
            if (lbl < 0)
            {
                Probabilities[i] = 0f;
                OutlierScores[i] = 1.0f;
            }
            else
            {
                double p = maxLam[lbl] > 0.0 ? Math.Clamp(pointLambda[i] / maxLam[lbl], 0.0, 1.0) : 1.0;
                Probabilities[i] = (float)p;
                OutlierScores[i] = (float)(1.0 - p);
            }
        }

        ClusterCount = finalCount;
    }
}
