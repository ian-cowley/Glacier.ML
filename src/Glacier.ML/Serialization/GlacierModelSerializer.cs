using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using Glacier.ML.Clustering;
using Glacier.ML.Core;
using Glacier.ML.Linear;
using Glacier.ML.Trees;

namespace Glacier.ML.Serialization;

/// <summary>
/// AOT-safe, zero-reflection versioned binary serializer for trained Glacier.ML models,
/// with optional source-generated JSON manifest metadata.
/// </summary>
public static partial class GlacierModelSerializer
{
    private const uint MagicHeader = 0x52434C47; // "GLCR"
    private const int CurrentFormatVersion = 2;
    private const int MaxArrayElements = 64 * 1024 * 1024;
    private const int MaxTreeCount = 100_000;
    private const int MaxNodesPerTree = 1_000_000;
    private const int MaxMaskCount = 64 * 1024 * 1024;
    private const int MaxFeatures = 1_000_000;
    private const int MaxTreeDepthLimit = 1024;

    private enum ModelKind : byte
    {
        LinearRegression = 1,
        LogisticRegression = 2,
        ResidualLogisticRegression = 3,
        DecisionTree = 4,
        RandomForest = 5,
        GradientBoostedClassifier = 6,
        GradientBoostedRegressor = 7,
        KMeans = 8
    }

    public sealed record ModelManifest(
        string ModelType,
        int FormatVersion,
        int FeatureCount,
        int ParameterCount,
        DateTimeOffset SavedUtc);

    // ---- File path helpers ----
    public static void Save(string path, FastLinearRegression model) => SaveToFile(path, model, Save);
    public static void Save(string path, FastLogisticRegression model) => SaveToFile(path, model, Save);
    public static void Save(string path, ResidualLogisticRegression model) => SaveToFile(path, model, Save);
    public static void Save(string path, FastDecisionTree model) => SaveToFile(path, model, Save);
    public static void Save(string path, FastRandomForest model) => SaveToFile(path, model, Save);
    public static void Save(string path, FastGradientBoostedClassifier model) => SaveToFile(path, model, Save);
    public static void Save(string path, FastGradientBoostedRegressor model) => SaveToFile(path, model, Save);
    public static void Save(string path, KMeans model) => SaveToFile(path, model, Save);

    public static FastLinearRegression LoadLinearRegression(string path) => LoadFromFile(path, LoadLinearRegression);
    public static FastLogisticRegression LoadLogisticRegression(string path) => LoadFromFile(path, LoadLogisticRegression);
    public static ResidualLogisticRegression LoadResidualLogisticRegression(string path) => LoadFromFile(path, LoadResidualLogisticRegression);
    public static FastDecisionTree LoadDecisionTree(string path) => LoadFromFile(path, LoadDecisionTree);
    public static FastRandomForest LoadRandomForest(string path) => LoadFromFile(path, LoadRandomForest);
    public static FastGradientBoostedClassifier LoadGradientBoostedClassifier(string path) => LoadFromFile(path, LoadGradientBoostedClassifier);
    public static FastGradientBoostedRegressor LoadGradientBoostedRegressor(string path) => LoadFromFile(path, LoadGradientBoostedRegressor);
    public static KMeans LoadKMeans(string path) => LoadFromFile(path, LoadKMeans);

    public static string SerializeManifest(ModelManifest manifest) =>
        JsonSerializer.Serialize(manifest, GlacierJsonContext.Default.ModelManifest);

    public static ModelManifest? DeserializeManifest(string json) =>
        JsonSerializer.Deserialize(json, GlacierJsonContext.Default.ModelManifest);

    // ---- Stream Save/Load ----
    public static void Save(Stream stream, FastLinearRegression model)
    {
        ArgumentNullException.ThrowIfNull(stream);
        ArgumentNullException.ThrowIfNull(model);
        using var bw = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true);
        WriteHeader(bw, ModelKind.LinearRegression);
        bw.Write(model.Alpha);
        bw.Write(model.FitIntercept);
        bw.Write((int)model.Target);
        bw.Write(model.NFeatures);
        bw.Write(model.Intercept);
        WriteFloatArray(bw, model.Weights);
    }

    public static FastLinearRegression LoadLinearRegression(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);
        using var br = new BinaryReader(stream, Encoding.UTF8, leaveOpen: true);
        ReadAndValidateHeader(br, ModelKind.LinearRegression);
        float alpha = br.ReadSingle();
        bool fitIntercept = br.ReadBoolean();
        var target = (GpuTarget)br.ReadInt32();
        int nFeatures = br.ReadInt32();
        float intercept = br.ReadSingle();
        float[] weights = ReadFloatArray(br);

        var model = new FastLinearRegression(alpha, fitIntercept, target);
        model.RestoreState(weights, intercept, nFeatures);
        return model;
    }

    public static void Save(Stream stream, FastLogisticRegression model)
    {
        ArgumentNullException.ThrowIfNull(stream);
        ArgumentNullException.ThrowIfNull(model);
        using var bw = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true);
        WriteHeader(bw, ModelKind.LogisticRegression);
        bw.Write(model.LearningRate);
        bw.Write(model.Epochs);
        bw.Write(model.L2Regularization);
        bw.Write((int)model.Target);
        bw.Write((int)model.Solver);
        bw.Write(model.PositiveClassWeight);
        bw.Write(model.NFeatures);
        bw.Write(model.Bias);
        WriteFloatArray(bw, model.Weights);
    }

    public static FastLogisticRegression LoadLogisticRegression(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);
        using var br = new BinaryReader(stream, Encoding.UTF8, leaveOpen: true);
        ReadAndValidateHeader(br, ModelKind.LogisticRegression);
        float lr = br.ReadSingle();
        int epochs = br.ReadInt32();
        float l2 = br.ReadSingle();
        var target = (GpuTarget)br.ReadInt32();
        var solver = (LogisticSolver)br.ReadInt32();
        float posWeight = br.ReadSingle();
        int nFeatures = br.ReadInt32();
        float bias = br.ReadSingle();
        float[] weights = ReadFloatArray(br);

        var model = new FastLogisticRegression(lr, epochs, l2, target, solver, posWeight);
        model.RestoreState(weights, bias, nFeatures);
        return model;
    }

    public static void Save(Stream stream, ResidualLogisticRegression model)
    {
        ArgumentNullException.ThrowIfNull(stream);
        ArgumentNullException.ThrowIfNull(model);
        using var bw = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true);
        WriteHeader(bw, ModelKind.ResidualLogisticRegression);
        bw.Write(model.L2Regularization);
        bw.Write(model.MaxIterations);
        bw.Write(model.Tolerance);
        bw.Write(model.HistorySize);
        bw.Write(model.Standardize);
        bw.Write(model.FeatureCount);
        bw.Write(model.Iterations);
        bw.Write(model.Converged);
        bw.Write(model.Bias);
        WriteDoubleArray(bw, model.Weights);
        WriteDoubleArray(bw, model.FeatureMeans);
        WriteDoubleArray(bw, model.FeatureStds);
    }

    public static ResidualLogisticRegression LoadResidualLogisticRegression(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);
        using var br = new BinaryReader(stream, Encoding.UTF8, leaveOpen: true);
        ReadAndValidateHeader(br, ModelKind.ResidualLogisticRegression);
        double l2 = br.ReadDouble();
        int maxIter = br.ReadInt32();
        double tol = br.ReadDouble();
        int history = br.ReadInt32();
        bool standardize = br.ReadBoolean();
        int featureCount = br.ReadInt32();
        int iterations = br.ReadInt32();
        bool converged = br.ReadBoolean();
        double bias = br.ReadDouble();
        double[] weights = ReadDoubleArray(br);
        double[] means = ReadDoubleArray(br);
        double[] stds = ReadDoubleArray(br);

        var model = new ResidualLogisticRegression(l2, maxIter, tol, history, standardize);
        model.RestoreState(bias, weights, means, stds, featureCount, iterations, converged);
        return model;
    }

    public static void Save(Stream stream, FastDecisionTree model)
    {
        ArgumentNullException.ThrowIfNull(stream);
        ArgumentNullException.ThrowIfNull(model);
        using var bw = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true);
        WriteHeader(bw, ModelKind.DecisionTree);
        bw.Write(model.MaxDepth);
        bw.Write(model.MinSamplesSplit);
        bw.Write(model.NFeatures);
        WriteDecisionTreeNodes(bw, model.Nodes);
    }

    public static FastDecisionTree LoadDecisionTree(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);
        using var br = new BinaryReader(stream, Encoding.UTF8, leaveOpen: true);
        ReadAndValidateHeader(br, ModelKind.DecisionTree);
        int maxDepth = br.ReadInt32();
        int minSplit = br.ReadInt32();
        int nFeatures = br.ReadInt32();
        if (nFeatures < 0 || nFeatures > MaxFeatures)
            throw new InvalidDataException($"Invalid decision tree feature count: {nFeatures}.");
        DecisionTreeNode[] nodes = ReadDecisionTreeNodes(br);
        ValidateDecisionTreeGraph(nodes, nFeatures);

        var model = new FastDecisionTree(maxDepth, minSplit);
        model.RestoreState(nodes, nFeatures);
        return model;
    }

    public static void Save(Stream stream, FastRandomForest model)
    {
        ArgumentNullException.ThrowIfNull(stream);
        ArgumentNullException.ThrowIfNull(model);
        using var bw = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true);
        WriteHeader(bw, ModelKind.RandomForest);
        bw.Write(model.NumTrees);
        bw.Write(model.MaxDepth);
        bw.Write(model.NFeatures);
        bw.Write(model.OutOfBagScore);
        bw.Write(model.Trees.Length);
        foreach (var tree in model.Trees)
        {
            bw.Write(tree.MaxDepth);
            bw.Write(tree.MinSamplesSplit);
            bw.Write(tree.NFeatures);
            WriteDecisionTreeNodes(bw, tree.Nodes);
        }
    }

    public static FastRandomForest LoadRandomForest(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);
        using var br = new BinaryReader(stream, Encoding.UTF8, leaveOpen: true);
        ReadAndValidateHeader(br, ModelKind.RandomForest);
        int numTrees = br.ReadInt32();
        int maxDepth = br.ReadInt32();
        int nFeatures = br.ReadInt32();
        float oob = br.ReadSingle();
        int count = br.ReadInt32();
        if (count < 0 || count > MaxTreeCount)
            throw new InvalidDataException($"Invalid RandomForest tree count: {count}.");
        var trees = new FastDecisionTree[count];
        for (int i = 0; i < count; i++)
        {
            int td = br.ReadInt32();
            int tms = br.ReadInt32();
            int tnf = br.ReadInt32();
            if (tnf < 0 || tnf > MaxFeatures)
                throw new InvalidDataException($"Invalid tree feature count: {tnf}.");
            DecisionTreeNode[] nodes = ReadDecisionTreeNodes(br);
            ValidateDecisionTreeGraph(nodes, tnf);
            var tree = new FastDecisionTree(td, tms);
            tree.RestoreState(nodes, tnf);
            trees[i] = tree;
        }

        var rf = new FastRandomForest(numTrees, maxDepth);
        rf.RestoreState(trees, nFeatures, oob);
        return rf;
    }

    public static void Save(Stream stream, FastGradientBoostedClassifier model)
    {
        ArgumentNullException.ThrowIfNull(stream);
        ArgumentNullException.ThrowIfNull(model);
        using var bw = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true);
        WriteHeader(bw, ModelKind.GradientBoostedClassifier);
        WriteGbdtEngine(bw, model.CoreEngine);
    }

    public static FastGradientBoostedClassifier LoadGradientBoostedClassifier(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);
        using var br = new BinaryReader(stream, Encoding.UTF8, leaveOpen: true);
        ReadAndValidateHeader(br, ModelKind.GradientBoostedClassifier);
        GbdtHeader hdr = ReadGbdtHeader(br);
        var model = new FastGradientBoostedClassifier(
            hdr.NEstimators, hdr.MaxDepth, hdr.NumLeaves, hdr.LearningRate, hdr.RegLambda, hdr.RegAlpha,
            hdr.MinChildSamples, hdr.Subsample, hdr.ColsampleByTree, hdr.MaxBins, hdr.EarlyStoppingRounds, hdr.Seed,
            numClasses: hdr.NumClasses == 1 ? 2 : hdr.NumClasses,
            growthMode: hdr.GrowthMode,
            enableGoss: hdr.EnableGoss,
            gossTopRate: hdr.GossTopRate,
            gossOtherRate: hdr.GossOtherRate,
            enableEfb: hdr.EnableEfb,
            minDataPerGroup: hdr.MinDataPerGroup,
            target: hdr.Target);
        ReadAndRestoreGbdtState(br, model.CoreEngine, hdr.NumClasses);
        return model;
    }

    public static void Save(Stream stream, FastGradientBoostedRegressor model)
    {
        ArgumentNullException.ThrowIfNull(stream);
        ArgumentNullException.ThrowIfNull(model);
        using var bw = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true);
        WriteHeader(bw, ModelKind.GradientBoostedRegressor);
        WriteGbdtEngine(bw, model.CoreEngine);
    }

    public static FastGradientBoostedRegressor LoadGradientBoostedRegressor(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);
        using var br = new BinaryReader(stream, Encoding.UTF8, leaveOpen: true);
        ReadAndValidateHeader(br, ModelKind.GradientBoostedRegressor);
        GbdtHeader hdr = ReadGbdtHeader(br);
        var model = new FastGradientBoostedRegressor(
            hdr.NEstimators, hdr.MaxDepth, hdr.NumLeaves, hdr.LearningRate, hdr.RegLambda, hdr.RegAlpha,
            hdr.MinChildSamples, hdr.Subsample, hdr.ColsampleByTree, hdr.MaxBins, hdr.EarlyStoppingRounds, hdr.Seed,
            objective: hdr.Objective,
            growthMode: hdr.GrowthMode,
            enableGoss: hdr.EnableGoss,
            gossTopRate: hdr.GossTopRate,
            gossOtherRate: hdr.GossOtherRate,
            enableEfb: hdr.EnableEfb,
            huberDelta: hdr.HuberDelta,
            quantileAlpha: hdr.QuantileAlpha,
            minDataPerGroup: hdr.MinDataPerGroup,
            target: hdr.Target);
        ReadAndRestoreGbdtState(br, model.CoreEngine, hdr.NumClasses);
        return model;
    }

    public static void Save(Stream stream, KMeans model)
    {
        ArgumentNullException.ThrowIfNull(stream);
        ArgumentNullException.ThrowIfNull(model);
        using var bw = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true);
        WriteHeader(bw, ModelKind.KMeans);
        bw.Write(model.K);
        bw.Write(model.MaxIterations);
        bw.Write(model.Tolerance);
        bw.Write((int)model.Target);
        bw.Write(model.Seed);
        bw.Write(model.NInit);
        bw.Write(model.Dimensions);
        bw.Write(model.Inertia);
        WriteFloatArray(bw, model.Centroids);
    }

    public static KMeans LoadKMeans(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);
        using var br = new BinaryReader(stream, Encoding.UTF8, leaveOpen: true);
        ReadAndValidateHeader(br, ModelKind.KMeans);
        int k = br.ReadInt32();
        int maxIter = br.ReadInt32();
        float tol = br.ReadSingle();
        var target = (GpuTarget)br.ReadInt32();
        int seed = br.ReadInt32();
        int nInit = br.ReadInt32();
        int dims = br.ReadInt32();
        double inertia = br.ReadDouble();
        float[] centroids = ReadFloatArray(br);

        var km = new KMeans(k, maxIter, tol, target, seed, nInit);
        km.RestoreState(centroids, dims, inertia);
        return km;
    }

    // ---- Internal helpers ----
    private static void SaveToFile<T>(string path, T model, Action<Stream, T> saver)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        string? dir = Path.GetDirectoryName(Path.GetFullPath(path));
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
        using var fs = File.Create(path);
        saver(fs, model);
    }

    private static T LoadFromFile<T>(string path, Func<Stream, T> loader)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        using var fs = File.OpenRead(path);
        return loader(fs);
    }

    private static void WriteHeader(BinaryWriter bw, ModelKind kind)
    {
        bw.Write(MagicHeader);
        bw.Write(CurrentFormatVersion);
        bw.Write((byte)kind);
    }

    private static void ReadAndValidateHeader(BinaryReader br, ModelKind expectedKind)
    {
        uint magic = br.ReadUInt32();
        if (magic != MagicHeader)
            throw new InvalidDataException($"Invalid Glacier model header magic 0x{magic:X8}.");
        int version = br.ReadInt32();
        if (version != CurrentFormatVersion)
            throw new InvalidDataException($"Unsupported Glacier model format version {version} (expected {CurrentFormatVersion}).");
        var kind = (ModelKind)br.ReadByte();
        if (kind != expectedKind)
            throw new InvalidDataException($"Model kind mismatch: file contains {kind}, expected {expectedKind}.");
    }

    private static void WriteFloatArray(BinaryWriter bw, float[] data)
    {
        bw.Write(data.Length);
        for (int i = 0; i < data.Length; i++) bw.Write(data[i]);
    }

    private static float[] ReadFloatArray(BinaryReader br)
    {
        int len = br.ReadInt32();
        if (len < 0 || len > MaxArrayElements)
            throw new InvalidDataException($"Invalid float array length: {len}.");
        var arr = new float[len];
        for (int i = 0; i < len; i++) arr[i] = br.ReadSingle();
        return arr;
    }

    private static void WriteDoubleArray(BinaryWriter bw, double[] data)
    {
        bw.Write(data.Length);
        for (int i = 0; i < data.Length; i++) bw.Write(data[i]);
    }

    private static double[] ReadDoubleArray(BinaryReader br)
    {
        int len = br.ReadInt32();
        if (len < 0 || len > MaxArrayElements)
            throw new InvalidDataException($"Invalid double array length: {len}.");
        var arr = new double[len];
        for (int i = 0; i < len; i++) arr[i] = br.ReadDouble();
        return arr;
    }

    private static void WriteDecisionTreeNodes(BinaryWriter bw, DecisionTreeNode[] nodes)
    {
        bw.Write(nodes.Length);
        for (int i = 0; i < nodes.Length; i++)
        {
            ref readonly var n = ref nodes[i];
            bw.Write(n.FeatureIndex);
            bw.Write(n.Threshold);
            bw.Write(n.LeftChild);
            bw.Write(n.RightChild);
            bw.Write(n.LeafValue);
            bw.Write(n.IsLeaf);
        }
    }

    private static DecisionTreeNode[] ReadDecisionTreeNodes(BinaryReader br)
    {
        int len = br.ReadInt32();
        if (len < 0 || len > MaxNodesPerTree)
            throw new InvalidDataException($"Invalid decision tree node count: {len}.");
        var nodes = new DecisionTreeNode[len];
        for (int i = 0; i < len; i++)
        {
            nodes[i] = new DecisionTreeNode
            {
                FeatureIndex = br.ReadInt32(),
                Threshold = br.ReadSingle(),
                LeftChild = br.ReadInt32(),
                RightChild = br.ReadInt32(),
                LeafValue = br.ReadSingle(),
                IsLeaf = br.ReadBoolean()
            };
        }
        return nodes;
    }

    private static void ValidateDecisionTreeGraph(DecisionTreeNode[] nodes, int featureCount)
    {
        if (nodes.Length == 0) return;
        byte[] state = new byte[nodes.Length]; // 0=unvisited, 1=visiting, 2=done
        var stack = new Stack<(int Idx, int Depth, bool Exit)>();
        stack.Push((0, 0, false));
        while (stack.Count > 0)
        {
            var (idx, depth, exit) = stack.Pop();
            if (exit) { state[idx] = 2; continue; }
            if (state[idx] == 2) continue;
            if (state[idx] == 1)
                throw new InvalidDataException($"Cycle detected in serialized decision tree at node {idx}.");
            if (depth > MaxTreeDepthLimit)
                throw new InvalidDataException($"Serialized decision tree exceeds maximum depth ({MaxTreeDepthLimit}).");

            ref readonly var node = ref nodes[idx];
            if (node.IsLeaf)
            {
                state[idx] = 2;
                continue;
            }
            if (featureCount <= 0 || (uint)node.FeatureIndex >= (uint)featureCount)
                throw new InvalidDataException($"Decision tree node {idx} references invalid feature index {node.FeatureIndex} (featureCount={featureCount}).");
            if ((uint)node.LeftChild >= (uint)nodes.Length || (uint)node.RightChild >= (uint)nodes.Length)
                throw new InvalidDataException($"Decision tree node {idx} has out-of-range child indices ({node.LeftChild}, {node.RightChild}).");

            state[idx] = 1;
            stack.Push((idx, depth, true));
            stack.Push((node.RightChild, depth + 1, false));
            stack.Push((node.LeftChild, depth + 1, false));
        }
    }

    private static void ValidateBoostedTreeGraph(BoostedTreeNode[] nodes, int featureCount, int maskCount)
    {
        if (nodes.Length == 0) return;
        byte[] state = new byte[nodes.Length];
        var stack = new Stack<(int Idx, int Depth, bool Exit)>();
        stack.Push((0, 0, false));
        while (stack.Count > 0)
        {
            var (idx, depth, exit) = stack.Pop();
            if (exit) { state[idx] = 2; continue; }
            if (state[idx] == 2) continue;
            if (state[idx] == 1)
                throw new InvalidDataException($"Cycle detected in serialized GBDT tree at node {idx}.");
            if (depth > MaxTreeDepthLimit)
                throw new InvalidDataException($"Serialized GBDT tree exceeds maximum depth ({MaxTreeDepthLimit}).");

            ref readonly var node = ref nodes[idx];
            if (node.IsLeaf)
            {
                state[idx] = 2;
                continue;
            }
            if (featureCount <= 0 || (uint)node.FeatureIndex >= (uint)featureCount)
                throw new InvalidDataException($"GBDT node {idx} references invalid feature index {node.FeatureIndex} (featureCount={featureCount}).");
            if ((uint)node.LeftChild >= (uint)nodes.Length || (uint)node.RightChild >= (uint)nodes.Length)
                throw new InvalidDataException($"GBDT node {idx} has out-of-range child indices ({node.LeftChild}, {node.RightChild}).");
            if (node.CategoricalMaskLength < 0 ||
                (node.CategoricalMaskLength > 0 && (node.CategoricalMaskOffset < 0 || (long)node.CategoricalMaskOffset + node.CategoricalMaskLength > maskCount)))
                throw new InvalidDataException($"GBDT node {idx} has out-of-range categorical mask slice.");

            state[idx] = 1;
            stack.Push((idx, depth, true));
            stack.Push((node.RightChild, depth + 1, false));
            stack.Push((node.LeftChild, depth + 1, false));
        }
    }

    private readonly record struct GbdtHeader(
        GbdtObjective Objective,
        TreeGrowthMode GrowthMode,
        int NEstimators,
        int MaxDepth,
        int NumLeaves,
        double LearningRate,
        double RegLambda,
        double RegAlpha,
        int MinChildSamples,
        double Subsample,
        double ColsampleByTree,
        int MaxBins,
        int EarlyStoppingRounds,
        int Seed,
        bool EnableGoss,
        double GossTopRate,
        double GossOtherRate,
        bool EnableEfb,
        double HuberDelta,
        double QuantileAlpha,
        int MinDataPerGroup,
        GpuTarget Target,
        int NumClasses);

    private static void WriteGbdtEngine(BinaryWriter bw, GbdtCoreEngine e)
    {
        bw.Write((int)e.Objective);
        bw.Write((int)e.GrowthMode);
        bw.Write(e.NEstimators);
        bw.Write(e.MaxDepth);
        bw.Write(e.NumLeaves);
        bw.Write(e.LearningRate);
        bw.Write(e.RegLambda);
        bw.Write(e.RegAlpha);
        bw.Write(e.MinChildSamples);
        bw.Write(e.Subsample);
        bw.Write(e.ColsampleByTree);
        bw.Write(e.MaxBins);
        bw.Write(e.EarlyStoppingRounds);
        bw.Write(e.Seed);
        bw.Write(e.EnableGoss);
        bw.Write(e.GossTopRate);
        bw.Write(e.GossOtherRate);
        bw.Write(e.EnableEfb);
        bw.Write(e.HuberDelta);
        bw.Write(e.QuantileAlpha);
        bw.Write(e.MinDataPerGroup);
        bw.Write((int)e.Target);
        bw.Write(e.NumClasses);

        bw.Write(e.FeatureCount);
        bw.Write(e.BestIteration);
        bw.Write(e.InitialScore);
        WriteDoubleArray(bw, e.InitialClassScores);
        WriteDoubleArray(bw, e.FeatureImportances);

        bw.Write(e.CategoricalMasks.Count);
        for (int i = 0; i < e.CategoricalMasks.Count; i++)
            bw.Write(e.CategoricalMasks[i]);

        bw.Write(e.BoostedTrees.Count);
        for (int t = 0; t < e.BoostedTrees.Count; t++)
        {
            BoostedTreeNode[] tree = e.BoostedTrees[t];
            bw.Write(tree.Length);
            for (int i = 0; i < tree.Length; i++)
            {
                ref readonly var n = ref tree[i];
                bw.Write(n.FeatureIndex);
                bw.Write(n.Threshold);
                bw.Write(n.LeftChild);
                bw.Write(n.RightChild);
                bw.Write(n.LeafValue);
                bw.Write(n.Cover);
                bw.Write(n.CategoricalMaskOffset);
                bw.Write(n.CategoricalMaskLength);
                bw.Write(n.Flags);
            }
        }
    }

    private static GbdtHeader ReadGbdtHeader(BinaryReader br) => new(
        Objective: (GbdtObjective)br.ReadInt32(),
        GrowthMode: (TreeGrowthMode)br.ReadInt32(),
        NEstimators: br.ReadInt32(),
        MaxDepth: br.ReadInt32(),
        NumLeaves: br.ReadInt32(),
        LearningRate: br.ReadDouble(),
        RegLambda: br.ReadDouble(),
        RegAlpha: br.ReadDouble(),
        MinChildSamples: br.ReadInt32(),
        Subsample: br.ReadDouble(),
        ColsampleByTree: br.ReadDouble(),
        MaxBins: br.ReadInt32(),
        EarlyStoppingRounds: br.ReadInt32(),
        Seed: br.ReadInt32(),
        EnableGoss: br.ReadBoolean(),
        GossTopRate: br.ReadDouble(),
        GossOtherRate: br.ReadDouble(),
        EnableEfb: br.ReadBoolean(),
        HuberDelta: br.ReadDouble(),
        QuantileAlpha: br.ReadDouble(),
        MinDataPerGroup: br.ReadInt32(),
        Target: (GpuTarget)br.ReadInt32(),
        NumClasses: br.ReadInt32());

    private static void ReadAndRestoreGbdtState(BinaryReader br, GbdtCoreEngine engine, int numClasses)
    {
        int featureCount = br.ReadInt32();
        if (featureCount < 0 || featureCount > MaxFeatures)
            throw new InvalidDataException($"Invalid GBDT feature count: {featureCount}.");
        int bestIter = br.ReadInt32();
        double initScore = br.ReadDouble();
        double[] initClassScores = ReadDoubleArray(br);
        double[] importances = ReadDoubleArray(br);

        int maskCount = br.ReadInt32();
        if (maskCount < 0 || maskCount > MaxMaskCount)
            throw new InvalidDataException($"Invalid GBDT categorical mask count: {maskCount}.");
        var masks = new List<uint>(Math.Min(maskCount, 1024));
        for (int i = 0; i < maskCount; i++) masks.Add(br.ReadUInt32());

        int treeCount = br.ReadInt32();
        if (treeCount < 0 || treeCount > MaxTreeCount)
            throw new InvalidDataException($"Invalid GBDT tree count: {treeCount}.");
        var trees = new List<BoostedTreeNode[]>(Math.Min(treeCount, 1024));
        for (int t = 0; t < treeCount; t++)
        {
            int len = br.ReadInt32();
            if (len < 0 || len > MaxNodesPerTree)
                throw new InvalidDataException($"Invalid GBDT node count: {len}.");
            var nodes = new BoostedTreeNode[len];
            for (int i = 0; i < len; i++)
            {
                nodes[i] = new BoostedTreeNode
                {
                    FeatureIndex = br.ReadInt32(),
                    Threshold = br.ReadSingle(),
                    LeftChild = br.ReadInt32(),
                    RightChild = br.ReadInt32(),
                    LeafValue = br.ReadSingle(),
                    Cover = br.ReadSingle(),
                    CategoricalMaskOffset = br.ReadInt32(),
                    CategoricalMaskLength = br.ReadInt32(),
                    Flags = br.ReadByte()
                };
            }
            ValidateBoostedTreeGraph(nodes, featureCount, maskCount);
            trees.Add(nodes);
        }

        engine.RestoreState(featureCount, numClasses, bestIter, initScore, initClassScores, importances, trees, masks);
    }

    [JsonSourceGenerationOptions(WriteIndented = true)]
    [JsonSerializable(typeof(ModelManifest))]
    private sealed partial class GlacierJsonContext : JsonSerializerContext;
}
