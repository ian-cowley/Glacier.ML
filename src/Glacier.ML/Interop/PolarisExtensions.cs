using System;
using System.Collections.Generic;
using System.Linq;
using Glacier.ML.Clustering;
using Glacier.ML.Core;
using Glacier.ML.Decomposition;
using Glacier.ML.Linear;
using Glacier.ML.Trees;
using Glacier.Polaris;
using Glacier.Polaris.Data;

namespace Glacier.ML.Interop;

/// <summary>
/// Controls how null entries tracked by Polaris <see cref="Glacier.Polaris.Memory.ValidityMask"/> are handled during feature extraction.
/// </summary>
public enum PolarisNullHandling
{
    /// <summary>
    /// Rejects DataFrame columns containing nulls by throwing <see cref="InvalidOperationException"/> (default).
    /// </summary>
    Throw = 0,

    /// <summary>
    /// Materializes a copy of nullable columns with null positions replaced by <c>0.0f</c>.
    /// </summary>
    ReplaceWithZero = 1,

    /// <summary>
    /// Materializes a copy of nullable columns with null positions replaced by <c>float.NaN</c>.
    /// </summary>
    ReplaceWithNaN = 2
}

public static class PolarisExtensions
{
    /// <summary>
    /// Converts selected numeric or categorical/enum columns of a Polaris DataFrame into a zero-copy aligned FeatureMatrix.
    /// Non-null <see cref="Series{T}"/> of <c>float</c> incur zero copies; columns containing nulls throw by default.
    /// </summary>
    public static FeatureMatrix ToFeatureMatrix(this DataFrame df, params string[] featureColumnNames)
        => df.ToFeatureMatrix(PolarisNullHandling.Throw, featureColumnNames);

    /// <summary>
    /// Converts selected numeric, boolean, decimal, categorical, or enum columns of a Polaris DataFrame into a FeatureMatrix
    /// using the specified null-handling policy.
    /// </summary>
    public static FeatureMatrix ToFeatureMatrix(
        this DataFrame df,
        PolarisNullHandling nullHandling,
        params string[] featureColumnNames)
    {
        ArgumentNullException.ThrowIfNull(df);
        if (df.RowCount <= 0)
            throw new ArgumentException("DataFrame must contain at least one row.", nameof(df));
        if (featureColumnNames == null || featureColumnNames.Length == 0)
            throw new ArgumentException("At least one feature column name must be provided.", nameof(featureColumnNames));

        int rows = df.RowCount;
        int cols = featureColumnNames.Length;
        var columnMemories = new ReadOnlyMemory<float>[cols];
        float nullSentinel = nullHandling == PolarisNullHandling.ReplaceWithNaN ? float.NaN : 0f;

        for (int c = 0; c < cols; c++)
        {
            string colName = featureColumnNames[c];
            var series = df.Columns.FirstOrDefault(x => x.Name.Equals(colName, StringComparison.OrdinalIgnoreCase))
                ?? throw new ArgumentException($"Column '{colName}' not found in DataFrame.");

            bool hasNulls = series.ValidityMask.HasNulls;
            if (hasNulls && nullHandling == PolarisNullHandling.Throw)
            {
                throw new InvalidOperationException(
                    $"Column '{series.Name}' contains {series.ValidityMask.NullCount} null value(s). Specify PolarisNullHandling to replace nulls explicitly.");
            }

            if (series is Series<float> floatSeries)
            {
                if (!hasNulls)
                {
                    columnMemories[c] = floatSeries.Memory;
                }
                else
                {
                    float[] conv = floatSeries.Memory.Span.ToArray();
                    ApplyNullSentinel(conv, series.ValidityMask, nullSentinel);
                    columnMemories[c] = conv;
                }
            }
            else if (series is Series<double> doubleSeries)
            {
                float[] conv = new float[rows];
                var span = doubleSeries.Memory.Span;
                for (int r = 0; r < rows; r++) conv[r] = (float)span[r];
                if (hasNulls) ApplyNullSentinel(conv, series.ValidityMask, nullSentinel);
                columnMemories[c] = conv;
            }
            else if (series is Series<int> intSeries)
            {
                float[] conv = new float[rows];
                var span = intSeries.Memory.Span;
                for (int r = 0; r < rows; r++) conv[r] = (float)span[r];
                if (hasNulls) ApplyNullSentinel(conv, series.ValidityMask, nullSentinel);
                columnMemories[c] = conv;
            }
            else if (series is Series<long> longSeries)
            {
                float[] conv = new float[rows];
                var span = longSeries.Memory.Span;
                for (int r = 0; r < rows; r++) conv[r] = (float)span[r];
                if (hasNulls) ApplyNullSentinel(conv, series.ValidityMask, nullSentinel);
                columnMemories[c] = conv;
            }
            else if (series is CategoricalSeries or EnumSeries || series is Series<uint>)
            {
                var uintSeries = (Series<uint>)series;
                float[] conv = new float[rows];
                var span = uintSeries.Memory.Span;
                for (int r = 0; r < rows; r++)
                {
                    uint code = span[r];
                    conv[r] = code == uint.MaxValue && series is CategoricalSeries ? float.NaN : (float)code;
                }
                if (hasNulls) ApplyNullSentinel(conv, series.ValidityMask, nullSentinel);
                columnMemories[c] = conv;
            }
            else if (series is Series<bool> boolSeries)
            {
                float[] conv = new float[rows];
                var span = boolSeries.Memory.Span;
                for (int r = 0; r < rows; r++) conv[r] = span[r] ? 1.0f : 0.0f;
                if (hasNulls) ApplyNullSentinel(conv, series.ValidityMask, nullSentinel);
                columnMemories[c] = conv;
            }
            else if (series is Series<byte> byteSeries)
            {
                float[] conv = new float[rows];
                var span = byteSeries.Memory.Span;
                for (int r = 0; r < rows; r++) conv[r] = (float)span[r];
                if (hasNulls) ApplyNullSentinel(conv, series.ValidityMask, nullSentinel);
                columnMemories[c] = conv;
            }
            else if (series is Series<short> shortSeries)
            {
                float[] conv = new float[rows];
                var span = shortSeries.Memory.Span;
                for (int r = 0; r < rows; r++) conv[r] = (float)span[r];
                if (hasNulls) ApplyNullSentinel(conv, series.ValidityMask, nullSentinel);
                columnMemories[c] = conv;
            }
            else if (series is DecimalSeries decSeries)
            {
                float[] conv = new float[rows];
                var span = decSeries.Memory.Span;
                for (int r = 0; r < rows; r++) conv[r] = (float)span[r];
                if (hasNulls) ApplyNullSentinel(conv, series.ValidityMask, nullSentinel);
                columnMemories[c] = conv;
            }
            else
            {
                throw new NotSupportedException($"Series type '{series.GetType().Name}' is not supported for FeatureMatrix conversion.");
            }
        }

        return new FeatureMatrix(columnMemories, featureColumnNames);
    }

    /// <summary>
    /// Returns the indices within <paramref name="featureColumnNames"/> that correspond to
    /// <see cref="CategoricalSeries"/> or <see cref="EnumSeries"/> columns for native GBDT categorical splitting.
    /// </summary>
    public static int[] ExtractCategoricalIndices(this DataFrame df, params string[] featureColumnNames)
    {
        ArgumentNullException.ThrowIfNull(df);
        ArgumentNullException.ThrowIfNull(featureColumnNames);

        var indices = new List<int>();
        for (int c = 0; c < featureColumnNames.Length; c++)
        {
            string colName = featureColumnNames[c];
            var series = df.Columns.FirstOrDefault(x => x.Name.Equals(colName, StringComparison.OrdinalIgnoreCase))
                ?? throw new ArgumentException($"Column '{colName}' not found in DataFrame.");
            if (series is CategoricalSeries or EnumSeries)
            {
                indices.Add(c);
            }
        }
        return indices.ToArray();
    }

    private static ReadOnlySpan<float> ExtractTargetArray(DataFrame df, string targetColumn, out float[]? rentedOrAlloc)
    {
        var targetSeries = df.Columns.FirstOrDefault(x => x.Name.Equals(targetColumn, StringComparison.OrdinalIgnoreCase))
            ?? throw new ArgumentException($"Target column '{targetColumn}' not found in DataFrame.");

        if (targetSeries.ValidityMask.HasNulls)
        {
            throw new InvalidOperationException(
                $"Target column '{targetSeries.Name}' contains {targetSeries.ValidityMask.NullCount} null value(s).");
        }

        if (targetSeries is Series<float> ft)
        {
            rentedOrAlloc = null;
            return ft.Memory.Span;
        }

        int rows = df.RowCount;
        float[] targets = new float[rows];
        if (targetSeries is Series<double> dt)
        {
            var span = dt.Memory.Span;
            for (int r = 0; r < rows; r++) targets[r] = (float)span[r];
        }
        else if (targetSeries is Series<int> it)
        {
            var span = it.Memory.Span;
            for (int r = 0; r < rows; r++) targets[r] = (float)span[r];
        }
        else if (targetSeries is Series<long> lt)
        {
            var span = lt.Memory.Span;
            for (int r = 0; r < rows; r++) targets[r] = (float)span[r];
        }
        else if (targetSeries is Series<bool> bt)
        {
            var span = bt.Memory.Span;
            for (int r = 0; r < rows; r++) targets[r] = span[r] ? 1.0f : 0.0f;
        }
        else if (targetSeries is Series<uint> ut)
        {
            var span = ut.Memory.Span;
            for (int r = 0; r < rows; r++) targets[r] = (float)span[r];
        }
        else if (targetSeries is DecimalSeries decT)
        {
            var span = decT.Memory.Span;
            for (int r = 0; r < rows; r++) targets[r] = (float)span[r];
        }
        else
        {
            throw new NotSupportedException($"Target series type '{targetSeries.GetType().Name}' is not supported.");
        }

        rentedOrAlloc = targets;
        return targets;
    }

    private static void ApplyNullSentinel(float[] values, Glacier.Polaris.Memory.ValidityMask mask, float sentinel)
    {
        int idx = mask.GetNextNull(0);
        while (idx >= 0)
        {
            values[idx] = sentinel;
            idx = mask.GetNextNull(idx + 1);
        }
    }

    public static FastRandomForest FitRandomForest(
        this DataFrame df,
        string targetColumn,
        string[] featureColumns,
        int numTrees = 100,
        int maxDepth = 8,
        float subsampleRatio = 0.8f,
        PolarisNullHandling nullHandling = PolarisNullHandling.Throw)
    {
        ArgumentNullException.ThrowIfNull(df);
        if (df.RowCount <= 0)
            throw new ArgumentException("DataFrame must contain at least one row.", nameof(df));

        var targets = ExtractTargetArray(df, targetColumn, out _);
        using var features = df.ToFeatureMatrix(nullHandling, featureColumns);
        var forest = new FastRandomForest(numTrees, maxDepth, minSamplesSplit: 2, subsampleRatio: subsampleRatio);
        forest.Fit(features, targets);
        return forest;
    }

    public static FastGradientBoostedClassifier FitGradientBoostedClassifier(
        this DataFrame df,
        string targetColumn,
        string[] featureColumns,
        int nEstimators = 100,
        int maxDepth = 4,
        int numLeaves = 15,
        double learningRate = 0.05,
        int numClasses = 2,
        TreeGrowthMode growthMode = TreeGrowthMode.LeafWise,
        bool enableGoss = false,
        bool enableEfb = true,
        GpuTarget target = GpuTarget.Auto,
        PolarisNullHandling nullHandling = PolarisNullHandling.ReplaceWithNaN)
    {
        ArgumentNullException.ThrowIfNull(df);
        if (df.RowCount <= 0)
            throw new ArgumentException("DataFrame must contain at least one row.", nameof(df));

        var targets = ExtractTargetArray(df, targetColumn, out _);
        using var features = df.ToFeatureMatrix(nullHandling, featureColumns);
        int[] catIndices = df.ExtractCategoricalIndices(featureColumns);

        var gbdt = new FastGradientBoostedClassifier(
            nEstimators: nEstimators,
            maxDepth: maxDepth,
            numLeaves: numLeaves,
            learningRate: learningRate,
            regLambda: 1.0,
            regAlpha: 0.0,
            minChildSamples: 10,
            subsample: 0.85,
            colsampleByTree: 0.85,
            maxBins: 254,
            earlyStoppingRounds: 0,
            seed: 42,
            numClasses: numClasses,
            growthMode: growthMode,
            enableGoss: enableGoss,
            enableEfb: enableEfb,
            target: target);

        gbdt.Fit(features, targets, catIndices, numClasses: numClasses);
        return gbdt;
    }

    public static FastGradientBoostedRegressor FitGradientBoostedRegressor(
        this DataFrame df,
        string targetColumn,
        string[] featureColumns,
        int nEstimators = 100,
        int maxDepth = 4,
        int numLeaves = 15,
        double learningRate = 0.05,
        GbdtObjective objective = GbdtObjective.SquaredError,
        TreeGrowthMode growthMode = TreeGrowthMode.LeafWise,
        bool enableGoss = false,
        bool enableEfb = true,
        GpuTarget target = GpuTarget.Auto,
        PolarisNullHandling nullHandling = PolarisNullHandling.ReplaceWithNaN)
    {
        ArgumentNullException.ThrowIfNull(df);
        if (df.RowCount <= 0)
            throw new ArgumentException("DataFrame must contain at least one row.", nameof(df));

        var targets = ExtractTargetArray(df, targetColumn, out _);
        using var features = df.ToFeatureMatrix(nullHandling, featureColumns);
        int[] catIndices = df.ExtractCategoricalIndices(featureColumns);

        var gbdt = new FastGradientBoostedRegressor(
            nEstimators: nEstimators,
            maxDepth: maxDepth,
            numLeaves: numLeaves,
            learningRate: learningRate,
            objective: objective,
            growthMode: growthMode,
            enableGoss: enableGoss,
            enableEfb: enableEfb,
            target: target);

        gbdt.Fit(features, targets, catIndices);
        return gbdt;
    }

    public static FastLinearRegression FitLinearRegression(
        this DataFrame df,
        string targetColumn,
        string[] featureColumns,
        float alpha = 0.0f,
        bool fitIntercept = true,
        GpuTarget target = GpuTarget.Auto,
        PolarisNullHandling nullHandling = PolarisNullHandling.Throw)
    {
        ArgumentNullException.ThrowIfNull(df);
        var targets = ExtractTargetArray(df, targetColumn, out _);
        using var features = df.ToFeatureMatrix(nullHandling, featureColumns);
        var lr = new FastLinearRegression(alpha, fitIntercept, target);
        lr.Fit(features, targets);
        return lr;
    }

    public static FastLogisticRegression FitLogisticRegression(
        this DataFrame df,
        string targetColumn,
        string[] featureColumns,
        float learningRate = 0.05f,
        int epochs = 50,
        float l2Regularization = 0.001f,
        GpuTarget target = GpuTarget.Auto,
        PolarisNullHandling nullHandling = PolarisNullHandling.Throw)
    {
        ArgumentNullException.ThrowIfNull(df);
        var targets = ExtractTargetArray(df, targetColumn, out _);
        using var features = df.ToFeatureMatrix(nullHandling, featureColumns);
        var clf = new FastLogisticRegression(learningRate, epochs, l2Regularization, target);
        clf.Fit(features, targets);
        return clf;
    }

    public static KMeans FitKMeans(
        this DataFrame df,
        string[] featureColumns,
        int k = 8,
        int maxIterations = 100,
        GpuTarget target = GpuTarget.Auto,
        PolarisNullHandling nullHandling = PolarisNullHandling.Throw)
    {
        var features = df.ToFeatureMatrix(nullHandling, featureColumns);
        var kmeans = new KMeans(k, maxIterations, tolerance: 1e-4f, target: target);
        kmeans.Fit(features);
        return kmeans;
    }

    public static FastPCA FitPCA(
        this DataFrame df,
        int nComponents,
        params string[] featureColumns)
    {
        var features = df.ToFeatureMatrix(featureColumns);
        var pca = new FastPCA(nComponents);
        pca.Fit(features);
        return pca;
    }

    public static FastPCA FitPCA(
        this DataFrame df,
        string[] featureColumns,
        int nComponents = 2,
        GpuTarget target = GpuTarget.Auto,
        PolarisNullHandling nullHandling = PolarisNullHandling.Throw)
    {
        var features = df.ToFeatureMatrix(nullHandling, featureColumns);
        var pca = new FastPCA(nComponents, target);
        pca.Fit(features);
        return pca;
    }

    public static FastPCA FitPCA(
        this DataFrame df,
        int nComponents,
        GpuTarget target,
        params string[] featureColumns)
    {
        var features = df.ToFeatureMatrix(featureColumns);
        var pca = new FastPCA(nComponents, target);
        pca.Fit(features);
        return pca;
    }
}
