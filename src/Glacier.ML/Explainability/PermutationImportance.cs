using System;
using Glacier.ML.Core;

namespace Glacier.ML.Explainability;

/// <summary>
/// Model-agnostic feature permutation importance measuring validation score degradation
/// when each feature column is randomly shuffled across rows.
/// </summary>
public static class PermutationImportance
{
    public static double[] Compute(
        IPredictor predictor,
        FeatureMatrix features,
        ReadOnlySpan<float> targets,
        Func<ReadOnlySpan<float>, ReadOnlySpan<float>, float> scoreMetric,
        int nRepeats = 5,
        int seed = 42)
    {
        ArgumentNullException.ThrowIfNull(predictor);
        ArgumentNullException.ThrowIfNull(features);
        ArgumentNullException.ThrowIfNull(scoreMetric);
        if (nRepeats <= 0) throw new ArgumentOutOfRangeException(nameof(nRepeats));

        int rows = features.Rows;
        int cols = features.Columns;
        if (targets.Length < rows) throw new ArgumentException("Targets length must cover feature rows.", nameof(targets));

        float[] basePreds = new float[rows];
        predictor.Predict(features, basePreds);
        double baseline = scoreMetric(targets, basePreds);

        // Work on a mutable row-major copy so the caller's FeatureMatrix is never mutated
        float[] work = new float[checked(rows * cols)];
        for (int r = 0; r < rows; r++)
        {
            features.CopyRowTo(r, work.AsSpan(r * cols, cols));
        }

        using var workMat = new FeatureMatrix(work, rows, cols, features.FeatureNames);
        float[] savedCol = new float[rows];
        int[] perm = new int[rows];
        for (int r = 0; r < rows; r++) perm[r] = r;

        var rng = new Random(seed);
        double[] importances = new double[cols];

        for (int c = 0; c < cols; c++)
        {
            for (int r = 0; r < rows; r++) savedCol[r] = work[r * cols + c];

            double sumDrop = 0.0;
            for (int rep = 0; rep < nRepeats; rep++)
            {
                for (int i = rows - 1; i > 0; i--)
                {
                    int j = rng.Next(i + 1);
                    (perm[i], perm[j]) = (perm[j], perm[i]);
                }

                for (int r = 0; r < rows; r++) work[r * cols + c] = savedCol[perm[r]];

                predictor.Predict(workMat, basePreds);
                double permScore = scoreMetric(targets, basePreds);
                sumDrop += baseline - permScore;
            }

            for (int r = 0; r < rows; r++) work[r * cols + c] = savedCol[r];
            importances[c] = sumDrop / nRepeats;
        }

        return importances;
    }
}
