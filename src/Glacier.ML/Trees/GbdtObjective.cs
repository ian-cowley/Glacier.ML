namespace Glacier.ML.Trees;

/// <summary>
/// Loss objective for gradient boosted decision trees.
/// </summary>
public enum GbdtObjective
{
    BinaryLogLoss = 0,
    MultiClassSoftmax = 1,
    SquaredError = 2,
    Huber = 3,
    QuantilePinball = 4
}

/// <summary>
/// Tree growth strategy for gradient boosted trees.
/// </summary>
public enum TreeGrowthMode
{
    /// <summary>
    /// LightGBM-style best-first leaf-wise splitting up to <c>numLeaves</c> and <c>maxDepth</c>.
    /// </summary>
    LeafWise = 0,

    /// <summary>
    /// CatBoost-style oblivious (symmetric) trees: every node at depth d shares the same split feature, threshold, and missing-value direction.
    /// </summary>
    SymmetricOblivious = 1
}
