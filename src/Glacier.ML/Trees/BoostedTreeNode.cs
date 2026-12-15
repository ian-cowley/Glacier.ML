using System.Runtime.InteropServices;

namespace Glacier.ML.Trees;

/// <summary>
/// Compact unmanaged GBDT tree node supporting learned missing-value (<c>NaN</c>) routing,
/// categorical bitset partitioning, and subtree cover tracking for exact TreeSHAP.
/// </summary>
[StructLayout(LayoutKind.Sequential, Pack = 4)]
public struct BoostedTreeNode
{
    public int FeatureIndex;
    public float Threshold;
    public int LeftChild;
    public int RightChild;
    public float LeafValue;
    public float Cover;
    public int CategoricalMaskOffset;
    public int CategoricalMaskLength;
    public byte Flags;

    public const byte FlagIsLeaf = 1;
    public const byte FlagDefaultLeft = 2;
    public const byte FlagIsCategorical = 4;

    public readonly bool IsLeaf => (Flags & FlagIsLeaf) != 0;
    public readonly bool DefaultLeft => (Flags & FlagDefaultLeft) != 0;
    public readonly bool IsCategorical => (Flags & FlagIsCategorical) != 0;

    public static BoostedTreeNode CreateLeaf(float value, float cover) => new()
    {
        FeatureIndex = -1,
        Threshold = 0f,
        LeftChild = -1,
        RightChild = -1,
        LeafValue = value,
        Cover = cover,
        CategoricalMaskOffset = -1,
        CategoricalMaskLength = 0,
        Flags = FlagIsLeaf
    };

    public static BoostedTreeNode CreateNumericBranch(
        int featureIndex,
        float threshold,
        int leftChild,
        int rightChild,
        bool defaultLeft,
        float cover) => new()
    {
        FeatureIndex = featureIndex,
        Threshold = threshold,
        LeftChild = leftChild,
        RightChild = rightChild,
        LeafValue = 0f,
        Cover = cover,
        CategoricalMaskOffset = -1,
        CategoricalMaskLength = 0,
        Flags = defaultLeft ? FlagDefaultLeft : (byte)0
    };

    public static BoostedTreeNode CreateCategoricalBranch(
        int featureIndex,
        int maskOffset,
        int maskLength,
        int leftChild,
        int rightChild,
        bool defaultLeft,
        float cover) => new()
    {
        FeatureIndex = featureIndex,
        Threshold = 0f,
        LeftChild = leftChild,
        RightChild = rightChild,
        LeafValue = 0f,
        Cover = cover,
        CategoricalMaskOffset = maskOffset,
        CategoricalMaskLength = maskLength,
        Flags = (byte)(FlagIsCategorical | (defaultLeft ? FlagDefaultLeft : 0))
    };
}
