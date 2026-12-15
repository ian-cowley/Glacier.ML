using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using Glacier.ML.Core;

namespace Glacier.ML.Trees;

internal readonly struct FeatureBundleMember
{
    public readonly int OriginalFeature;
    public readonly int BinStart; // Inclusive start bin in bundle (>= 1)
    public readonly int BinCount; // Number of active non-zero bins (thresholds.Length)

    public FeatureBundleMember(int originalFeature, int binStart, int binCount)
    {
        OriginalFeature = originalFeature;
        BinStart = binStart;
        BinCount = binCount;
    }
}

internal sealed class BinnedFeatureStore
{
    public const int MissingBin = 255;

    public int NumRows { get; }
    public int NumOriginalFeatures { get; }
    public int NumBundles { get; }

    public byte[][] Bins { get; }             // [NumBundles][NumRows]
    public float[][] Thresholds { get; }      // [NumOriginalFeatures][]
    public bool[] IsCategorical { get; }      // [NumOriginalFeatures]
    public int[] CategoricalMaxCode { get; }  // [NumOriginalFeatures]
    public bool[] BundleIsBundled { get; }    // [NumBundles]
    public FeatureBundleMember[][] BundleMembers { get; } // [NumBundles][]
    public byte[][]? ValBins { get; }         // [NumBundles][nVal] (aligned with Bins)

    private BinnedFeatureStore(
        int numRows,
        int numOriginalFeatures,
        byte[][] bins,
        float[][] thresholds,
        bool[] isCategorical,
        int[] categoricalMaxCode,
        bool[] bundleIsBundled,
        FeatureBundleMember[][] bundleMembers,
        byte[][]? valBins)
    {
        NumRows = numRows;
        NumOriginalFeatures = numOriginalFeatures;
        NumBundles = bins.Length;
        Bins = bins;
        Thresholds = thresholds;
        IsCategorical = isCategorical;
        CategoricalMaxCode = categoricalMaxCode;
        BundleIsBundled = bundleIsBundled;
        BundleMembers = bundleMembers;
        ValBins = valBins;
    }

    public static unsafe BinnedFeatureStore Build(
        FeatureMatrix features,
        int[] trRows,
        int[] vaRows,
        int maxBins,
        bool enableEfb,
        ReadOnlySpan<int> categoricalFeatures)
    {
        int nFeat = features.Columns;
        int nTr = trRows.Length;
        int nVa = vaRows.Length;
        int totalRows = features.Rows;

        bool[] isCat = new bool[nFeat];
        for (int i = 0; i < categoricalFeatures.Length; i++)
        {
            int cf = categoricalFeatures[i];
            if ((uint)cf >= (uint)nFeat)
                throw new ArgumentOutOfRangeException(nameof(categoricalFeatures), $"Categorical feature index {cf} out of bounds [0, {nFeat}).");
            isCat[cf] = true;
        }

        // Max numeric bins = min(maxBins, 254) so bin 255 is always reserved for NaN
        int effMaxBins = Math.Clamp(maxBins, 4, 254);

        var thresholds = new float[nFeat][];
        var catMaxCode = new int[nFeat];
        var rawBins = new byte[nFeat][];
        var rawValBins = nVa > 0 ? new byte[nFeat][] : null;
        var sparseEligible = new bool[nFeat];
        var sparseActiveCounts = new int[nFeat];
        var sparseBinCount = new int[nFeat];

        // Zero-copy read accessors (no .ToArray() on FeatureMatrix!)
        ReadOnlyMemory<float>[]? colMemories = features.IsColumnar ? new ReadOnlyMemory<float>[nFeat] : null;
        if (colMemories != null)
        {
            for (int c = 0; c < nFeat; c++) colMemories[c] = features.GetColumnMemory(c);
        }

        float* pRowMajor = null;
        float[][]? nativeCols = null;
        if (!features.IsColumnar)
        {
            if (features.IsNative)
            {
                pRowMajor = features.NativePointer;
            }
            else
            {
                // Managed row-major array is already pinned in FeatureMatrix (or we read via feature accessor)
                nativeCols = new float[nFeat][];
                for (int c = 0; c < nFeat; c++)
                {
                    nativeCols[c] = new float[totalRows];
                    features.CopyColumn(c, nativeCols[c]);
                }
            }
        }

        nint rowMajorPtr = (nint)pRowMajor;

        Parallel.For(0, nFeat, col =>
        {
            float[] colVals = new float[nTr];
            if (colMemories != null)
            {
                ReadOnlySpan<float> src = colMemories[col].Span;
                for (int i = 0; i < nTr; i++) colVals[i] = src[trRows[i]];
            }
            else if (nativeCols != null)
            {
                float[] src = nativeCols[col];
                for (int i = 0; i < nTr; i++) colVals[i] = src[trRows[i]];
            }
            else
            {
                float* pSrc = (float*)rowMajorPtr;
                for (int i = 0; i < nTr; i++) colVals[i] = pSrc[(long)trRows[i] * nFeat + col];
            }

            if (isCat[col])
            {
                int maxC = 0;
                for (int i = 0; i < nTr; i++)
                {
                    float v = colVals[i];
                    if (float.IsFinite(v) && v >= 0f)
                    {
                        int code = (int)MathF.Round(v);
                        if (code > maxC) maxC = code;
                    }
                }
                int clampedMax = Math.Min(maxC, 253);
                catMaxCode[col] = clampedMax;
                thresholds[col] = Array.Empty<float>();

                byte[] tb = new byte[nTr];
                for (int i = 0; i < nTr; i++) tb[i] = EncodeCategoryBin(colVals[i], clampedMax);
                rawBins[col] = tb;

                if (rawValBins != null)
                {
                    byte[] vb = new byte[nVa];
                    for (int i = 0; i < nVa; i++)
                    {
                        float val = ReadFeatureValue(colMemories, nativeCols, (float*)rowMajorPtr, vaRows[i], col, nFeat);
                        vb[i] = EncodeCategoryBin(val, clampedMax);
                    }
                    rawValBins[col] = vb;
                }
                return;
            }

            // Check EFB eligibility: >= 85% zeros, all finite non-negative
            int zeroCount = 0;
            bool hasNegativeOrNan = false;
            int finiteCount = 0;
            for (int i = 0; i < nTr; i++)
            {
                float v = colVals[i];
                if (float.IsNaN(v))
                {
                    hasNegativeOrNan = true;
                }
                else
                {
                    finiteCount++;
                    if (v == 0f) zeroCount++;
                    else if (v < 0f) hasNegativeOrNan = true;
                }
            }

            bool isSparsePos = enableEfb && !hasNegativeOrNan && nTr >= 64 && zeroCount >= (int)(nTr * 0.85);
            if (isSparsePos)
            {
                // Extract positive values for EFB bundling (bin 0 = 0.0f, bins 1..k = positive quantiles)
                int posCount = nTr - zeroCount;
                float[] posSample = new float[Math.Min(posCount, 65536)];
                int idx = 0;
                if (posCount <= 65536)
                {
                    for (int i = 0; i < nTr; i++)
                    {
                        if (colVals[i] > 0f) posSample[idx++] = colVals[i];
                    }
                }
                else
                {
                    double step = (double)nTr / 65536;
                    for (int i = 0; i < 65536 && idx < posSample.Length; i++)
                    {
                        float v = colVals[(int)(i * step)];
                        if (v > 0f) posSample[idx++] = v;
                    }
                }

                Array.Sort(posSample, 0, idx);
                var tList = new List<float>(32) { 0.0f };
                float prevT = 0.0f;
                int subBins = Math.Min(effMaxBins - 1, 32);
                for (int b = 1; b < subBins && idx > 0; b++)
                {
                    int pos = (int)(((long)b * idx) / subBins);
                    if (pos >= idx) pos = idx - 1;
                    float t = posSample[pos];
                    if (float.IsFinite(t) && t > prevT + 1e-12f)
                    {
                        tList.Add(t);
                        prevT = t;
                    }
                }

                float[] tArr = tList.ToArray();
                thresholds[col] = tArr;
                sparseEligible[col] = tArr.Length <= 64;
                sparseActiveCounts[col] = posCount;
                sparseBinCount[col] = tArr.Length; // active bins count (thresholds[0] = 0.0f -> bin 0 is <=0, bins 1..tArr.Length are >0)

                byte[] tb = new byte[nTr];
                for (int i = 0; i < nTr; i++) tb[i] = FindNumericBin(tArr, colVals[i]);
                rawBins[col] = tb;

                if (rawValBins != null)
                {
                    byte[] vb = new byte[nVa];
                    for (int i = 0; i < nVa; i++)
                    {
                        float val = ReadFeatureValue(colMemories, nativeCols, (float*)rowMajorPtr, vaRows[i], col, nFeat);
                        vb[i] = FindNumericBin(tArr, val);
                    }
                    rawValBins[col] = vb;
                }
                return;
            }

            // Standard numeric quantile sketching
            float[] sampleVals;
            if (finiteCount == 0)
            {
                thresholds[col] = Array.Empty<float>();
                byte[] tb = new byte[nTr];
                Array.Fill(tb, (byte)MissingBin);
                rawBins[col] = tb;
                if (rawValBins != null)
                {
                    byte[] vb = new byte[nVa];
                    for (int i = 0; i < nVa; i++)
                    {
                        float val = ReadFeatureValue(colMemories, nativeCols, (float*)rowMajorPtr, vaRows[i], col, nFeat);
                        vb[i] = float.IsNaN(val) ? (byte)MissingBin : (byte)0;
                    }
                    rawValBins[col] = vb;
                }
                return;
            }

            int m = Math.Min(nTr, 65536);
            sampleVals = new float[m];
            int sLen = 0;
            if (nTr <= 65536)
            {
                for (int i = 0; i < nTr; i++)
                {
                    if (float.IsFinite(colVals[i])) sampleVals[sLen++] = colVals[i];
                }
            }
            else
            {
                double stride = (double)nTr / m;
                for (int i = 0; i < m; i++)
                {
                    float v = colVals[(int)(i * stride)];
                    if (float.IsFinite(v)) sampleVals[sLen++] = v;
                }
            }

            Array.Sort(sampleVals, 0, sLen);
            var threshList = new List<float>(effMaxBins);
            float prev = float.NaN;
            for (int b = 1; b < effMaxBins && sLen > 0; b++)
            {
                int pos = (int)(((long)b * sLen) / effMaxBins);
                if (pos >= sLen) pos = sLen - 1;
                float t = sampleVals[pos];
                if (threshList.Count == 0 || t > prev + 1e-12f)
                {
                    threshList.Add(t);
                    prev = t;
                }
            }

            float[] numThresh = threshList.ToArray();
            thresholds[col] = numThresh;

            byte[] numTb = new byte[nTr];
            for (int i = 0; i < nTr; i++) numTb[i] = FindNumericBin(numThresh, colVals[i]);
            rawBins[col] = numTb;

            if (rawValBins != null)
            {
                byte[] vb = new byte[nVa];
                for (int i = 0; i < nVa; i++)
                {
                    float val = ReadFeatureValue(colMemories, nativeCols, (float*)rowMajorPtr, vaRows[i], col, nFeat);
                    vb[i] = FindNumericBin(numThresh, val);
                }
                rawValBins[col] = vb;
            }
        });

        // Exclusive Feature Bundling (EFB): greedily pack sparse non-conflicting columns into dense bundles
        if (!enableEfb || nFeat < 4)
        {
            return BuildUnbundledStore(nTr, nFeat, rawBins, thresholds, isCat, catMaxCode, rawValBins);
        }

        var sparseCols = new List<int>();
        for (int c = 0; c < nFeat; c++)
        {
            if (sparseEligible[c]) sparseCols.Add(c);
        }

        if (sparseCols.Count < 2)
        {
            return BuildUnbundledStore(nTr, nFeat, rawBins, thresholds, isCat, catMaxCode, rawValBins);
        }

        // Sort sparse features by descending non-zero count (graph coloring heuristic)
        sparseCols.Sort((a, b) => sparseActiveCounts[b].CompareTo(sparseActiveCounts[a]));

        int maxConflicts = Math.Max(0, (int)(nTr * 0.0001)); // 0.01% max conflict allowance
        var bundles = new List<List<int>>();
        var bundleUsedBins = new List<int>();
        var assignedToBundle = new bool[nFeat];

        for (int idx = 0; idx < sparseCols.Count; idx++)
        {
            int c = sparseCols[idx];
            int needBins = sparseBinCount[c];
            bool placed = false;

            for (int bi = 0; bi < bundles.Count; bi++)
            {
                if (bundleUsedBins[bi] + needBins > 254) continue;

                // Count conflicts with existing members in this bundle
                int conflicts = 0;
                byte[] candBins = rawBins[c];
                List<int> members = bundles[bi];
                for (int r = 0; r < nTr && conflicts <= maxConflicts; r++)
                {
                    if (candBins[r] == 0) continue;
                    for (int mi = 0; mi < members.Count; mi++)
                    {
                        if (rawBins[members[mi]][r] != 0)
                        {
                            conflicts++;
                            break;
                        }
                    }
                }

                if (conflicts <= maxConflicts)
                {
                    members.Add(c);
                    bundleUsedBins[bi] += needBins;
                    assignedToBundle[c] = true;
                    placed = true;
                    break;
                }
            }

            if (!placed)
            {
                bundles.Add(new List<int> { c });
                bundleUsedBins.Add(1 + needBins); // bin 0 reserved for all-zero default
                assignedToBundle[c] = true;
            }
        }

        // Only keep multi-feature bundles as bundled; singletons revert to unbundled
        var outBinsList = new List<byte[]>();
        var outValBinsList = rawValBins != null ? new List<byte[]>() : null;
        var outIsBundled = new List<bool>();
        var outMembers = new List<FeatureBundleMember[]>();

        for (int c = 0; c < nFeat; c++)
        {
            if (!assignedToBundle[c])
            {
                outBinsList.Add(rawBins[c]);
                outValBinsList?.Add(rawValBins![c]);
                outIsBundled.Add(false);
                outMembers.Add(new[] { new FeatureBundleMember(c, 0, thresholds[c].Length) });
            }
        }

        for (int bi = 0; bi < bundles.Count; bi++)
        {
            List<int> members = bundles[bi];
            if (members.Count == 1)
            {
                int c = members[0];
                outBinsList.Add(rawBins[c]);
                outValBinsList?.Add(rawValBins![c]);
                outIsBundled.Add(false);
                outMembers.Add(new[] { new FeatureBundleMember(c, 0, thresholds[c].Length) });
                continue;
            }

            byte[] bundledCol = new byte[nTr];
            byte[]? bundledVal = rawValBins != null ? new byte[nVa] : null;
            var memberInfos = new FeatureBundleMember[members.Count];
            int offset = 1; // bin 0 is shared default

            for (int mi = 0; mi < members.Count; mi++)
            {
                int origFeat = members[mi];
                int kBins = sparseBinCount[origFeat];
                memberInfos[mi] = new FeatureBundleMember(origFeat, offset, kBins);

                byte[] src = rawBins[origFeat];
                for (int r = 0; r < nTr; r++)
                {
                    byte b = src[r];
                    if (b > 0 && b < MissingBin && bundledCol[r] == 0)
                    {
                        bundledCol[r] = (byte)(offset + (b - 1));
                    }
                }

                if (bundledVal != null && rawValBins != null)
                {
                    byte[] vsrc = rawValBins[origFeat];
                    for (int r = 0; r < nVa; r++)
                    {
                        byte b = vsrc[r];
                        if (b > 0 && b < MissingBin && bundledVal[r] == 0)
                        {
                            bundledVal[r] = (byte)(offset + (b - 1));
                        }
                    }
                }

                offset += kBins;
            }

            outBinsList.Add(bundledCol);
            outValBinsList?.Add(bundledVal!);
            outIsBundled.Add(true);
            outMembers.Add(memberInfos);
        }

        return new BinnedFeatureStore(
            nTr,
            nFeat,
            outBinsList.ToArray(),
            thresholds,
            isCat,
            catMaxCode,
            outIsBundled.ToArray(),
            outMembers.ToArray(),
            outValBinsList?.ToArray());
    }

    private static BinnedFeatureStore BuildUnbundledStore(
        int nTr,
        int nFeat,
        byte[][] rawBins,
        float[][] thresholds,
        bool[] isCat,
        int[] catMaxCode,
        byte[][]? rawValBins)
    {
        var isBundled = new bool[nFeat];
        var members = new FeatureBundleMember[nFeat][];
        for (int c = 0; c < nFeat; c++)
        {
            members[c] = new[] { new FeatureBundleMember(c, 0, thresholds[c].Length) };
        }
        return new BinnedFeatureStore(nTr, nFeat, rawBins, thresholds, isCat, catMaxCode, isBundled, members, rawValBins);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe float ReadFeatureValue(
        ReadOnlyMemory<float>[]? colMemories,
        float[][]? nativeCols,
        float* pRowMajor,
        int row,
        int col,
        int nFeat)
    {
        if (colMemories != null) return colMemories[col].Span[row];
        if (nativeCols != null) return nativeCols[col][row];
        return pRowMajor[(long)row * nFeat + col];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static byte FindNumericBin(float[] thresholds, float value)
    {
        if (float.IsNaN(value)) return MissingBin;
        int len = thresholds.Length;
        if (len == 0) return 0;

        int lo = 0;
        int hi = len;
        while (lo < hi)
        {
            int mid = (lo + hi) >> 1;
            if (value <= thresholds[mid]) hi = mid;
            else lo = mid + 1;
        }
        return (byte)lo;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static byte EncodeCategoryBin(float value, int maxCode)
    {
        if (float.IsNaN(value) || value < 0f) return MissingBin;
        int code = (int)MathF.Round(value);
        return code <= maxCode ? (byte)code : (byte)254;
    }
}
