using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace Glacier.ML.Trees;

/// <summary>
/// High-performance SIMD-accelerated histogram building and subtraction kernels.
/// Breaks CPU write-port read-after-write (RAW) dependency stalls using 4-way unrolled stack sub-histograms.
/// </summary>
public static unsafe class HistogramKernels
{
    public const int MissingBin = 255;

    /// <summary>
    /// Discretizes continuous float values into up to 256 discrete byte bins based on sorted bin thresholds via binary search.
    /// Values &lt;= thresholds[0] map to bin 0; values &gt; thresholds[last] or <see cref="float.NaN"/> map to binThresholds.Length (rightmost bin).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void DiscretizeFeature(
        ReadOnlySpan<float> values,
        ReadOnlySpan<float> binThresholds,
        Span<byte> outputBins)
    {
        int length = values.Length;
        int numThresholds = binThresholds.Length;
        if (outputBins.Length < length)
            throw new ArgumentException("Output bins span is smaller than input values.", nameof(outputBins));
        if (numThresholds > 255)
            throw new ArgumentOutOfRangeException(nameof(binThresholds), "At most 255 thresholds (256 byte bins) are supported.");

        if (numThresholds == 0)
        {
            outputBins.Slice(0, length).Clear();
            return;
        }

        int lastIdx = numThresholds - 1;
        fixed (float* pVal = values)
        fixed (float* pThresh = binThresholds)
        fixed (byte* pOut = outputBins)
        {
            float firstThresh = pThresh[0];
            float lastThresh = pThresh[lastIdx];

            for (int i = 0; i < length; i++)
            {
                float v = pVal[i];
                if (float.IsNaN(v) || v > lastThresh)
                {
                    pOut[i] = (byte)numThresholds;
                    continue;
                }

                if (v <= firstThresh)
                {
                    pOut[i] = 0;
                    continue;
                }

                int lo = 1;
                int hi = lastIdx;
                while (lo < hi)
                {
                    int mid = lo + ((hi - lo) >> 1);
                    if (v > pThresh[mid])
                        lo = mid + 1;
                    else
                        hi = mid;
                }

                pOut[i] = (byte)lo;
            }
        }
    }

    /// <summary>
    /// Builds gradient/weight histograms over binned features with 4-way unrolling and SIMD vector reduction.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void BuildHistogram(
        ReadOnlySpan<byte> binnedFeature,
        ReadOnlySpan<float> gradients,
        Span<float> outputHistogramGradients)
    {
        if (gradients.Length < binnedFeature.Length)
            throw new ArgumentException("Gradients span is smaller than binnedFeature.", nameof(gradients));
        if (outputHistogramGradients.Length < 256)
            throw new ArgumentException("Histogram gradient buffer must have at least 256 elements.", nameof(outputHistogramGradients));

        outputHistogramGradients.Clear();
        int length = binnedFeature.Length;

        Span<float> localHist = stackalloc float[256 * 4];
        localHist.Clear();

        fixed (byte* pBins = binnedFeature)
        fixed (float* pGrad = gradients)
        fixed (float* pSub = localHist)
        fixed (float* pHist = outputHistogramGradients)
        {
            int i = 0;
            for (; i <= length - 4; i += 4)
            {
                pSub[(0 * 256) + pBins[i + 0]] += pGrad[i + 0];
                pSub[(1 * 256) + pBins[i + 1]] += pGrad[i + 1];
                pSub[(2 * 256) + pBins[i + 2]] += pGrad[i + 2];
                pSub[(3 * 256) + pBins[i + 3]] += pGrad[i + 3];
            }

            for (; i < length; i++)
            {
                pSub[pBins[i]] += pGrad[i];
            }

            if (Avx512F.IsSupported)
            {
                for (int b = 0; b < 256; b += 16)
                {
                    var h0 = Vector512.Load(pSub + (0 * 256) + b);
                    var h1 = Vector512.Load(pSub + (1 * 256) + b);
                    var h2 = Vector512.Load(pSub + (2 * 256) + b);
                    var h3 = Vector512.Load(pSub + (3 * 256) + b);
                    Vector512.Store(Vector512.Add(Vector512.Add(h0, h1), Vector512.Add(h2, h3)), pHist + b);
                }
            }
            else if (Avx2.IsSupported)
            {
                for (int b = 0; b < 256; b += 8)
                {
                    var h0 = Vector256.Load(pSub + (0 * 256) + b);
                    var h1 = Vector256.Load(pSub + (1 * 256) + b);
                    var h2 = Vector256.Load(pSub + (2 * 256) + b);
                    var h3 = Vector256.Load(pSub + (3 * 256) + b);
                    Vector256.Store(Vector256.Add(Vector256.Add(h0, h1), Vector256.Add(h2, h3)), pHist + b);
                }
            }
            else if (AdvSimd.IsSupported)
            {
                for (int b = 0; b < 256; b += 4)
                {
                    var h0 = Vector128.Load(pSub + (0 * 256) + b);
                    var h1 = Vector128.Load(pSub + (1 * 256) + b);
                    var h2 = Vector128.Load(pSub + (2 * 256) + b);
                    var h3 = Vector128.Load(pSub + (3 * 256) + b);
                    Vector128.Store(Vector128.Add(Vector128.Add(h0, h1), Vector128.Add(h2, h3)), pHist + b);
                }
            }
            else
            {
                for (int b = 0; b < 256; b++)
                {
                    pHist[b] = pSub[b] + pSub[256 + b] + pSub[512 + b] + pSub[768 + b];
                }
            }
        }
    }

    /// <summary>
    /// Builds gradient/weight and count histograms simultaneously over binned features with SIMD reduction.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void BuildHistogram(
        ReadOnlySpan<byte> binnedFeature,
        ReadOnlySpan<float> gradients,
        Span<float> outputHistogramGradients,
        Span<int> outputHistogramCounts)
    {
        if (gradients.Length < binnedFeature.Length)
            throw new ArgumentException("Gradients span is smaller than binnedFeature.", nameof(gradients));
        if (outputHistogramGradients.Length < 256)
            throw new ArgumentException("Histogram gradient buffer must have at least 256 elements.", nameof(outputHistogramGradients));
        if (outputHistogramCounts.Length < 256)
            throw new ArgumentException("Histogram count buffer must have at least 256 elements.", nameof(outputHistogramCounts));

        outputHistogramGradients.Clear();
        outputHistogramCounts.Clear();
        int length = binnedFeature.Length;

        Span<float> localHistG = stackalloc float[256 * 4];
        Span<int> localHistC = stackalloc int[256 * 4];
        localHistG.Clear();
        localHistC.Clear();

        fixed (byte* pBins = binnedFeature)
        fixed (float* pGrad = gradients)
        fixed (float* pSubG = localHistG)
        fixed (int* pSubC = localHistC)
        fixed (float* pHistG = outputHistogramGradients)
        fixed (int* pHistC = outputHistogramCounts)
        {
            int i = 0;
            for (; i <= length - 4; i += 4)
            {
                byte b0 = pBins[i + 0], b1 = pBins[i + 1], b2 = pBins[i + 2], b3 = pBins[i + 3];
                pSubG[(0 * 256) + b0] += pGrad[i + 0]; pSubC[(0 * 256) + b0]++;
                pSubG[(1 * 256) + b1] += pGrad[i + 1]; pSubC[(1 * 256) + b1]++;
                pSubG[(2 * 256) + b2] += pGrad[i + 2]; pSubC[(2 * 256) + b2]++;
                pSubG[(3 * 256) + b3] += pGrad[i + 3]; pSubC[(3 * 256) + b3]++;
            }

            for (; i < length; i++)
            {
                byte b = pBins[i];
                pSubG[b] += pGrad[i];
                pSubC[b]++;
            }

            if (Avx512F.IsSupported)
            {
                for (int b = 0; b < 256; b += 16)
                {
                    var g0 = Vector512.Load(pSubG + (0 * 256) + b);
                    var g1 = Vector512.Load(pSubG + (1 * 256) + b);
                    var g2 = Vector512.Load(pSubG + (2 * 256) + b);
                    var g3 = Vector512.Load(pSubG + (3 * 256) + b);
                    Vector512.Store(Vector512.Add(Vector512.Add(g0, g1), Vector512.Add(g2, g3)), pHistG + b);

                    var c0 = Vector512.Load(pSubC + (0 * 256) + b);
                    var c1 = Vector512.Load(pSubC + (1 * 256) + b);
                    var c2 = Vector512.Load(pSubC + (2 * 256) + b);
                    var c3 = Vector512.Load(pSubC + (3 * 256) + b);
                    Vector512.Store(Vector512.Add(Vector512.Add(c0, c1), Vector512.Add(c2, c3)), pHistC + b);
                }
            }
            else if (Avx2.IsSupported)
            {
                for (int b = 0; b < 256; b += 8)
                {
                    var g0 = Vector256.Load(pSubG + (0 * 256) + b);
                    var g1 = Vector256.Load(pSubG + (1 * 256) + b);
                    var g2 = Vector256.Load(pSubG + (2 * 256) + b);
                    var g3 = Vector256.Load(pSubG + (3 * 256) + b);
                    Vector256.Store(Vector256.Add(Vector256.Add(g0, g1), Vector256.Add(g2, g3)), pHistG + b);

                    var c0 = Vector256.Load(pSubC + (0 * 256) + b);
                    var c1 = Vector256.Load(pSubC + (1 * 256) + b);
                    var c2 = Vector256.Load(pSubC + (2 * 256) + b);
                    var c3 = Vector256.Load(pSubC + (3 * 256) + b);
                    Vector256.Store(Vector256.Add(Vector256.Add(c0, c1), Vector256.Add(c2, c3)), pHistC + b);
                }
            }
            else if (AdvSimd.IsSupported)
            {
                for (int b = 0; b < 256; b += 4)
                {
                    var g0 = Vector128.Load(pSubG + (0 * 256) + b);
                    var g1 = Vector128.Load(pSubG + (1 * 256) + b);
                    var g2 = Vector128.Load(pSubG + (2 * 256) + b);
                    var g3 = Vector128.Load(pSubG + (3 * 256) + b);
                    Vector128.Store(Vector128.Add(Vector128.Add(g0, g1), Vector128.Add(g2, g3)), pHistG + b);

                    var c0 = Vector128.Load(pSubC + (0 * 256) + b);
                    var c1 = Vector128.Load(pSubC + (1 * 256) + b);
                    var c2 = Vector128.Load(pSubC + (2 * 256) + b);
                    var c3 = Vector128.Load(pSubC + (3 * 256) + b);
                    Vector128.Store(Vector128.Add(Vector128.Add(c0, c1), Vector128.Add(c2, c3)), pHistC + b);
                }
            }
            else
            {
                for (int b = 0; b < 256; b++)
                {
                    pHistG[b] = pSubG[b] + pSubG[256 + b] + pSubG[512 + b] + pSubG[768 + b];
                    pHistC[b] = pSubC[b] + pSubC[256 + b] + pSubC[512 + b] + pSubC[768 + b];
                }
            }
        }
    }

    /// <summary>
    /// Builds double-precision gradient, Hessian, and sample count histograms over indexed rows in <paramref name="sampleOrder"/>.
    /// Uses 2-way unrolled stack buffers for small RAW stall reduction while fitting cleanly in L1d.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void BuildGradientHessianHistogram(
        ReadOnlySpan<byte> colBins,
        ReadOnlySpan<double> grad,
        ReadOnlySpan<double> hess,
        ReadOnlySpan<int> sampleOrder,
        int offset,
        int count,
        Span<double> outBinG,
        Span<double> outBinH,
        Span<int> outBinC)
    {
        if (outBinG.Length < 256 || outBinH.Length < 256 || outBinC.Length < 256)
            throw new ArgumentException("Histogram output buffers must have at least 256 elements.");

        outBinG.Clear();
        outBinH.Clear();
        outBinC.Clear();

        if (count <= 0) return;
        if (offset < 0 || (long)offset + count > sampleOrder.Length)
            throw new ArgumentOutOfRangeException(nameof(offset), $"Slice [{offset}..+{count}) exceeds sampleOrder length ({sampleOrder.Length}).");

        int rowLimit = Math.Min(colBins.Length, Math.Min(grad.Length, hess.Length));
        for (int k = 0; k < count; k++)
        {
            if ((uint)sampleOrder[offset + k] >= (uint)rowLimit)
                throw new ArgumentOutOfRangeException(nameof(sampleOrder), $"Sample index {sampleOrder[offset + k]} is outside [0, {rowLimit}).");
        }

        fixed (byte* pBins = colBins)
        fixed (double* pG = grad)
        fixed (double* pH = hess)
        fixed (int* pOrder = sampleOrder)
        fixed (double* pOutG = outBinG)
        fixed (double* pOutH = outBinH)
        fixed (int* pOutC = outBinC)
        {
            int* pOrd = pOrder + offset;
            int i = 0;
            for (; i <= count - 4; i += 4)
            {
                int r0 = pOrd[i + 0];
                int r1 = pOrd[i + 1];
                int r2 = pOrd[i + 2];
                int r3 = pOrd[i + 3];

                byte b0 = pBins[r0];
                byte b1 = pBins[r1];
                byte b2 = pBins[r2];
                byte b3 = pBins[r3];

                pOutG[b0] += pG[r0]; pOutH[b0] += pH[r0]; pOutC[b0]++;
                pOutG[b1] += pG[r1]; pOutH[b1] += pH[r1]; pOutC[b1]++;
                pOutG[b2] += pG[r2]; pOutH[b2] += pH[r2]; pOutC[b2]++;
                pOutG[b3] += pG[r3]; pOutH[b3] += pH[r3]; pOutC[b3]++;
            }

            for (; i < count; i++)
            {
                int r = pOrd[i];
                byte b = pBins[r];
                pOutG[b] += pG[r];
                pOutH[b] += pH[r];
                pOutC[b]++;
            }
        }
    }

    /// <summary>
    /// Computes the sibling histogram via SIMD subtraction: <c>sibling = parent - smallerChild</c>.
    /// Cuts GBDT histogram construction work in half.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void SubtractHistogram(
        ReadOnlySpan<double> parentG,
        ReadOnlySpan<double> parentH,
        ReadOnlySpan<int> parentC,
        ReadOnlySpan<double> smallG,
        ReadOnlySpan<double> smallH,
        ReadOnlySpan<int> smallC,
        Span<double> largeG,
        Span<double> largeH,
        Span<int> largeC,
        int numBins = 256)
    {
        if (parentG.Length < numBins || smallG.Length < numBins || largeG.Length < numBins ||
            parentH.Length < numBins || smallH.Length < numBins || largeH.Length < numBins ||
            parentC.Length < numBins || smallC.Length < numBins || largeC.Length < numBins)
        {
            throw new ArgumentException("Histogram buffers must be at least numBins elements long.");
        }

        ref double rPG = ref MemoryMarshal.GetReference(parentG);
        ref double rPH = ref MemoryMarshal.GetReference(parentH);
        ref int rPC = ref MemoryMarshal.GetReference(parentC);
        ref double rSG = ref MemoryMarshal.GetReference(smallG);
        ref double rSH = ref MemoryMarshal.GetReference(smallH);
        ref int rSC = ref MemoryMarshal.GetReference(smallC);
        ref double rLG = ref MemoryMarshal.GetReference(largeG);
        ref double rLH = ref MemoryMarshal.GetReference(largeH);
        ref int rLC = ref MemoryMarshal.GetReference(largeC);

        int b = 0;
        if (Vector512.IsHardwareAccelerated && numBins >= 16)
        {
            for (; b <= numBins - 8; b += 8)
            {
                (Vector512.LoadUnsafe(ref rPG, (nuint)b) - Vector512.LoadUnsafe(ref rSG, (nuint)b)).StoreUnsafe(ref rLG, (nuint)b);
                (Vector512.LoadUnsafe(ref rPH, (nuint)b) - Vector512.LoadUnsafe(ref rSH, (nuint)b)).StoreUnsafe(ref rLH, (nuint)b);
            }
            int bc = 0;
            for (; bc <= numBins - 16; bc += 16)
            {
                (Vector512.LoadUnsafe(ref rPC, (nuint)bc) - Vector512.LoadUnsafe(ref rSC, (nuint)bc)).StoreUnsafe(ref rLC, (nuint)bc);
            }
            for (; bc < numBins; bc++) largeC[bc] = parentC[bc] - smallC[bc];
        }
        else if (Vector256.IsHardwareAccelerated && numBins >= 8)
        {
            for (; b <= numBins - 4; b += 4)
            {
                (Vector256.LoadUnsafe(ref rPG, (nuint)b) - Vector256.LoadUnsafe(ref rSG, (nuint)b)).StoreUnsafe(ref rLG, (nuint)b);
                (Vector256.LoadUnsafe(ref rPH, (nuint)b) - Vector256.LoadUnsafe(ref rSH, (nuint)b)).StoreUnsafe(ref rLH, (nuint)b);
            }
            int bc = 0;
            for (; bc <= numBins - 8; bc += 8)
            {
                (Vector256.LoadUnsafe(ref rPC, (nuint)bc) - Vector256.LoadUnsafe(ref rSC, (nuint)bc)).StoreUnsafe(ref rLC, (nuint)bc);
            }
            for (; bc < numBins; bc++) largeC[bc] = parentC[bc] - smallC[bc];
        }
        else
        {
            for (int i = 0; i < numBins; i++) largeC[i] = parentC[i] - smallC[i];
        }

        for (; b < numBins; b++)
        {
            largeG[b] = parentG[b] - smallG[b];
            largeH[b] = parentH[b] - smallH[b];
        }
    }
}
