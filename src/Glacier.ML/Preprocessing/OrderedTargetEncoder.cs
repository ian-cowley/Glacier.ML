using System;
using System.Collections.Generic;
using Glacier.ML.Core;

namespace Glacier.ML.Preprocessing;

/// <summary>
/// CatBoost-style Ordered Target Encoder that eliminates target leakage during training
/// by computing category target statistics strictly from preceding rows across random permutations.
/// </summary>
public sealed class OrderedTargetEncoder
{
    private readonly double _smoothing;
    private readonly int _numPermutations;
    private readonly int _seed;

    private readonly Dictionary<int, float> _intTargetMap = new();
    private readonly Dictionary<string, float> _stringTargetMap = new(StringComparer.Ordinal);
    private float _nullTargetEncoding;
    private float _globalPrior;
    private bool _isStringMode;
    private bool _isFitted;

    public float GlobalPrior => _globalPrior;
    public double Smoothing => _smoothing;

    public OrderedTargetEncoder(double smoothing = 10.0, int numPermutations = 4, int seed = 42)
    {
        if (!double.IsFinite(smoothing) || smoothing < 0.0)
            throw new ArgumentOutOfRangeException(nameof(smoothing), "Smoothing must be finite and non-negative.");
        if (numPermutations <= 0)
            throw new ArgumentOutOfRangeException(nameof(numPermutations), "NumPermutations must be positive.");

        _smoothing = smoothing;
        _numPermutations = numPermutations;
        _seed = seed;
    }

    public void Fit(ReadOnlySpan<int> categories, ReadOnlySpan<float> targets)
    {
        if (categories.Length != targets.Length || categories.Length == 0)
            throw new ArgumentException("Categories and targets must have equal non-zero length.");

        _intTargetMap.Clear();
        _stringTargetMap.Clear();
        _isStringMode = false;

        int n = categories.Length;
        double sumAll = 0.0;
        var sums = new Dictionary<int, double>();
        var counts = new Dictionary<int, int>();

        for (int i = 0; i < n; i++)
        {
            double y = targets[i];
            sumAll += y;
            int cat = categories[i];
            sums[cat] = sums.TryGetValue(cat, out double s) ? s + y : y;
            counts[cat] = counts.TryGetValue(cat, out int c) ? c + 1 : 1;
        }

        _globalPrior = (float)(sumAll / n);
        foreach (var kv in sums)
        {
            int c = counts[kv.Key];
            _intTargetMap[kv.Key] = (float)((kv.Value + _globalPrior * _smoothing) / (c + _smoothing));
        }
        _isFitted = true;
    }

    public void FitTransform(ReadOnlySpan<int> categories, ReadOnlySpan<float> targets, Span<float> encodedOut)
    {
        if (categories.Length != targets.Length || categories.Length == 0)
            throw new ArgumentException("Categories and targets must have equal non-zero length.");
        if (encodedOut.Length < categories.Length)
            throw new ArgumentException("Output span is smaller than categories length.", nameof(encodedOut));

        Fit(categories, targets);

        int n = categories.Length;
        double[] accum = new double[n];
        int[] perm = new int[n];
        var rng = new Random(_seed);
        var cumSum = new Dictionary<int, double>();
        var cumCnt = new Dictionary<int, int>();

        for (int p = 0; p < _numPermutations; p++)
        {
            for (int i = 0; i < n; i++) perm[i] = i;
            for (int i = n - 1; i > 0; i--)
            {
                int j = rng.Next(i + 1);
                (perm[i], perm[j]) = (perm[j], perm[i]);
            }

            cumSum.Clear();
            cumCnt.Clear();

            for (int idx = 0; idx < n; idx++)
            {
                int r = perm[idx];
                int cat = categories[r];
                cumSum.TryGetValue(cat, out double s);
                cumCnt.TryGetValue(cat, out int c);

                accum[r] += (s + _globalPrior * _smoothing) / (c + _smoothing);

                cumSum[cat] = s + targets[r];
                cumCnt[cat] = c + 1;
            }
        }

        double invP = 1.0 / _numPermutations;
        for (int i = 0; i < n; i++)
        {
            encodedOut[i] = (float)(accum[i] * invP);
        }
    }

    public void Fit(ReadOnlySpan<string?> categories, ReadOnlySpan<float> targets)
    {
        if (categories.Length != targets.Length || categories.Length == 0)
            throw new ArgumentException("Categories and targets must have equal non-zero length.");

        _intTargetMap.Clear();
        _stringTargetMap.Clear();
        _isStringMode = true;

        int n = categories.Length;
        double sumAll = 0.0;
        double nullSum = 0.0;
        int nullCnt = 0;
        var sums = new Dictionary<string, double>(StringComparer.Ordinal);
        var counts = new Dictionary<string, int>(StringComparer.Ordinal);

        for (int i = 0; i < n; i++)
        {
            double y = targets[i];
            sumAll += y;
            string? cat = categories[i];
            if (cat == null)
            {
                nullSum += y;
                nullCnt++;
            }
            else
            {
                sums[cat] = sums.TryGetValue(cat, out double s) ? s + y : y;
                counts[cat] = counts.TryGetValue(cat, out int c) ? c + 1 : 1;
            }
        }

        _globalPrior = (float)(sumAll / n);
        _nullTargetEncoding = nullCnt > 0
            ? (float)((nullSum + _globalPrior * _smoothing) / (nullCnt + _smoothing))
            : _globalPrior;

        foreach (var kv in sums)
        {
            int c = counts[kv.Key];
            _stringTargetMap[kv.Key] = (float)((kv.Value + _globalPrior * _smoothing) / (c + _smoothing));
        }
        _isFitted = true;
    }

    public void FitTransform(ReadOnlySpan<string?> categories, ReadOnlySpan<float> targets, Span<float> encodedOut)
    {
        if (categories.Length != targets.Length || categories.Length == 0)
            throw new ArgumentException("Categories and targets must have equal non-zero length.");
        if (encodedOut.Length < categories.Length)
            throw new ArgumentException("Output span is smaller than categories length.", nameof(encodedOut));

        Fit(categories, targets);

        int n = categories.Length;
        double[] accum = new double[n];
        int[] perm = new int[n];
        var rng = new Random(_seed);
        var cumSum = new Dictionary<string, double>(StringComparer.Ordinal);
        var cumCnt = new Dictionary<string, int>(StringComparer.Ordinal);

        for (int p = 0; p < _numPermutations; p++)
        {
            for (int i = 0; i < n; i++) perm[i] = i;
            for (int i = n - 1; i > 0; i--)
            {
                int j = rng.Next(i + 1);
                (perm[i], perm[j]) = (perm[j], perm[i]);
            }

            cumSum.Clear();
            cumCnt.Clear();
            double nullSum = 0.0;
            int nullCnt = 0;

            for (int idx = 0; idx < n; idx++)
            {
                int r = perm[idx];
                string? cat = categories[r];
                if (cat == null)
                {
                    accum[r] += (nullSum + _globalPrior * _smoothing) / (nullCnt + _smoothing);
                    nullSum += targets[r];
                    nullCnt++;
                }
                else
                {
                    cumSum.TryGetValue(cat, out double s);
                    cumCnt.TryGetValue(cat, out int c);
                    accum[r] += (s + _globalPrior * _smoothing) / (c + _smoothing);
                    cumSum[cat] = s + targets[r];
                    cumCnt[cat] = c + 1;
                }
            }
        }

        double invP = 1.0 / _numPermutations;
        for (int i = 0; i < n; i++)
        {
            encodedOut[i] = (float)(accum[i] * invP);
        }
    }

    public void Transform(ReadOnlySpan<int> categories, Span<float> encodedOut)
    {
        if (!_isFitted) throw new InvalidOperationException("OrderedTargetEncoder must be fit first.");
        if (_isStringMode) throw new InvalidOperationException("Encoder was fit on string categories.");
        if (encodedOut.Length < categories.Length) throw new ArgumentException("Output span too small.", nameof(encodedOut));

        for (int i = 0; i < categories.Length; i++)
        {
            encodedOut[i] = _intTargetMap.TryGetValue(categories[i], out float val) ? val : _globalPrior;
        }
    }

    public void Transform(ReadOnlySpan<string?> categories, Span<float> encodedOut)
    {
        if (!_isFitted) throw new InvalidOperationException("OrderedTargetEncoder must be fit first.");
        if (!_isStringMode) throw new InvalidOperationException("Encoder was fit on int categories.");
        if (encodedOut.Length < categories.Length) throw new ArgumentException("Output span too small.", nameof(encodedOut));

        for (int i = 0; i < categories.Length; i++)
        {
            string? cat = categories[i];
            encodedOut[i] = cat == null
                ? _nullTargetEncoding
                : (_stringTargetMap.TryGetValue(cat, out float val) ? val : _globalPrior);
        }
    }
}
