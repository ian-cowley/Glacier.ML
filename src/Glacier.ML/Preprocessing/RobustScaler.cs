using System;
using System.Runtime.CompilerServices;
using Glacier.ML.Core;

namespace Glacier.ML.Preprocessing;

/// <summary>
/// Scales features using statistics robust to outliers: <c>(x - median) / IQR</c>.
/// </summary>
public sealed class RobustScaler : ITransformer, IUnsupervisedEstimator<RobustScaler>
{
    private readonly float _quantileLow;
    private readonly float _quantileHigh;
    private float[]? _medians;
    private float[]? _invScales;

    public float[]? Medians => _medians;
    public float[]? InvScales => _invScales;

    public RobustScaler(float quantileLow = 0.25f, float quantileHigh = 0.75f)
    {
        if (quantileLow <= 0f || quantileHigh >= 1f || quantileLow >= quantileHigh)
            throw new ArgumentOutOfRangeException(nameof(quantileLow), "Quantile range must satisfy 0 < low < high < 1.");
        _quantileLow = quantileLow;
        _quantileHigh = quantileHigh;
    }

    RobustScaler IUnsupervisedEstimator<RobustScaler>.Fit(FeatureMatrix features)
    {
        Fit(features);
        return this;
    }

    public void Fit(FeatureMatrix features)
    {
        ArgumentNullException.ThrowIfNull(features);
        int rows = features.Rows;
        int cols = features.Columns;
        if (rows <= 0 || cols <= 0) throw new ArgumentException("FeatureMatrix must be non-empty.");

        _medians = new float[cols];
        _invScales = new float[cols];
        float[] colBuf = new float[rows];

        for (int c = 0; c < cols; c++)
        {
            features.CopyColumn(c, colBuf);
            int valid = 0;
            for (int r = 0; r < rows; r++) if (!float.IsNaN(colBuf[r])) colBuf[valid++] = colBuf[r];
            if (valid == 0) { _medians[c] = 0f; _invScales[c] = 1f; continue; }

            Array.Sort(colBuf, 0, valid);
            _medians[c] = QuantileSorted(colBuf.AsSpan(0, valid), 0.5f);
            float qLow = QuantileSorted(colBuf.AsSpan(0, valid), _quantileLow);
            float qHigh = QuantileSorted(colBuf.AsSpan(0, valid), _quantileHigh);
            float iqr = qHigh - qLow;
            _invScales[c] = iqr > 1e-8f ? 1.0f / iqr : 1.0f;
        }
    }

    private static float QuantileSorted(ReadOnlySpan<float> sorted, float q)
    {
        if (sorted.Length == 1) return sorted[0];
        float pos = q * (sorted.Length - 1);
        int lo = (int)MathF.Floor(pos);
        int hi = Math.Min(lo + 1, sorted.Length - 1);
        float frac = pos - lo;
        return sorted[lo] * (1f - frac) + sorted[hi] * frac;
    }

    public void Transform(FeatureMatrix features)
    {
        ArgumentNullException.ThrowIfNull(features);
        if (_medians == null || _invScales == null) throw new InvalidOperationException("RobustScaler must be fit first.");
        int rows = features.Rows;
        int cols = Math.Min(features.Columns, _medians.Length);

        if (features.IsColumnar)
        {
            if (!features.IsWritableColumnar) throw new InvalidOperationException("Cannot transform read-only columnar FeatureMatrix.");
            for (int c = 0; c < cols; c++)
            {
                Span<float> col = features.GetWritableColumn(c);
                float med = _medians[c], inv = _invScales[c];
                for (int r = 0; r < rows; r++) col[r] = (col[r] - med) * inv;
            }
            return;
        }

        for (int r = 0; r < rows; r++)
        {
            Span<float> row = features.GetRowSpan(r);
            TransformRow(row, row);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void TransformRow(ReadOnlySpan<float> input, Span<float> output)
    {
        if (_medians == null || _invScales == null) throw new InvalidOperationException("RobustScaler must be fit first.");
        int len = Math.Min(input.Length, _medians.Length);
        if (output.Length < len) throw new ArgumentException("Output span too small.");

        for (int i = 0; i < len; i++) output[i] = (input[i] - _medians[i]) * _invScales[i];
    }
}
