using System;
using System.Collections.Generic;
using Glacier.ML.Core;

namespace Glacier.ML.Preprocessing;

public enum ImputeStrategy
{
    Mean = 0,
    Median = 1,
    MostFrequent = 2,
    Constant = 3
}

/// <summary>
/// Replaces missing (<see cref="float.NaN"/>) feature values column-wise using Mean, Median, MostFrequent, or Constant statistics.
/// </summary>
public sealed class SimpleImputer : ITransformer, IUnsupervisedEstimator<SimpleImputer>
{
    private readonly ImputeStrategy _strategy;
    private readonly float _fillValue;
    private float[] _statistics = Array.Empty<float>();

    public ImputeStrategy Strategy => _strategy;
    public float FillValue => _fillValue;
    public float[] Statistics => _statistics;

    public SimpleImputer(ImputeStrategy strategy = ImputeStrategy.Mean, float fillValue = 0f)
    {
        _strategy = strategy;
        _fillValue = fillValue;
    }

    SimpleImputer IUnsupervisedEstimator<SimpleImputer>.Fit(FeatureMatrix features)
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

        _statistics = new float[cols];
        if (_strategy == ImputeStrategy.Constant)
        {
            Array.Fill(_statistics, _fillValue);
            return;
        }

        float[] buf = new float[rows];
        for (int c = 0; c < cols; c++)
        {
            features.CopyColumn(c, buf);
            int valid = 0;
            for (int r = 0; r < rows; r++)
            {
                if (!float.IsNaN(buf[r])) buf[valid++] = buf[r];
            }

            if (valid == 0)
            {
                _statistics[c] = _fillValue;
                continue;
            }

            switch (_strategy)
            {
                case ImputeStrategy.Mean:
                    double sum = 0.0;
                    for (int i = 0; i < valid; i++) sum += buf[i];
                    _statistics[c] = (float)(sum / valid);
                    break;

                case ImputeStrategy.Median:
                    Array.Sort(buf, 0, valid);
                    int mid = valid / 2;
                    _statistics[c] = (valid & 1) == 1 ? buf[mid] : 0.5f * (buf[mid - 1] + buf[mid]);
                    break;

                case ImputeStrategy.MostFrequent:
                    Array.Sort(buf, 0, valid);
                    float bestVal = buf[0];
                    int bestCount = 1, curCount = 1;
                    for (int i = 1; i < valid; i++)
                    {
                        if (buf[i] == buf[i - 1]) curCount++;
                        else curCount = 1;
                        if (curCount > bestCount) { bestCount = curCount; bestVal = buf[i]; }
                    }
                    _statistics[c] = bestVal;
                    break;
            }
        }
    }

    public void Transform(FeatureMatrix features)
    {
        ArgumentNullException.ThrowIfNull(features);
        if (_statistics.Length == 0) throw new InvalidOperationException("SimpleImputer must be fit first.");
        int rows = features.Rows;
        int cols = Math.Min(features.Columns, _statistics.Length);

        if (features.IsColumnar)
        {
            if (!features.IsWritableColumnar)
                throw new InvalidOperationException("Cannot transform read-only columnar FeatureMatrix in-place.");
            for (int c = 0; c < cols; c++)
            {
                Span<float> col = features.GetWritableColumn(c);
                float stat = _statistics[c];
                for (int r = 0; r < rows; r++) if (float.IsNaN(col[r])) col[r] = stat;
            }
            return;
        }

        for (int r = 0; r < rows; r++)
        {
            Span<float> row = features.GetRowSpan(r);
            TransformRow(row, row);
        }
    }

    public void TransformRow(ReadOnlySpan<float> input, Span<float> output)
    {
        if (_statistics.Length == 0) throw new InvalidOperationException("SimpleImputer must be fit first.");
        int len = Math.Min(input.Length, _statistics.Length);
        if (output.Length < len) throw new ArgumentException("Output span too small.");

        for (int i = 0; i < len; i++)
        {
            float v = input[i];
            output[i] = float.IsNaN(v) ? _statistics[i] : v;
        }
    }
}
