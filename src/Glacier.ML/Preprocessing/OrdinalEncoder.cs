using System;
using System.Collections.Generic;

namespace Glacier.ML.Preprocessing;

/// <summary>
/// Encodes categorical string or integer values as dense contiguous integer indices (<c>0 .. NumCategories - 1</c>)
/// with explicit unknown-category handling (<c>-1f</c> or <c>float.NaN</c>).
/// </summary>
public sealed class OrdinalEncoder
{
    private readonly Dictionary<string, int> _stringMap = new(StringComparer.Ordinal);
    private readonly Dictionary<int, int> _intMap = new();
    private readonly float _unknownValue;
    private bool _isStringMode;
    private bool _isFitted;

    public int NumCategories { get; private set; }

    public OrdinalEncoder(float unknownValue = -1.0f)
    {
        _unknownValue = unknownValue;
    }

    public void Fit(ReadOnlySpan<string?> categories)
    {
        _stringMap.Clear();
        _intMap.Clear();
        _isStringMode = true;
        int next = 0;
        for (int i = 0; i < categories.Length; i++)
        {
            string? s = categories[i];
            if (s != null && !_stringMap.ContainsKey(s))
                _stringMap[s] = next++;
        }
        NumCategories = next;
        _isFitted = true;
    }

    public void Fit(ReadOnlySpan<int> categories)
    {
        _stringMap.Clear();
        _intMap.Clear();
        _isStringMode = false;
        int next = 0;
        for (int i = 0; i < categories.Length; i++)
        {
            if (!_intMap.ContainsKey(categories[i]))
                _intMap[categories[i]] = next++;
        }
        NumCategories = next;
        _isFitted = true;
    }

    public void Transform(ReadOnlySpan<string?> categories, Span<float> destination)
    {
        if (!_isFitted) throw new InvalidOperationException("OrdinalEncoder must be fit first.");
        if (!_isStringMode) throw new InvalidOperationException("OrdinalEncoder was fit on int categories.");
        if (destination.Length < categories.Length) throw new ArgumentException("Destination span too small.");

        for (int i = 0; i < categories.Length; i++)
        {
            string? s = categories[i];
            destination[i] = s != null && _stringMap.TryGetValue(s, out int idx) ? idx : _unknownValue;
        }
    }

    public void Transform(ReadOnlySpan<int> categories, Span<float> destination)
    {
        if (!_isFitted) throw new InvalidOperationException("OrdinalEncoder must be fit first.");
        if (_isStringMode) throw new InvalidOperationException("OrdinalEncoder was fit on string categories.");
        if (destination.Length < categories.Length) throw new ArgumentException("Destination span too small.");

        for (int i = 0; i < categories.Length; i++)
        {
            destination[i] = _intMap.TryGetValue(categories[i], out int idx) ? idx : _unknownValue;
        }
    }
}
