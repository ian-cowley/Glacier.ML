using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;

namespace Glacier.ML.Core;

/// <summary>
/// High-performance contiguous 2D feature matrix designed for zero-copy machine learning training.
/// Stored in row-major contiguous memory or zero-copy columnar memory slices to saturate CPU cache lines.
/// </summary>
public sealed unsafe class FeatureMatrix : IDisposable
{
    private float[]? _data;
    private readonly unsafe float* _nativeData;
    private readonly bool _ownsNative;
    private readonly IDisposable? _lifetimeOwner;
    private readonly ReadOnlyMemory<float>[]? _columnarMemories;
    private readonly Memory<float>[]? _writableColumnarMemories;
    private readonly int _rows;
    private readonly int _cols;
    private readonly string[]? _featureNames;
    private int _disposed;

    public bool IsDisposed => Volatile.Read(ref _disposed) != 0;
    public int Rows => _rows;
    public int Columns => _cols;
    public string[]? FeatureNames => _featureNames;
    public bool IsColumnar => _columnarMemories != null;
    public bool IsWritableColumnar => _writableColumnarMemories != null;
    public bool IsNative => _nativeData != null;

    public unsafe float* NativePointer => _nativeData;

    public ReadOnlyMemory<float> Memory
    {
        get
        {
            ObjectDisposedException.ThrowIf(IsDisposed, this);
            int total = checked(_rows * _cols);
            return _data != null
                ? _data.AsMemory(0, total)
                : RawArray.AsMemory(0, total);
        }
    }

    public unsafe ReadOnlySpan<float> Span
    {
        get
        {
            ObjectDisposedException.ThrowIf(IsDisposed, this);
            int total = checked(_rows * _cols);
            if (_nativeData != null)
                return new ReadOnlySpan<float>(_nativeData, total);
            if (_data != null)
                return _data.AsSpan(0, total);
            return RawArray.AsSpan(0, total);
        }
    }

    /// <summary>
    /// Initializes a managed row-major pinned FeatureMatrix of given dimensions.
    /// </summary>
    public FeatureMatrix(int rows, int cols, string[]? featureNames = null)
    {
        if (rows <= 0) throw new ArgumentOutOfRangeException(nameof(rows), "Rows must be positive.");
        if (cols <= 0) throw new ArgumentOutOfRangeException(nameof(cols), "Columns must be positive.");
        long totalLong = (long)rows * cols;
        if (totalLong > int.MaxValue)
            throw new ArgumentOutOfRangeException(nameof(rows), "Matrix element count exceeds Int32.MaxValue.");

        _rows = rows;
        _cols = cols;
        _data = GC.AllocateArray<float>((int)totalLong, pinned: true);
        _featureNames = featureNames;
    }

    /// <summary>
    /// Wraps an existing managed row-major float array without copying.
    /// </summary>
    public FeatureMatrix(float[] data, int rows, int cols, string[]? featureNames = null)
    {
        if (data == null) throw new ArgumentNullException(nameof(data));
        if (rows <= 0 || cols <= 0 || (long)rows * cols > data.Length)
            throw new ArgumentException("Data length does not match specified dimensions.");

        _rows = rows;
        _cols = cols;
        _data = data;
        _featureNames = featureNames;
    }

    /// <summary>
    /// Zero-copy initialization from an array of columnar memory slices (e.g. from Polaris Series).
    /// </summary>
    public FeatureMatrix(ReadOnlyMemory<float>[] columns, string[]? featureNames = null)
    {
        if (columns == null || columns.Length == 0)
            throw new ArgumentException("At least one column must be provided.", nameof(columns));

        _cols = columns.Length;
        _rows = columns[0].Length;
        if ((long)_rows * _cols > int.MaxValue)
            throw new ArgumentOutOfRangeException(nameof(columns), "Matrix element count exceeds Int32.MaxValue.");
        for (int c = 1; c < _cols; c++)
        {
            if (columns[c].Length != _rows)
                throw new ArgumentException($"Column at index {c} has length {columns[c].Length}, expected {_rows}.");
        }

        _columnarMemories = columns;
        _featureNames = featureNames;
    }

    /// <summary>
    /// Zero-copy initialization from an array of writable columnar memory slices.
    /// </summary>
    public FeatureMatrix(Memory<float>[] columns, string[]? featureNames = null)
    {
        if (columns == null || columns.Length == 0)
            throw new ArgumentException("At least one column must be provided.", nameof(columns));

        _cols = columns.Length;
        _rows = columns[0].Length;
        if ((long)_rows * _cols > int.MaxValue)
            throw new ArgumentOutOfRangeException(nameof(columns), "Matrix element count exceeds Int32.MaxValue.");
        var roColumns = new ReadOnlyMemory<float>[_cols];
        var rwColumns = new Memory<float>[_cols];
        for (int c = 0; c < _cols; c++)
        {
            if (columns[c].Length != _rows)
                throw new ArgumentException($"Column at index {c} has length {columns[c].Length}, expected {_rows}.");
            roColumns[c] = columns[c];
            rwColumns[c] = columns[c];
        }

        _columnarMemories = roColumns;
        _writableColumnarMemories = rwColumns;
        _featureNames = featureNames;
    }

    /// <summary>
    /// Wraps unmanaged row-major memory pointer directly without GC allocations.
    /// </summary>
    public unsafe FeatureMatrix(
        float* nativeData, 
        int rows, 
        int cols, 
        bool ownsMemory = false, 
        IDisposable? lifetimeOwner = null, 
        string[]? featureNames = null)
    {
        if (nativeData == null) throw new ArgumentNullException(nameof(nativeData));
        if (rows <= 0) throw new ArgumentOutOfRangeException(nameof(rows));
        if (cols <= 0) throw new ArgumentOutOfRangeException(nameof(cols));
        if ((long)rows * cols > int.MaxValue)
            throw new ArgumentOutOfRangeException(nameof(rows), "Matrix element count exceeds Int32.MaxValue.");

        _nativeData = nativeData;
        _rows = rows;
        _cols = cols;
        _ownsNative = ownsMemory;
        _lifetimeOwner = lifetimeOwner;
        _featureNames = featureNames;
    }

    /// <summary>
    /// Returns the contiguous column span in O(1) for columnar FeatureMatrix.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public ReadOnlySpan<float> GetColumn(int colIndex)
    {
        if ((uint)colIndex >= (uint)_cols)
            throw new ArgumentOutOfRangeException(nameof(colIndex));

        if (_columnarMemories != null)
        {
            return _columnarMemories[colIndex].Span;
        }

        throw new InvalidOperationException("FeatureMatrix is stored in row-major layout; use CopyColumn to extract non-contiguous column data.");
    }

    /// <summary>
    /// Returns a writable contiguous column span in O(1) for writable columnar FeatureMatrix instances.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Span<float> GetWritableColumn(int colIndex)
    {
        if ((uint)colIndex >= (uint)_cols)
            throw new ArgumentOutOfRangeException(nameof(colIndex));

        if (_writableColumnarMemories != null)
        {
            _data = null;
            return _writableColumnarMemories[colIndex].Span;
        }

        throw new InvalidOperationException("FeatureMatrix is not backed by writable columnar memory.");
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal Memory<float> GetWritableColumnMemory(int colIndex)
    {
        if ((uint)colIndex >= (uint)_cols)
            throw new ArgumentOutOfRangeException(nameof(colIndex));

        if (_writableColumnarMemories != null)
        {
            _data = null;
            return _writableColumnarMemories[colIndex];
        }

        throw new InvalidOperationException("FeatureMatrix is not backed by writable columnar memory.");
    }

    /// <summary>
    /// Returns the column memory slice for columnar FeatureMatrix.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public ReadOnlyMemory<float> GetColumnMemory(int colIndex)
    {
        if ((uint)colIndex >= (uint)_cols)
            throw new ArgumentOutOfRangeException(nameof(colIndex));

        if (_columnarMemories != null)
        {
            return _columnarMemories[colIndex];
        }

        throw new InvalidOperationException("FeatureMatrix is not stored in columnar layout.");
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public unsafe ReadOnlySpan<float> GetRow(int rowIndex)
    {
        ObjectDisposedException.ThrowIf(IsDisposed, this);
        if ((uint)rowIndex >= (uint)_rows)
            throw new ArgumentOutOfRangeException(nameof(rowIndex));

        if (_columnarMemories != null)
        {
            float[] row = new float[_cols];
            CopyRowTo(rowIndex, row);
            return row;
        }
        else if (_nativeData != null)
        {
            return new ReadOnlySpan<float>(_nativeData + (long)rowIndex * _cols, _cols);
        }
        else
        {
            return _data.AsSpan(checked((int)((long)rowIndex * _cols)), _cols);
        }
    }

    public unsafe void CopyRowTo(int rowIndex, Span<float> destination)
    {
        ObjectDisposedException.ThrowIf(IsDisposed, this);
        if ((uint)rowIndex >= (uint)_rows)
            throw new ArgumentOutOfRangeException(nameof(rowIndex));
        if (destination.Length < _cols)
            throw new ArgumentException($"Destination span length ({destination.Length}) must be at least {_cols}.", nameof(destination));

        if (_columnarMemories != null)
        {
            for (int c = 0; c < _cols; c++)
            {
                destination[c] = _columnarMemories[c].Span[rowIndex];
            }
        }
        else if (_nativeData != null)
        {
            new ReadOnlySpan<float>(_nativeData + (long)rowIndex * _cols, _cols).CopyTo(destination);
        }
        else
        {
            _data.AsSpan(checked((int)((long)rowIndex * _cols)), _cols).CopyTo(destination);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public unsafe Span<float> GetRowSpan(int rowIndex)
    {
        ObjectDisposedException.ThrowIf(IsDisposed, this);
        if ((uint)rowIndex >= (uint)_rows)
            throw new ArgumentOutOfRangeException(nameof(rowIndex));

        if (_columnarMemories != null)
        {
            throw new InvalidOperationException("Cannot acquire a mutable contiguous row span from a columnar FeatureMatrix; use GetWritableColumn or SetValue on writable columnar matrices.");
        }
        else if (_nativeData != null)
        {
            return new Span<float>(_nativeData + (long)rowIndex * _cols, _cols);
        }
        else
        {
            return _data.AsSpan(checked((int)((long)rowIndex * _cols)), _cols);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public unsafe float GetValue(int row, int col)
    {
        ObjectDisposedException.ThrowIf(IsDisposed, this);
        if ((uint)row >= (uint)_rows)
            throw new ArgumentOutOfRangeException(nameof(row));
        if ((uint)col >= (uint)_cols)
            throw new ArgumentOutOfRangeException(nameof(col));

        if (_columnarMemories != null)
        {
            return _columnarMemories[col].Span[row];
        }
        else if (_nativeData != null)
        {
            return _nativeData[(long)row * _cols + col];
        }
        else
        {
            return _data![checked((int)((long)row * _cols + col))];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public unsafe void SetValue(int row, int col, float value)
    {
        ObjectDisposedException.ThrowIf(IsDisposed, this);
        if ((uint)row >= (uint)_rows)
            throw new ArgumentOutOfRangeException(nameof(row));
        if ((uint)col >= (uint)_cols)
            throw new ArgumentOutOfRangeException(nameof(col));

        if (_writableColumnarMemories != null)
        {
            _data = null;
            _writableColumnarMemories[col].Span[row] = value;
        }
        else if (_columnarMemories != null)
        {
            throw new InvalidOperationException("FeatureMatrix is backed by read-only columnar memory.");
        }
        else if (_nativeData != null)
        {
            _nativeData[(long)row * _cols + col] = value;
        }
        else
        {
            _data![checked((int)((long)row * _cols + col))] = value;
        }
    }

    /// <summary>
    /// Extracts a single column into a destination buffer with zero heap allocation.
    /// </summary>
    public unsafe void CopyColumn(int colIndex, Span<float> destination)
    {
        ObjectDisposedException.ThrowIf(IsDisposed, this);
        if ((uint)colIndex >= (uint)_cols)
            throw new ArgumentOutOfRangeException(nameof(colIndex));
        if (destination.Length < _rows)
            throw new ArgumentException("Destination span is too small.", nameof(destination));

        if (_columnarMemories != null)
        {
            _columnarMemories[colIndex].Span.CopyTo(destination);
        }
        else if (_nativeData != null)
        {
            for (int r = 0; r < _rows; r++)
            {
                destination[r] = _nativeData[(long)r * _cols + colIndex];
            }
        }
        else
        {
            for (int r = 0; r < _rows; r++)
            {
                destination[r] = _data![checked((int)((long)r * _cols + colIndex))];
            }
        }
    }

    /// <summary>
    /// Returns the underlying managed array, or materializes one on-demand if backed by columnar/native memory.
    /// </summary>
    public unsafe float[] RawArray
    {
        get
        {
            if (_data != null) return _data;

            long total = (long)_rows * _cols;
            if (total > int.MaxValue)
                throw new InvalidOperationException("Matrix element count exceeds Int32.MaxValue.");

            var arr = GC.AllocateArray<float>((int)total, pinned: true);
            if (_columnarMemories != null)
            {
                for (int c = 0; c < _cols; c++)
                {
                    var colSpan = _columnarMemories[c].Span;
                    for (int r = 0; r < _rows; r++)
                    {
                        arr[(long)r * _cols + c] = colSpan[r];
                    }
                }
            }
            else if (_nativeData != null)
            {
                fixed (float* pArr = arr)
                {
                    long bytes = total * sizeof(float);
                    Buffer.MemoryCopy(_nativeData, pArr, bytes, bytes);
                }
            }

            _data = arr;
            return arr;
        }
    }

    public unsafe void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0)
        {
            if (_ownsNative && _nativeData != null)
            {
                NativeMemory.AlignedFree(_nativeData);
            }
            _lifetimeOwner?.Dispose();
        }
    }
}
