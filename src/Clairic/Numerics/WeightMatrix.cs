using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Clairic.Numerics;

/// <summary>How a weight matrix is stored.</summary>
public enum WeightFormat
{
    /// <summary>32-bit floats.</summary>
    F32,
    /// <summary>bfloat16, the format the checkpoint ships in.</summary>
    BF16,
    /// <summary>Blocks of 32 signed bytes with one fp16 scale (34 bytes / 32 weights, ggml Q8_0 layout).</summary>
    Q8_0,
    /// <summary>Blocks of 32 four-bit values with one fp16 scale (18 bytes / 32 weights, ggml Q4_0 layout).</summary>
    Q4_0,
}

/// <summary>
/// A linear-layer weight <c>W[Rows, Cols]</c> (one row per output feature) in any <see cref="WeightFormat"/>.
/// <see cref="MatMul"/> computes <c>Y = X · Wᵀ (+ bias)</c>. Rows are dequantized into f32 tiles for prompt-sized
/// inputs and dotted directly against the stored format for single tokens.
/// </summary>
public abstract unsafe class WeightMatrix
{
    private const int GemvThreshold = 3;
    private const int RowBlock      = 256;

    protected WeightMatrix(int rows, int cols)
    {
        Rows = rows;
        Cols = cols;
    }

    public int Rows { get; }
    public int Cols { get; }

    public abstract WeightFormat Format { get; }

    /// <summary>Bytes the stored weights occupy.</summary>
    public abstract long ByteSize { get; }

    /// <summary>Writes rows [first, first + count) as floats into <paramref name="destination"/> (row stride Cols).</summary>
    public abstract void Dequantize(int first, int count, float* destination);

    /// <summary>Dot product of row <paramref name="row"/> with a Cols-long vector.</summary>
    public abstract float DotRow(int row, float* x);

    public void GetRow(int row, Span<float> destination)
    {
        if (destination.Length < Cols) throw new ArgumentException("Destination is too small", nameof(destination));
        fixed (float* d = destination) Dequantize(row, 1, d);
    }

    public float[] ToFloatArray()
    {
        var result = new float[(long)Rows * Cols];
        fixed (float* d = result) Dequantize(0, Rows, d);
        return result;
    }

    /// <summary>Y[m, Rows] = X[m, Cols] · Wᵀ + bias.</summary>
    public void MatMul(ReadOnlySpan<float> x, int m, Span<float> y, ReadOnlySpan<float> bias = default)
    {
        if (x.Length < (long)m * Cols) throw new ArgumentException($"X needs {m}×{Cols} values", nameof(x));
        if (y.Length < (long)m * Rows) throw new ArgumentException($"Y needs {m}×{Rows} values", nameof(y));
        if (!bias.IsEmpty && bias.Length != Rows) throw new ArgumentException("Bias length must equal Rows", nameof(bias));
        if (m == 0) return;

        fixed (float* xp = x)
        fixed (float* yp = y)
        fixed (float* bp = bias)
        {
            if (m <= GemvThreshold) Gemv(xp, m, yp);
            else Gemm(xp, m, yp);

            if (bp != null)
            {
                for (int i = 0; i < m; i++) Kernels.AddInPlace(new Span<float>(yp + (long)i * Rows, Rows), new ReadOnlySpan<float>(bp, Rows));
            }
        }
    }

    private void Gemv(float* x, int m, float* y)
    {
        var rows   = Rows;
        var cols   = Cols;
        var chunk  = Math.Max(16, rows / (Environment.ProcessorCount * 8));
        var chunks = (rows + chunk - 1) / chunk;
        var self   = this;
        ParallelFor.Run(chunks, c =>
        {
            var end = Math.Min(rows, (c + 1) * chunk);
            for (int r = c * chunk; r < end; r++)
            {
                for (int i = 0; i < m; i++) y[(long)i * rows + r] = self.DotRow(r, x + (long)i * cols);
            }
        });
    }

    private void Gemm(float* x, int m, float* y)
    {
        var rows  = Rows;
        var cols  = Cols;
        var tiles = (rows + Numerics.Gemm.TileRows - 1) / Numerics.Gemm.TileRows;
        var self  = this;
        for (int first = 0; first < m; first += RowBlock)
        {
            var count = Math.Min(RowBlock, m - first);
            var xb    = x + (long)first * cols;
            var yb    = y + (long)first * rows;
            ParallelFor.Run(tiles, t =>
            {
                var r0     = t * Numerics.Gemm.TileRows;
                var n      = Math.Min(Numerics.Gemm.TileRows, rows - r0);
                var buffer = TileBuffer.Get(Numerics.Gemm.TileRows * cols);
                fixed (float* w = buffer)
                {
                    self.Dequantize(r0, n, w);
                    Numerics.Gemm.Multiply(xb, count, w, n, cols, yb + r0, rows);
                }
            });
        }
    }

    private static class TileBuffer
    {
        [ThreadStatic] private static float[]? _buffer;

        public static float[] Get(int length)
        {
            if (_buffer is null || _buffer.Length < length) _buffer = GC.AllocateUninitializedArray<float>(length, pinned: true);
            return _buffer;
        }
    }
}

/// <summary>f32 weights, owned or pointing into a memory-mapped file.</summary>
public sealed unsafe class F32Matrix : WeightMatrix
{
    private readonly float*  _data;
    private readonly float[]? _owned;
    private readonly GCHandle _handle;

    public F32Matrix(float* data, int rows, int cols) : base(rows, cols) => _data = data;

    public F32Matrix(float[] data, int rows, int cols) : base(rows, cols)
    {
        if (data.Length < (long)rows * cols) throw new ArgumentException("Too few values", nameof(data));
        _owned  = data;
        _handle = GCHandle.Alloc(data, GCHandleType.Pinned);
        _data   = (float*)_handle.AddrOfPinnedObject();
    }

    public override WeightFormat Format   => WeightFormat.F32;
    public override long         ByteSize => 4L * Rows * Cols;
    public float*                Data     => _data;

    public override void Dequantize(int first, int count, float* destination)
        => Buffer.MemoryCopy(_data + (long)first * Cols, destination, 4L * count * Cols, 4L * count * Cols);

    public override float DotRow(int row, float* x) => Numerics.Gemm.Dot(_data + (long)row * Cols, x, Cols);
}

/// <summary>bfloat16 weights, normally read in place from the checkpoint.</summary>
public sealed unsafe class BF16Matrix : WeightMatrix
{
    private readonly ushort* _data;

    public BF16Matrix(ushort* data, int rows, int cols) : base(rows, cols) => _data = data;

    public override WeightFormat Format   => WeightFormat.BF16;
    public override long         ByteSize => 2L * Rows * Cols;
    public ushort*               Data     => _data;

    public override void Dequantize(int first, int count, float* destination)
        => BFloat16.ToSingle(_data + (long)first * Cols, destination, count * Cols);

    public override float DotRow(int row, float* x)
    {
        var w   = _data + (long)row * Cols;
        var k   = Cols;
        int p   = 0;
        float s = 0;
        if (Vector256.IsHardwareAccelerated)
        {
            var acc0 = Vector256<float>.Zero;
            var acc1 = Vector256<float>.Zero;
            for (; p + 16 <= k; p += 16)
            {
                var (low, high) = Vector256.Widen(Vector256.Load(w + p));
                acc0 = Vector256.FusedMultiplyAdd((low << 16).AsSingle(), Vector256.Load(x + p), acc0);
                acc1 = Vector256.FusedMultiplyAdd((high << 16).AsSingle(), Vector256.Load(x + p + 8), acc1);
            }

            s = Vector256.Sum(acc0 + acc1);
        }

        for (; p < k; p++) s += BFloat16.ToSingle(w[p]) * x[p];
        return s;
    }
}
