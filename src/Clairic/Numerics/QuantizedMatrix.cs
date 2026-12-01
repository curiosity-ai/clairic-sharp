using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Clairic.Numerics;

/// <summary>
/// Block-quantized weights in the ggml <c>Q8_0</c> / <c>Q4_0</c> layouts: each row is split into blocks of 32
/// weights, each block stores one fp16 scale <c>d</c> followed by the quantized values.
/// <list type="bullet">
/// <item><c>Q8_0</c>: 32 signed bytes, <c>w = d · q</c>, <c>d = max|w| / 127</c>.</item>
/// <item><c>Q4_0</c>: 16 bytes; byte <c>i</c> holds value <c>i</c> in its low nibble and value <c>i + 16</c> in its
/// high nibble, <c>w = d · (q − 8)</c>; <c>d</c> is fitted to minimize the block's squared error.</item>
/// </list>
/// A row whose length is not a multiple of 32 is padded with zeros to a whole block.
/// </summary>
public sealed unsafe class QuantizedMatrix : WeightMatrix
{
    public const int BlockSize = 32;

    private readonly byte*   _data;
    private readonly byte[]? _owned;
    private readonly GCHandle _handle;

    public QuantizedMatrix(WeightFormat format, byte* data, int rows, int cols) : base(rows, cols)
    {
        if (format is not (WeightFormat.Q8_0 or WeightFormat.Q4_0)) throw new ArgumentOutOfRangeException(nameof(format));
        Format = format;
        _data  = data;
    }

    public QuantizedMatrix(WeightFormat format, byte[] data, int rows, int cols) : base(rows, cols)
    {
        if (format is not (WeightFormat.Q8_0 or WeightFormat.Q4_0)) throw new ArgumentOutOfRangeException(nameof(format));
        if (data.Length < RowBytes(format, cols) * rows) throw new ArgumentException("Too few bytes", nameof(data));
        Format  = format;
        _owned  = data;
        _handle = GCHandle.Alloc(data, GCHandleType.Pinned);
        _data   = (byte*)_handle.AddrOfPinnedObject();
    }

    public override WeightFormat Format   { get; }
    public override long         ByteSize => RowBytes(Format, Cols) * Rows;
    public byte*                 Data     => _data;

    public static int BlockBytes(WeightFormat format) => format switch
    {
        WeightFormat.Q8_0 => 2 + BlockSize,
        WeightFormat.Q4_0 => 2 + BlockSize / 2,
        _                 => throw new ArgumentOutOfRangeException(nameof(format)),
    };

    public static long RowBytes(WeightFormat format, int cols) => (long)BlocksPerRow(cols) * BlockBytes(format);

    public static int BlocksPerRow(int cols) => (cols + BlockSize - 1) / BlockSize;

    /// <summary>Quantizes f32 rows into a new byte buffer.</summary>
    public static byte[] Quantize(WeightFormat format, ReadOnlySpan<float> weights, int rows, int cols)
    {
        var rowBytes = RowBytes(format, cols);
        var result   = new byte[rowBytes * rows];
        fixed (float* w = weights)
        fixed (byte* d = result)
        {
            var wp = w;
            var dp = d;
            ParallelFor.Run(rows, r => QuantizeRow(format, wp + (long)r * cols, cols, dp + r * rowBytes));
        }

        return result;
    }

    public static void QuantizeRow(WeightFormat format, float* row, int cols, byte* destination)
    {
        Span<float> block = stackalloc float[BlockSize];
        var blocks = BlocksPerRow(cols);
        var size   = BlockBytes(format);
        for (int b = 0; b < blocks; b++)
        {
            block.Clear();
            var start = b * BlockSize;
            var count = Math.Min(BlockSize, cols - start);
            new ReadOnlySpan<float>(row + start, count).CopyTo(block);
            var output = destination + (long)b * size;
            if (format == WeightFormat.Q8_0) QuantizeQ8(block, output);
            else QuantizeQ4(block, output);
        }
    }

    private static void QuantizeQ8(ReadOnlySpan<float> block, byte* output)
    {
        float amax = 0;
        foreach (var v in block) amax = MathF.Max(amax, MathF.Abs(v));
        var d   = amax / 127f;
        var id  = d != 0 ? 1f / d : 0f;
        var hd  = (Half)d;
        *(Half*)output = hd;
        var q   = (sbyte*)(output + 2);
        for (int i = 0; i < BlockSize; i++) q[i] = (sbyte)Math.Clamp((int)MathF.Round(block[i] * id), -127, 127);
    }

    /// <summary>
    /// 4-bit block quantization with a least-squares scale: the naive <c>d = −max/8</c> is one of 19 candidate
    /// reciprocal scales around it (ggml's <c>make_qx_quants</c> search); for each the levels are rounded and the
    /// scale refit as Σxq/Σq², and the candidate with the smallest squared error is kept.
    /// </summary>
    private static void QuantizeQ4(ReadOnlySpan<float> block, byte* output)
    {
        float amax = 0, max = 0;
        foreach (var v in block)
        {
            if (MathF.Abs(v) > amax)
            {
                amax = MathF.Abs(v);
                max  = v;
            }
        }

        Span<int> levels = stackalloc int[BlockSize];
        Span<int> best   = stackalloc int[BlockSize];
        float bestScale  = 0;
        if (amax > 0)
        {
            var bestError = double.PositiveInfinity;
            for (int step = -9; step <= 9; step++)
            {
                var inverse = -(8f + 0.1f * step) / max;
                double xq = 0, qq = 0;
                for (int i = 0; i < BlockSize; i++)
                {
                    levels[i] = Math.Clamp((int)MathF.Round(block[i] * inverse), -8, 7);
                    xq += block[i] * levels[i];
                    qq += levels[i] * levels[i];
                }

                if (qq == 0) continue;
                var scale = (float)(float)(Half)(xq / qq);
                double error = 0;
                for (int i = 0; i < BlockSize; i++)
                {
                    var diff = block[i] - scale * levels[i];
                    error += diff * diff;
                }

                if (error < bestError)
                {
                    bestError = error;
                    bestScale = scale;
                    levels.CopyTo(best);
                }
            }
        }

        *(Half*)output = (Half)bestScale;
        var q = output + 2;
        for (int i = 0; i < BlockSize / 2; i++) q[i] = (byte)((best[i] + 8) | ((best[i + 16] + 8) << 4));
    }

    public override void Dequantize(int first, int count, float* destination)
    {
        var rowBytes = RowBytes(Format, Cols);
        var size     = BlockBytes(Format);
        var blocks   = BlocksPerRow(Cols);
        float* scratch = stackalloc float[BlockSize];
        for (int r = 0; r < count; r++)
        {
            var row = _data + (first + r) * rowBytes;
            var dst = destination + (long)r * Cols;
            for (int b = 0; b < blocks; b++)
            {
                var block = row + (long)b * size;
                var start = b * BlockSize;
                var n     = Math.Min(BlockSize, Cols - start);
                var target = n == BlockSize ? dst + start : scratch;
                if (Format == WeightFormat.Q8_0) DequantizeQ8(block, target);
                else DequantizeQ4(block, target);
                if (n != BlockSize) Buffer.MemoryCopy(scratch, dst + start, 4L * n, 4L * n);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void DequantizeQ8(byte* block, float* destination)
    {
        var d = (float)*(Half*)block;
        var q = (sbyte*)(block + 2);
        if (Avx2.IsSupported)
        {
            var scale = Vector256.Create(d);
            for (int i = 0; i < BlockSize; i += 8)
            {
                var wide = Avx2.ConvertToVector256Int32(q + i);
                Vector256.Store(Vector256.ConvertToSingle(wide) * scale, destination + i);
            }

            return;
        }

        for (int i = 0; i < BlockSize; i++) destination[i] = d * q[i];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void DequantizeQ4(byte* block, float* destination)
    {
        var d = (float)*(Half*)block;
        var q = block + 2;
        if (Avx2.IsSupported)
        {
            var mask  = Vector128.Create((byte)0x0F);
            var eight = Vector128.Create((sbyte)8);
            var raw   = Vector128.Load(q);
            var low   = (raw & mask).AsSByte() - eight;
            var high  = (Vector128.ShiftRightLogical(raw, 4) & mask).AsSByte() - eight;
            var scale = Vector256.Create(d);
            Vector256.Store(Vector256.ConvertToSingle(Avx2.ConvertToVector256Int32(low)) * scale, destination);
            Vector256.Store(Vector256.ConvertToSingle(Avx2.ConvertToVector256Int32(Sse2.ShiftRightLogical128BitLane(low, 8))) * scale, destination + 8);
            Vector256.Store(Vector256.ConvertToSingle(Avx2.ConvertToVector256Int32(high)) * scale, destination + 16);
            Vector256.Store(Vector256.ConvertToSingle(Avx2.ConvertToVector256Int32(Sse2.ShiftRightLogical128BitLane(high, 8))) * scale, destination + 24);
            return;
        }

        for (int i = 0; i < BlockSize / 2; i++)
        {
            destination[i]      = d * ((q[i] & 0x0F) - 8);
            destination[i + 16] = d * ((q[i] >> 4) - 8);
        }
    }

    public override float DotRow(int row, float* x)
    {
        var rowBytes = RowBytes(Format, Cols);
        var data     = _data + row * rowBytes;
        var blocks   = BlocksPerRow(Cols);
        var full     = Cols / BlockSize;
        float sum    = 0;

        if (Format == WeightFormat.Q8_0)
        {
            if (Avx2.IsSupported)
            {
                var acc = Vector256<float>.Zero;
                for (int b = 0; b < full; b++)
                {
                    var block = data + b * (2 + BlockSize);
                    var q     = (sbyte*)(block + 2);
                    var xp    = x + b * BlockSize;
                    var part  = Vector256.ConvertToSingle(Avx2.ConvertToVector256Int32(q)) * Vector256.Load(xp);
                    part      = Vector256.FusedMultiplyAdd(Vector256.ConvertToSingle(Avx2.ConvertToVector256Int32(q + 8)), Vector256.Load(xp + 8), part);
                    part      = Vector256.FusedMultiplyAdd(Vector256.ConvertToSingle(Avx2.ConvertToVector256Int32(q + 16)), Vector256.Load(xp + 16), part);
                    part      = Vector256.FusedMultiplyAdd(Vector256.ConvertToSingle(Avx2.ConvertToVector256Int32(q + 24)), Vector256.Load(xp + 24), part);
                    acc       = Vector256.FusedMultiplyAdd(part, Vector256.Create((float)*(Half*)block), acc);
                }

                sum = Vector256.Sum(acc);
            }
            else
            {
                for (int b = 0; b < full; b++)
                {
                    var block = data + b * (2 + BlockSize);
                    var q     = (sbyte*)(block + 2);
                    float s   = 0;
                    for (int i = 0; i < BlockSize; i++) s += q[i] * x[b * BlockSize + i];
                    sum += s * (float)*(Half*)block;
                }
            }
        }
        else
        {
            if (Avx2.IsSupported)
            {
                var acc   = Vector256<float>.Zero;
                var mask  = Vector128.Create((byte)0x0F);
                var eight = Vector128.Create((sbyte)8);
                for (int b = 0; b < full; b++)
                {
                    var block = data + b * (2 + BlockSize / 2);
                    var raw   = Vector128.Load(block + 2);
                    var low   = (raw & mask).AsSByte() - eight;
                    var high  = (Vector128.ShiftRightLogical(raw, 4) & mask).AsSByte() - eight;
                    var xp    = x + b * BlockSize;
                    var lw    = Avx2.ConvertToVector256Int32(low);
                    var lw2   = Avx2.ConvertToVector256Int32(Sse2.ShiftRightLogical128BitLane(low, 8));
                    var hw    = Avx2.ConvertToVector256Int32(high);
                    var hw2   = Avx2.ConvertToVector256Int32(Sse2.ShiftRightLogical128BitLane(high, 8));
                    var part  = Vector256.ConvertToSingle(lw) * Vector256.Load(xp);
                    part      = Vector256.FusedMultiplyAdd(Vector256.ConvertToSingle(lw2), Vector256.Load(xp + 8), part);
                    part      = Vector256.FusedMultiplyAdd(Vector256.ConvertToSingle(hw), Vector256.Load(xp + 16), part);
                    part      = Vector256.FusedMultiplyAdd(Vector256.ConvertToSingle(hw2), Vector256.Load(xp + 24), part);
                    acc       = Vector256.FusedMultiplyAdd(part, Vector256.Create((float)*(Half*)block), acc);
                }

                sum = Vector256.Sum(acc);
            }
            else
            {
                for (int b = 0; b < full; b++)
                {
                    var block = data + b * (2 + BlockSize / 2);
                    var q     = block + 2;
                    float s   = 0;
                    for (int i = 0; i < BlockSize / 2; i++)
                    {
                        s += ((q[i] & 0x0F) - 8) * x[b * BlockSize + i];
                        s += ((q[i] >> 4) - 8) * x[b * BlockSize + i + 16];
                    }

                    sum += s * (float)*(Half*)block;
                }
            }
        }

        if (full != blocks)
        {
            float* tail = stackalloc float[BlockSize];
            var block   = data + (long)full * BlockBytes(Format);
            if (Format == WeightFormat.Q8_0) DequantizeQ8(block, tail);
            else DequantizeQ4(block, tail);
            for (int i = full * BlockSize; i < Cols; i++) sum += tail[i - full * BlockSize] * x[i];
        }

        return sum;
    }
}
