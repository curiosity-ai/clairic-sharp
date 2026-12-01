using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace Clairic.Numerics;

/// <summary>bfloat16 helpers: the upper 16 bits of an IEEE float.</summary>
public static class BFloat16
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float ToSingle(ushort value) => BitConverter.Int32BitsToSingle(value << 16);

    /// <summary>Round-to-nearest-even conversion, as torch does.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static ushort FromSingle(float value)
    {
        var bits = (uint)BitConverter.SingleToInt32Bits(value);
        if (float.IsNaN(value)) return (ushort)((bits >> 16) | 0x40);
        var rounding = 0x7FFF + ((bits >> 16) & 1);
        return (ushort)((bits + rounding) >> 16);
    }

    public static float Round(float value) => ToSingle(FromSingle(value));

    public static unsafe void ToSingle(ReadOnlySpan<ushort> source, Span<float> destination)
    {
        if (destination.Length < source.Length) throw new ArgumentException("Destination is too small", nameof(destination));

        fixed (ushort* s = source)
        fixed (float* d = destination)
        {
            ToSingle(s, d, source.Length);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe void ToSingle(ushort* source, float* destination, int count)
    {
        int i = 0;
        if (Vector256.IsHardwareAccelerated)
        {
            for (; i + 16 <= count; i += 16)
            {
                var raw          = Vector256.Load(source + i);
                var (low, high)  = Vector256.Widen(raw);
                Vector256.Store((low << 16).AsSingle(), destination + i);
                Vector256.Store((high << 16).AsSingle(), destination + i + 8);
            }
        }

        for (; i < count; i++) destination[i] = BitConverter.Int32BitsToSingle(source[i] << 16);
    }
}
