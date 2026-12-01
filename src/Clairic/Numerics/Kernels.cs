using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace Clairic.Numerics;

/// <summary>Element-wise and row-wise kernels, all in single precision with double accumulation where it matters.</summary>
public static class Kernels
{
    public static void AddInPlace(Span<float> destination, ReadOnlySpan<float> value)
    {
        if (value.Length != destination.Length) throw new ArgumentException("Length mismatch");
        int i = 0;
        if (Vector256.IsHardwareAccelerated)
        {
            for (; i + 8 <= destination.Length; i += 8)
            {
                (Vector256.Create(destination.Slice(i, 8)) + Vector256.Create(value.Slice(i, 8))).CopyTo(destination.Slice(i, 8));
            }
        }

        for (; i < destination.Length; i++) destination[i] += value[i];
    }

    /// <summary>destination += factor · value.</summary>
    public static void AddScaled(Span<float> destination, ReadOnlySpan<float> value, float factor)
    {
        if (value.Length != destination.Length) throw new ArgumentException("Length mismatch");
        int i = 0;
        if (Vector256.IsHardwareAccelerated)
        {
            var f = Vector256.Create(factor);
            for (; i + 8 <= destination.Length; i += 8)
            {
                Vector256.FusedMultiplyAdd(Vector256.Create(value.Slice(i, 8)), f, Vector256.Create(destination.Slice(i, 8))).CopyTo(destination.Slice(i, 8));
            }
        }

        for (; i < destination.Length; i++) destination[i] += factor * value[i];
    }

    public static void MultiplyInPlace(Span<float> destination, ReadOnlySpan<float> value)
    {
        if (value.Length != destination.Length) throw new ArgumentException("Length mismatch");
        for (int i = 0; i < destination.Length; i++) destination[i] *= value[i];
    }

    public static void Scale(Span<float> destination, float factor)
    {
        for (int i = 0; i < destination.Length; i++) destination[i] *= factor;
    }

    public static unsafe float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        if (a.Length != b.Length) throw new ArgumentException("Length mismatch");
        fixed (float* ap = a)
        fixed (float* bp = b)
        {
            return Gemm.Dot(ap, bp, a.Length);
        }
    }

    /// <summary>Mean of squares in double precision, as a reduction torch performs in float but with less drift.</summary>
    public static float MeanSquare(ReadOnlySpan<float> x)
    {
        double sum = 0;
        int i = 0;
        if (Vector256.IsHardwareAccelerated)
        {
            var acc = Vector256<double>.Zero;
            for (; i + 8 <= x.Length; i += 8)
            {
                var v           = Vector256.Create(x.Slice(i, 8));
                var (low, high) = Vector256.Widen(v);
                acc = Vector256.FusedMultiplyAdd(low, low, acc);
                acc = Vector256.FusedMultiplyAdd(high, high, acc);
            }

            sum = Vector256.Sum(acc);
        }

        for (; i < x.Length; i++) sum += (double)x[i] * x[i];
        return (float)(sum / x.Length);
    }

    /// <summary>
    /// RMSNorm over each row of width <paramref name="width"/>: <c>x / sqrt(mean(x²) + eps) · scale</c>, where scale is
    /// <c>1 + weight</c> when <paramref name="offsetOne"/> (Qwen3.5's zero-centred norm) and <c>weight</c> otherwise.
    /// </summary>
    public static void RmsNorm(ReadOnlySpan<float> x, Span<float> y, ReadOnlySpan<float> weight, int width, float eps, bool offsetOne)
    {
        var rows = x.Length / width;
        for (int r = 0; r < rows; r++)
        {
            var row = x.Slice(r * width, width);
            var dst = y.Slice(r * width, width);
            var inv = 1f / MathF.Sqrt(MeanSquare(row) + eps);
            for (int i = 0; i < width; i++) dst[i] = row[i] * inv * (offsetOne ? 1f + weight[i] : weight[i]);
        }
    }

    /// <summary>LayerNorm over each row: <c>(x − mean) / sqrt(var + eps) · weight + bias</c>.</summary>
    public static void LayerNorm(ReadOnlySpan<float> x, Span<float> y, ReadOnlySpan<float> weight, ReadOnlySpan<float> bias, int width, float eps)
    {
        var rows = x.Length / width;
        for (int r = 0; r < rows; r++)
        {
            var row = x.Slice(r * width, width);
            var dst = y.Slice(r * width, width);
            double mean = 0;
            for (int i = 0; i < width; i++) mean += row[i];
            mean /= width;
            double variance = 0;
            for (int i = 0; i < width; i++)
            {
                var d = row[i] - mean;
                variance += d * d;
            }

            variance /= width;
            var inv = 1.0 / Math.Sqrt(variance + eps);
            for (int i = 0; i < width; i++) dst[i] = (float)((row[i] - mean) * inv) * weight[i] + bias[i];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Sigmoid(float x) => 1f / (1f + MathF.Exp(-x));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Silu(float x) => x / (1f + MathF.Exp(-x));

    /// <summary>torch.nn.functional.softplus with its default threshold of 20.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Softplus(float x) => x > 20f ? x : MathF.Log(1f + MathF.Exp(x));

    /// <summary>GELU with the tanh approximation (gelu_pytorch_tanh).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float GeluTanh(float x)
    {
        const float c = 0.7978845608028654f;
        return 0.5f * x * (1f + MathF.Tanh(c * (x + 0.044715f * x * x * x)));
    }

    /// <summary>Exact GELU: <c>x · Φ(x)</c>.</summary>
    public static float Gelu(float x) => (float)(0.5 * x * (1.0 + Erf(x / Math.Sqrt(2.0))));

    public static void SiluInPlace(Span<float> x)
    {
        for (int i = 0; i < x.Length; i++) x[i] = Silu(x[i]);
    }

    public static void GeluTanhInPlace(Span<float> x)
    {
        for (int i = 0; i < x.Length; i++) x[i] = GeluTanh(x[i]);
    }

    public static void GeluInPlace(Span<float> x)
    {
        for (int i = 0; i < x.Length; i++) x[i] = Gelu(x[i]);
    }

    /// <summary>In-place softmax of one row, accumulated in double.</summary>
    public static void Softmax(Span<float> x)
    {
        var max = float.NegativeInfinity;
        foreach (var v in x) max = MathF.Max(max, v);
        if (float.IsNegativeInfinity(max))
        {
            x.Clear();
            return;
        }

        double sum = 0;
        for (int i = 0; i < x.Length; i++)
        {
            var e = MathF.Exp(x[i] - max);
            x[i] = e;
            sum += e;
        }

        var inv = (float)(1.0 / sum);
        for (int i = 0; i < x.Length; i++) x[i] *= inv;
    }

    /// <summary>log(sum(exp(x))) computed stably in double.</summary>
    public static double LogSumExp(ReadOnlySpan<float> x)
    {
        var max = float.NegativeInfinity;
        foreach (var v in x) max = MathF.Max(max, v);
        if (float.IsNegativeInfinity(max)) return double.NegativeInfinity;
        double sum = 0;
        foreach (var v in x) sum += Math.Exp(v - max);
        return max + Math.Log(sum);
    }

    public static int ArgMax(ReadOnlySpan<float> x)
    {
        int best = 0;
        for (int i = 1; i < x.Length; i++)
        {
            if (x[i] > x[best]) best = i;
        }

        return best;
    }

    /// <summary>The error function, accurate to about 1e-15 in double precision.</summary>
    public static double Erf(double x)
    {
        if (double.IsNaN(x)) return double.NaN;
        var a = Math.Abs(x);
        double result;
        if (a < 2.5)
        {
            // Maclaurin series: 2/√π · Σ (−1)ⁿ x^(2n+1) / (n! (2n+1)).
            double term = a, sum = a, square = a * a;
            for (int n = 1; n < 100; n++)
            {
                term *= -square / n;
                var add = term / (2 * n + 1);
                sum += add;
                if (Math.Abs(add) < 1e-17 * Math.Abs(sum)) break;
            }

            result = sum * 1.1283791670955126;
        }
        else
        {
            result = 1.0 - Erfc(a);
        }

        return x < 0 ? -result : result;
    }

    /// <summary>Complementary error function for x ≥ 2.5 by Lentz's continued fraction.</summary>
    private static double Erfc(double x)
    {
        // erfc(x) = exp(−x²)/√π · 1/(x + 1/2/(x + 1/(x + 3/2/(x + 2/(x + ...)))))
        const double tiny = 1e-300;
        double f = x, c = x, d = 0;
        for (int n = 1; n < 300; n++)
        {
            var an = n * 0.5;
            d = x + an * d;
            if (Math.Abs(d) < tiny) d = tiny;
            c = x + an / c;
            if (Math.Abs(c) < tiny) c = tiny;
            d = 1.0 / d;
            var delta = c * d;
            f *= delta;
            if (Math.Abs(delta - 1.0) < 1e-16) break;
        }

        return Math.Exp(-x * x) / (f * 1.7724538509055159);
    }
}
