using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace Clairic.Numerics;

/// <summary>
/// Single-precision kernels for <c>Y[m, n] = X[m, k] · W[n, k]ᵀ</c>, the shape of every linear layer
/// (one weight row per output feature). The micro-kernel computes a 4×4 block of outputs per pass over k.
/// </summary>
internal static unsafe class Gemm
{
    public const int TileRows = 16;

    /// <summary>Y block for X rows [0, m) against W rows [0, n) where W is an f32 tile; Y has row stride ldy.</summary>
    public static void Multiply(float* x, int m, float* w, int n, int k, float* y, int ldy)
        => MultiplyStrided(x, m, k, w, n, k, k, y, ldy);

    /// <summary>Y[i, j] = Σ_p X[i·ldx + p] · W[j·ldw + p] for p &lt; k.</summary>
    public static void MultiplyStrided(float* x, int m, int ldx, float* w, int n, int ldw, int k, float* y, int ldy)
    {
        int i = 0;
        for (; i + 4 <= m; i += 4)
        {
            int j = 0;
            for (; j + 4 <= n; j += 4) Kernel4x4(x + (long)i * ldx, ldx, w + (long)j * ldw, ldw, k, y + (long)i * ldy + j, ldy);
            for (; j < n; j++)
            {
                for (int r = 0; r < 4; r++) y[(long)(i + r) * ldy + j] = Dot(x + (long)(i + r) * ldx, w + (long)j * ldw, k);
            }
        }

        for (; i < m; i++)
        {
            for (int j = 0; j < n; j++) y[(long)i * ldy + j] = Dot(x + (long)i * ldx, w + (long)j * ldw, k);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Dot(float* a, float* b, int k)
    {
        int p = 0;
        float sum = 0;
        if (Vector256.IsHardwareAccelerated && k >= 8)
        {
            var acc0 = Vector256<float>.Zero;
            var acc1 = Vector256<float>.Zero;
            for (; p + 16 <= k; p += 16)
            {
                acc0 = Vector256.FusedMultiplyAdd(Vector256.Load(a + p), Vector256.Load(b + p), acc0);
                acc1 = Vector256.FusedMultiplyAdd(Vector256.Load(a + p + 8), Vector256.Load(b + p + 8), acc1);
            }

            for (; p + 8 <= k; p += 8) acc0 = Vector256.FusedMultiplyAdd(Vector256.Load(a + p), Vector256.Load(b + p), acc0);
            sum = Vector256.Sum(acc0 + acc1);
        }

        for (; p < k; p++) sum += a[p] * b[p];
        return sum;
    }

    private static void Kernel4x4(float* x, int ldx, float* w, int ldw, int k, float* y, int ldy)
    {
        var x0 = x;
        var x1 = x + ldx;
        var x2 = x + 2L * ldx;
        var x3 = x + 3L * ldx;
        var w0 = w;
        var w1 = w + ldw;
        var w2 = w + 2L * ldw;
        var w3 = w + 3L * ldw;

        int p = 0;
        float s00 = 0, s01 = 0, s02 = 0, s03 = 0, s10 = 0, s11 = 0, s12 = 0, s13 = 0;
        float s20 = 0, s21 = 0, s22 = 0, s23 = 0, s30 = 0, s31 = 0, s32 = 0, s33 = 0;

        if (Vector512.IsHardwareAccelerated)
        {
            Vector512<float> a00 = default, a01 = default, a02 = default, a03 = default;
            Vector512<float> a10 = default, a11 = default, a12 = default, a13 = default;
            Vector512<float> a20 = default, a21 = default, a22 = default, a23 = default;
            Vector512<float> a30 = default, a31 = default, a32 = default, a33 = default;
            for (; p + 16 <= k; p += 16)
            {
                var b0 = Vector512.Load(w0 + p);
                var b1 = Vector512.Load(w1 + p);
                var b2 = Vector512.Load(w2 + p);
                var b3 = Vector512.Load(w3 + p);
                var v  = Vector512.Load(x0 + p);
                a00 = Vector512.FusedMultiplyAdd(v, b0, a00); a01 = Vector512.FusedMultiplyAdd(v, b1, a01);
                a02 = Vector512.FusedMultiplyAdd(v, b2, a02); a03 = Vector512.FusedMultiplyAdd(v, b3, a03);
                v   = Vector512.Load(x1 + p);
                a10 = Vector512.FusedMultiplyAdd(v, b0, a10); a11 = Vector512.FusedMultiplyAdd(v, b1, a11);
                a12 = Vector512.FusedMultiplyAdd(v, b2, a12); a13 = Vector512.FusedMultiplyAdd(v, b3, a13);
                v   = Vector512.Load(x2 + p);
                a20 = Vector512.FusedMultiplyAdd(v, b0, a20); a21 = Vector512.FusedMultiplyAdd(v, b1, a21);
                a22 = Vector512.FusedMultiplyAdd(v, b2, a22); a23 = Vector512.FusedMultiplyAdd(v, b3, a23);
                v   = Vector512.Load(x3 + p);
                a30 = Vector512.FusedMultiplyAdd(v, b0, a30); a31 = Vector512.FusedMultiplyAdd(v, b1, a31);
                a32 = Vector512.FusedMultiplyAdd(v, b2, a32); a33 = Vector512.FusedMultiplyAdd(v, b3, a33);
            }

            s00 = Vector512.Sum(a00); s01 = Vector512.Sum(a01); s02 = Vector512.Sum(a02); s03 = Vector512.Sum(a03);
            s10 = Vector512.Sum(a10); s11 = Vector512.Sum(a11); s12 = Vector512.Sum(a12); s13 = Vector512.Sum(a13);
            s20 = Vector512.Sum(a20); s21 = Vector512.Sum(a21); s22 = Vector512.Sum(a22); s23 = Vector512.Sum(a23);
            s30 = Vector512.Sum(a30); s31 = Vector512.Sum(a31); s32 = Vector512.Sum(a32); s33 = Vector512.Sum(a33);
        }
        else if (Vector256.IsHardwareAccelerated)
        {
            Vector256<float> a00 = default, a01 = default, a02 = default, a03 = default;
            Vector256<float> a10 = default, a11 = default, a12 = default, a13 = default;
            Vector256<float> a20 = default, a21 = default, a22 = default, a23 = default;
            Vector256<float> a30 = default, a31 = default, a32 = default, a33 = default;
            for (; p + 8 <= k; p += 8)
            {
                var b0 = Vector256.Load(w0 + p);
                var b1 = Vector256.Load(w1 + p);
                var b2 = Vector256.Load(w2 + p);
                var b3 = Vector256.Load(w3 + p);
                var v  = Vector256.Load(x0 + p);
                a00 = Vector256.FusedMultiplyAdd(v, b0, a00); a01 = Vector256.FusedMultiplyAdd(v, b1, a01);
                a02 = Vector256.FusedMultiplyAdd(v, b2, a02); a03 = Vector256.FusedMultiplyAdd(v, b3, a03);
                v   = Vector256.Load(x1 + p);
                a10 = Vector256.FusedMultiplyAdd(v, b0, a10); a11 = Vector256.FusedMultiplyAdd(v, b1, a11);
                a12 = Vector256.FusedMultiplyAdd(v, b2, a12); a13 = Vector256.FusedMultiplyAdd(v, b3, a13);
                v   = Vector256.Load(x2 + p);
                a20 = Vector256.FusedMultiplyAdd(v, b0, a20); a21 = Vector256.FusedMultiplyAdd(v, b1, a21);
                a22 = Vector256.FusedMultiplyAdd(v, b2, a22); a23 = Vector256.FusedMultiplyAdd(v, b3, a23);
                v   = Vector256.Load(x3 + p);
                a30 = Vector256.FusedMultiplyAdd(v, b0, a30); a31 = Vector256.FusedMultiplyAdd(v, b1, a31);
                a32 = Vector256.FusedMultiplyAdd(v, b2, a32); a33 = Vector256.FusedMultiplyAdd(v, b3, a33);
            }

            s00 = Vector256.Sum(a00); s01 = Vector256.Sum(a01); s02 = Vector256.Sum(a02); s03 = Vector256.Sum(a03);
            s10 = Vector256.Sum(a10); s11 = Vector256.Sum(a11); s12 = Vector256.Sum(a12); s13 = Vector256.Sum(a13);
            s20 = Vector256.Sum(a20); s21 = Vector256.Sum(a21); s22 = Vector256.Sum(a22); s23 = Vector256.Sum(a23);
            s30 = Vector256.Sum(a30); s31 = Vector256.Sum(a31); s32 = Vector256.Sum(a32); s33 = Vector256.Sum(a33);
        }

        for (; p < k; p++)
        {
            float c0 = w0[p], c1 = w1[p], c2 = w2[p], c3 = w3[p];
            s00 += x0[p] * c0; s01 += x0[p] * c1; s02 += x0[p] * c2; s03 += x0[p] * c3;
            s10 += x1[p] * c0; s11 += x1[p] * c1; s12 += x1[p] * c2; s13 += x1[p] * c3;
            s20 += x2[p] * c0; s21 += x2[p] * c1; s22 += x2[p] * c2; s23 += x2[p] * c3;
            s30 += x3[p] * c0; s31 += x3[p] * c1; s32 += x3[p] * c2; s33 += x3[p] * c3;
        }

        y[0]           = s00; y[1]           = s01; y[2]           = s02; y[3]           = s03;
        y[ldy]         = s10; y[ldy + 1]     = s11; y[ldy + 2]     = s12; y[ldy + 3]     = s13;
        y[2 * ldy]     = s20; y[2 * ldy + 1] = s21; y[2 * ldy + 2] = s22; y[2 * ldy + 3] = s23;
        y[3 * ldy]     = s30; y[3 * ldy + 1] = s31; y[3 * ldy + 2] = s32; y[3 * ldy + 3] = s33;
    }
}
