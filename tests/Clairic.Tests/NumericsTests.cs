using Clairic.Numerics;

namespace Clairic.Tests;

[TestClass]
public sealed class NumericsTests
{
    private static float[] Random(int count, int seed)
    {
        var random = new Random(seed);
        return Enumerable.Range(0, count).Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray();
    }

    private static float[] Naive(float[] x, int m, float[] w, int n, int k)
    {
        var y = new float[m * n];
        for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++)
        {
            double s = 0;
            for (int p = 0; p < k; p++) s += (double)x[i * k + p] * w[j * k + p];
            y[i * n + j] = (float)s;
        }

        return y;
    }

    [TestMethod]
    [DataRow(1), DataRow(3), DataRow(7), DataRow(37)]
    public void MatMulMatchesNaiveProductForEveryRowCount(int m)
    {
        const int n = 45, k = 100;
        var x = Random(m * k, 1);
        var w = Random(n * k, 2);
        var y = new float[m * n];
        new F32Matrix(w, n, k).MatMul(x, m, y);
        var expected = Naive(x, m, w, n, k);
        for (int i = 0; i < y.Length; i++) Assert.AreEqual(expected[i], y[i], 1e-4f);
    }

    [TestMethod]
    public unsafe void BFloat16MatrixWidensExactly()
    {
        const int n = 9, k = 40;
        var w    = Random(n * k, 3).Select(BFloat16.Round).ToArray();
        var bits = w.Select(BFloat16.FromSingle).ToArray();
        var x    = Random(5 * k, 4);
        var y    = new float[5 * n];
        fixed (ushort* p = bits)
        {
            new BF16Matrix(p, n, k).MatMul(x, 5, y);
            var single = new float[n];
            new BF16Matrix(p, n, k).MatMul(x.AsSpan(0, k), 1, single);
            for (int j = 0; j < n; j++) Assert.AreEqual(y[j], single[j], 1e-5f);
        }

        var expected = Naive(x, 5, w, n, k);
        for (int i = 0; i < y.Length; i++) Assert.AreEqual(expected[i], y[i], 1e-4f);
    }

    [TestMethod]
    [DataRow(WeightFormat.Q8_0, 0.01), DataRow(WeightFormat.Q4_0, 0.15)]
    public void QuantizedMatricesStayCloseToTheirSource(WeightFormat format, double tolerance)
    {
        const int n = 33, k = 4304 / 4; // 1076: not a multiple of the block size
        var w      = Random(n * k, 5);
        var packed = QuantizedMatrix.Quantize(format, w, n, k);
        var matrix = new QuantizedMatrix(format, packed, n, k);
        Assert.AreEqual(QuantizedMatrix.RowBytes(format, k) * n, matrix.ByteSize);

        var restored = matrix.ToFloatArray();
        double error = 0, norm = 0;
        for (int i = 0; i < w.Length; i++)
        {
            error += (restored[i] - w[i]) * (restored[i] - w[i]);
            norm  += w[i] * w[i];
        }

        Assert.IsLessThan(tolerance, Math.Sqrt(error / norm));

        // The single-row dot product and the tiled product agree with the dequantized weights.
        var x = Random(4 * k, 6);
        var tiled = new float[4 * n];
        matrix.MatMul(x, 4, tiled);
        var single = new float[n];
        matrix.MatMul(x.AsSpan(0, k), 1, single);
        var expected = Naive(x, 4, restored, n, k);
        for (int j = 0; j < n; j++) Assert.AreEqual(expected[j], single[j], 1e-3f);
        for (int i = 0; i < tiled.Length; i++) Assert.AreEqual(expected[i], tiled[i], 1e-3f);
    }

    [TestMethod]
    public void ErfAndGeluMatchKnownValues()
    {
        Assert.AreEqual(0.8427007929497149, Kernels.Erf(1.0), 1e-14);
        Assert.AreEqual(-0.9953222650189527, Kernels.Erf(-2.0), 1e-14);
        Assert.AreEqual(0.9999999845827421, Kernels.Erf(4.0), 1e-14);
        Assert.AreEqual(0.8413447460685429, Kernels.Gelu(1f), 1e-6);
    }

    [TestMethod]
    public void BFloat16RoundsToNearestEven()
    {
        Assert.AreEqual(1.0f, BFloat16.Round(1.00390625f)); // halfway: rounds to even mantissa
        Assert.AreEqual(1.0078125f, BFloat16.Round(1.005859375f));
    }
}
