namespace Clairic.Numerics;

/// <summary>
/// Scaled dot-product attention for one head, blocked over queries so the score and value products run through the
/// <see cref="Gemm"/> micro-kernel: <c>softmax(Q Kᵀ · scale + mask) V</c>.
/// </summary>
internal static unsafe class BlockAttention
{
    private const int QueryBlock = 32;

    /// <summary>
    /// <paramref name="q"/> [nq, d], <paramref name="k"/> and <paramref name="vt"/> ([nk, d] and the transposed values [d, nk]);
    /// query i may see keys [0, <paramref name="visible"/>(i)). Writes [nq, d] into <paramref name="output"/>.
    /// </summary>
    public static void Compute(float* q, int nq, float* k, float* vt, int nk, int d, float scale, Func<int, int> visible, float* output, int outputStride)
        => Compute(q, d, nq, k, d, vt, nk, nk, d, scale, visible, output, outputStride);

    /// <summary>
    /// As above with explicit strides: query rows <paramref name="qStride"/> apart, key rows <paramref name="kStride"/>
    /// apart, and the transposed values' rows (one per dimension) <paramref name="vtStride"/> apart.
    /// </summary>
    public static void Compute(float* q, int qStride, int nq, float* k, int kStride, float* vt, int vtStride, int nk, int d, float scale, Func<int, int> visible, float* output, int outputStride)
    {
        var scores = new float[QueryBlock * nk];
        fixed (float* s = scores)
        {
            for (int first = 0; first < nq; first += QueryBlock)
            {
                var rows = Math.Min(QueryBlock, nq - first);
                var keys = visible(first + rows - 1);
                Gemm.MultiplyStrided(q + (long)first * qStride, rows, qStride, k, keys, kStride, d, s, nk);
                for (int r = 0; r < rows; r++)
                {
                    var row  = new Span<float>(s + (long)r * nk, keys);
                    var seen = visible(first + r);
                    for (int j = 0; j < keys; j++) row[j] = j < seen ? row[j] * scale : float.NegativeInfinity;
                    Kernels.Softmax(row);
                }

                // out[rows, d] = P[rows, keys] · V[keys, d] = P · (Vᵀ)ᵀ
                Gemm.MultiplyStrided(s, rows, nk, vt, d, vtStride, keys, output + (long)first * outputStride, outputStride);
            }
        }
    }
}
