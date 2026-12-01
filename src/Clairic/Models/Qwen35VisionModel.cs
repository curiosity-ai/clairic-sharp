using Clairic.IO;
using Clairic.Numerics;

namespace Clairic.Models;

/// <summary>
/// The Qwen3.5 vision tower (<c>Qwen3_5VisionModel</c>): a 3-D patch embedding, a learned 48×48 position table
/// resampled bilinearly to each image's grid, 27 pre-norm ViT blocks with 2-D rotary attention (each image attends
/// only to itself), and a merger that folds every 2×2 patch block into one 4096-wide LLM token.
/// </summary>
public sealed class Qwen35VisionModel
{
    private const string Prefix = "model.visual.";

    private readonly Qwen35VisionConfig _config;
    private readonly WeightMatrix       _patchEmbed;
    private readonly float[]            _patchBias;
    private readonly float[]            _posEmbed;
    private readonly Block[]            _blocks;
    private readonly float[]            _mergerNormWeight, _mergerNormBias, _fc1Bias, _fc2Bias;
    private readonly WeightMatrix       _fc1, _fc2;
    private readonly float[]            _invFreq;
    private readonly int                _side;

    public Qwen35VisionModel(Qwen35VisionConfig config, WeightStore weights)
    {
        _config     = config;
        var patch   = config.InChannels * config.TemporalPatchSize * config.PatchSize * config.PatchSize;
        _patchEmbed = weights.Matrix(Prefix + "patch_embed.proj.weight", config.HiddenSize, patch);
        _patchBias  = weights.Vector(Prefix + "patch_embed.proj.bias");
        _posEmbed   = weights.Vector(Prefix + "pos_embed.weight");
        _side       = (int)Math.Sqrt(config.NumPositionEmbeddings);
        _blocks     = Enumerable.Range(0, config.Depth).Select(i => new Block(config, weights, $"{Prefix}blocks.{i}.")).ToArray();
        _mergerNormWeight = weights.Vector(Prefix + "merger.norm.weight");
        _mergerNormBias   = weights.Vector(Prefix + "merger.norm.bias");
        _fc1              = weights.Matrix(Prefix + "merger.linear_fc1.weight");
        _fc1Bias          = weights.Vector(Prefix + "merger.linear_fc1.bias");
        _fc2              = weights.Matrix(Prefix + "merger.linear_fc2.weight");
        _fc2Bias          = weights.Vector(Prefix + "merger.linear_fc2.bias");

        var headDim = config.HiddenSize / config.NumHeads;
        var spatial = headDim / 2;
        _invFreq = new float[spatial / 2];
        for (int i = 0; i < _invFreq.Length; i++) _invFreq[i] = (float)(1.0 / Math.Pow(config.RopeTheta, (double)(2 * i) / spatial));
    }

    /// <summary>Encodes one image's patches into its merged LLM tokens, [tokens, out_hidden].</summary>
    public float[] Encode(ImagePatches image, Action<int, float[]>? blockOutput = null)
    {
        var x = Embed(image, blockOutput);
        for (int i = 0; i < _blocks.Length; i++)
        {
            ForwardBlock(i, x, image);
            blockOutput?.Invoke(i, x);
        }

        return Merge(x, image.Patches);
    }

    /// <summary>Patch embedding plus the interpolated position table, [patches, hidden].</summary>
    internal float[] Embed(ImagePatches image, Action<int, float[]>? stage = null)
    {
        var x = new float[(long)image.Patches * _config.HiddenSize];
        _patchEmbed.MatMul(image.Pixels, image.Patches, x, _patchBias);
        stage?.Invoke(-2, x);
        AddPositionEmbeddings(x, image);
        stage?.Invoke(-1, x);
        return x;
    }

    /// <summary>One ViT block, in place.</summary>
    internal void ForwardBlock(int index, float[] x, ImagePatches image)
    {
        var (cos, sin) = Rope(image);
        _blocks[index].Forward(x, image.Patches, cos, sin);
    }

    /// <summary>The merger: LayerNorm per patch, then each 2×2 block (four consecutive patches) as one row.</summary>
    internal float[] Merge(float[] x, int patches)
    {
        var hidden = _config.HiddenSize;
        var unit   = _config.SpatialMergeSize * _config.SpatialMergeSize;
        var tokens = patches / unit;
        var normed = new float[x.Length];
        Kernels.LayerNorm(x, normed, _mergerNormWeight, _mergerNormBias, hidden, 1e-6f);
        var wide = hidden * unit;
        var h1   = new float[(long)tokens * wide];
        _fc1.MatMul(normed, tokens, h1, _fc1Bias);
        ParallelFor.Run(tokens, t => Kernels.GeluInPlace(h1.AsSpan((long)t * wide, wide)));
        var output = new float[(long)tokens * _config.OutHiddenSize];
        _fc2.MatMul(h1, tokens, output, _fc2Bias);
        return output;
    }

    public int Depth => _blocks.Length;

    /// <summary>(row, column) of patch <paramref name="index"/> in 2×2 merge-block order.</summary>
    private (int Row, int Col) PatchPosition(int index, int gridW)
    {
        var m      = _config.SpatialMergeSize;
        var within   = index;
        var blocksW  = gridW / m;
        var inCol    = within % m;
        var inRow    = within / m % m;
        var blockCol = within / (m * m) % blocksW;
        var blockRow = within / (m * m * blocksW);
        return (blockRow * m + inRow, blockCol * m + inCol);
    }

    private void AddPositionEmbeddings(float[] x, ImagePatches image)
    {
        var hidden = _config.HiddenSize;
        var side   = _side;
        var perFrame = image.GridH * image.GridW;
        ParallelFor.Run(image.Patches, p =>
        {
            var (row, col)      = PatchPosition(p % perFrame, image.GridW);
            var (rTaps, rWeight) = Taps(row, image.GridH, side);
            var (cTaps, cWeight) = Taps(col, image.GridW, side);
            var target = x.AsSpan((long)p * hidden, hidden);
            Span<float> sum = stackalloc float[hidden];
            sum.Clear();
            for (int a = 0; a < 2; a++)
            {
                for (int b = 0; b < 2; b++)
                {
                    var weight = rWeight[a] * cWeight[b];
                    var table  = _posEmbed.AsSpan((long)(rTaps[a] * side + cTaps[b]) * hidden, hidden);
                    for (int i = 0; i < hidden; i++) sum[i] += table[i] * weight;
                }
            }

            for (int i = 0; i < hidden; i++) target[i] += sum[i];
        });
    }

    /// <summary>Bilinear taps with align_corners=True: source = index·(side−1)/(size−1).</summary>
    private static (int[] Taps, float[] Weights) Taps(int index, int size, int side)
    {
        var source = (float)index * (side - 1) / Math.Max(size - 1, 1);
        var floor  = MathF.Floor(source);
        var taps   = new int[2];
        var weights = new float[2];
        for (int o = 0; o < 2; o++)
        {
            taps[o]    = Math.Clamp((int)floor + o, 0, side - 1);
            weights[o] = MathF.Max(0f, 1f - MathF.Abs(source - floor - o));
        }

        return (taps, weights);
    }

    private (float[] Cos, float[] Sin) Rope(ImagePatches image)
    {
        var half     = _invFreq.Length;
        var dim      = 4 * half;
        var n        = image.Patches;
        var cos      = new float[n * dim];
        var sin      = new float[n * dim];
        var perFrame = image.GridH * image.GridW;
        for (int p = 0; p < n; p++)
        {
            var (row, col) = PatchPosition(p % perFrame, image.GridW);
            for (int i = 0; i < half; i++)
            {
                float fh = row * _invFreq[i], fw = col * _invFreq[i];
                // [h freqs | w freqs] repeated twice.
                foreach (var (offset, angle) in new[] { (i, fh), (half + i, fw) })
                {
                    var c = (float)Math.Cos(angle);
                    var s = (float)Math.Sin(angle);
                    cos[p * dim + offset] = cos[p * dim + offset + 2 * half] = c;
                    sin[p * dim + offset] = sin[p * dim + offset + 2 * half] = s;
                }
            }
        }

        return (cos, sin);
    }

    private sealed class Block
    {
        private readonly Qwen35VisionConfig _config;
        private readonly float[] _norm1W, _norm1B, _norm2W, _norm2B, _qkvBias, _projBias, _fc1Bias, _fc2Bias;
        private readonly WeightMatrix _qkv, _proj, _fc1, _fc2;

        public Block(Qwen35VisionConfig config, WeightStore weights, string p)
        {
            _config   = config;
            _norm1W   = weights.Vector(p + "norm1.weight");
            _norm1B   = weights.Vector(p + "norm1.bias");
            _norm2W   = weights.Vector(p + "norm2.weight");
            _norm2B   = weights.Vector(p + "norm2.bias");
            _qkv      = weights.Matrix(p + "attn.qkv.weight");
            _qkvBias  = weights.Vector(p + "attn.qkv.bias");
            _proj     = weights.Matrix(p + "attn.proj.weight");
            _projBias = weights.Vector(p + "attn.proj.bias");
            _fc1      = weights.Matrix(p + "mlp.linear_fc1.weight");
            _fc1Bias  = weights.Vector(p + "mlp.linear_fc1.bias");
            _fc2      = weights.Matrix(p + "mlp.linear_fc2.weight");
            _fc2Bias  = weights.Vector(p + "mlp.linear_fc2.bias");
        }

        public unsafe void Forward(float[] x, int n, float[] cos, float[] sin)
        {
            var hidden = _config.HiddenSize;
            var heads  = _config.NumHeads;
            var dim    = hidden / heads;
            var normed = new float[x.Length];
            Kernels.LayerNorm(x, normed, _norm1W, _norm1B, hidden, 1e-6f);

            var qkv = new float[(long)n * 3 * hidden];
            _qkv.MatMul(normed, n, qkv, _qkvBias);

            // Per head, contiguous: q [n, dim], k [n, dim], vᵀ [dim, n]; q and k rotated.
            var q  = new float[(long)heads * n * dim];
            var k  = new float[(long)heads * n * dim];
            var vt = new float[(long)heads * dim * n];
            var half = dim / 2;
            ParallelFor.Run(n, t =>
            {
                for (int h = 0; h < heads; h++)
                {
                    var row = qkv.AsSpan((long)t * 3 * hidden, 3 * hidden);
                    var qh  = q.AsSpan(((long)h * n + t) * dim, dim);
                    var kh  = k.AsSpan(((long)h * n + t) * dim, dim);
                    row.Slice(h * dim, dim).CopyTo(qh);
                    row.Slice(hidden + h * dim, dim).CopyTo(kh);
                    for (int d = 0; d < dim; d++) vt[((long)h * dim + d) * n + t] = row[2 * hidden + h * dim + d];
                    Rotate(qh, cos.AsSpan(t * dim, dim), sin.AsSpan(t * dim, dim), half);
                    Rotate(kh, cos.AsSpan(t * dim, dim), sin.AsSpan(t * dim, dim), half);
                }
            });

            var attention = new float[(long)n * hidden];
            var scale     = 1f / MathF.Sqrt(dim);
            const int queryChunk = 128;
            var chunks = (n + queryChunk - 1) / queryChunk;
            fixed (float* qp = q)
            fixed (float* kp = k)
            fixed (float* vp = vt)
            fixed (float* op = attention)
            {
                var (qq, kk, vv, oo) = ((nint)qp, (nint)kp, (nint)vp, (nint)op);
                ParallelFor.Run(heads * chunks, job =>
                {
                    var h     = job / chunks;
                    var first = job % chunks * queryChunk;
                    var rows  = Math.Min(queryChunk, n - first);
                    BlockAttention.Compute(
                        (float*)qq + ((long)h * n + first) * dim, rows,
                        (float*)kk + (long)h * n * dim,
                        (float*)vv + (long)h * dim * n, n, dim, scale,
                        _ => n,
                        (float*)oo + (long)first * hidden + h * dim, hidden);
                });
            }

            var projected = new float[x.Length];
            _proj.MatMul(attention, n, projected, _projBias);
            Kernels.AddInPlace(x, projected);

            Kernels.LayerNorm(x, normed, _norm2W, _norm2B, hidden, 1e-6f);
            var inter = _config.IntermediateSize;
            var h1    = new float[(long)n * inter];
            _fc1.MatMul(normed, n, h1, _fc1Bias);
            ParallelFor.Run(n, t => Kernels.GeluTanhInPlace(h1.AsSpan((long)t * inter, inter)));
            _fc2.MatMul(h1, n, projected, _fc2Bias);
            Kernels.AddInPlace(x, projected);
        }

        private static void Rotate(Span<float> x, ReadOnlySpan<float> cos, ReadOnlySpan<float> sin, int half)
        {
            for (int i = 0; i < half; i++)
            {
                var a = x[i];
                var b = x[i + half];
                x[i]        = a * cos[i] - b * sin[i];
                x[i + half] = b * cos[i + half] + a * sin[i + half];
            }
        }
    }
}
