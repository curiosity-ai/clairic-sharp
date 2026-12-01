using Clairic.IO;
using Clairic.Numerics;

namespace Clairic.Models;

/// <summary>
/// Multimodal rotary positions: one (temporal, height, width) triple per token. Text tokens carry the same value
/// in all three; image tokens carry their grid coordinates (see <see cref="RopeIndex"/>).
/// </summary>
public sealed class PositionIds
{
    public PositionIds(int[] t, int[] h, int[] w)
    {
        if (t.Length != h.Length || t.Length != w.Length) throw new ArgumentException("Position components must have equal lengths");
        T = t;
        H = h;
        W = w;
    }

    public int[] T { get; }
    public int[] H { get; }
    public int[] W { get; }
    public int Count => T.Length;

    public static PositionIds Sequential(int start, int count)
    {
        var values = Enumerable.Range(start, count).ToArray();
        return new PositionIds(values, values, values);
    }

    public PositionIds Slice(int start, int count) => new(T[start..(start + count)], H[start..(start + count)], W[start..(start + count)]);
}

/// <summary>Per-sequence state of the backbone: KV caches of the attention layers, conv and delta-rule states of the others.</summary>
public sealed class TextModelCache
{
    internal TextModelCache(Qwen35TextConfig config)
    {
        Layers = new LayerCache[config.NumLayers];
        for (int i = 0; i < config.NumLayers; i++)
        {
            Layers[i] = config.IsFullAttention(i)
                ? new AttentionCache(config.NumKeyValueHeads, config.HeadDim)
                : new RecurrentCache(
                    2 * config.LinearKeyHeads * config.LinearKeyHeadDim + config.LinearValueHeads * config.LinearValueHeadDim,
                    config.ConvKernel - 1,
                    config.LinearValueHeads,
                    config.LinearKeyHeadDim,
                    config.LinearValueHeadDim);
        }
    }

    internal LayerCache[] Layers { get; }

    /// <summary>Tokens processed so far.</summary>
    public int Length { get; internal set; }

    /// <summary>Offset between a generated token's index and its rotary position (non-zero after images).</summary>
    public int RopeDelta { get; set; }

    public TextModelCache Clone()
    {
        var clone = (TextModelCache)MemberwiseClone();
        var layers = Layers.Select(l => l.Clone()).ToArray();
        return new TextModelCache(layers, Length, RopeDelta);
    }

    private TextModelCache(LayerCache[] layers, int length, int delta)
    {
        Layers    = layers;
        Length    = length;
        RopeDelta = delta;
    }
}

internal abstract class LayerCache
{
    public abstract LayerCache Clone();
}

internal sealed class AttentionCache : LayerCache
{
    public AttentionCache(int heads, int dim)
    {
        Heads = heads;
        Dim   = dim;
    }

    public int     Heads    { get; }
    public int     Dim      { get; }
    public int     Length   { get; private set; }
    public float[] Keys     { get; private set; } = [];
    public float[] Values   { get; private set; } = [];
    public int     Capacity { get; private set; }

    /// <summary>Layout: [head][position][dim].</summary>
    public void Append(ReadOnlySpan<float> keys, ReadOnlySpan<float> values, int count)
    {
        if (Length + count > Capacity)
        {
            var capacity = Math.Max(Math.Max(64, Length + count), Capacity * 2);
            Keys     = Grow(Keys, capacity);
            Values   = Grow(Values, capacity);
            Capacity = capacity;
        }

        // Input layout: [token][head][dim].
        for (int t = 0; t < count; t++)
        {
            for (int h = 0; h < Heads; h++)
            {
                keys.Slice((t * Heads + h) * Dim, Dim).CopyTo(Keys.AsSpan(((long)h * Capacity + Length + t) * Dim, Dim));
                values.Slice((t * Heads + h) * Dim, Dim).CopyTo(Values.AsSpan(((long)h * Capacity + Length + t) * Dim, Dim));
            }
        }

        Length += count;
    }

    private float[] Grow(float[] old, int capacity)
    {
        var result = new float[(long)Heads * capacity * Dim];
        for (int h = 0; h < Heads; h++)
        {
            if (Capacity > 0) old.AsSpan((long)h * Capacity * Dim, Length * Dim).CopyTo(result.AsSpan((long)h * capacity * Dim));
        }

        return result;
    }

    public override LayerCache Clone()
    {
        var clone = new AttentionCache(Heads, Dim) { Length = Length, Capacity = Capacity, Keys = (float[])Keys.Clone(), Values = (float[])Values.Clone() };
        return clone;
    }
}

internal sealed class RecurrentCache : LayerCache
{
    public RecurrentCache(int channels, int width, int heads, int keyDim, int valueDim)
    {
        Channels = channels;
        Width    = width;
        Conv     = new float[channels * width];
        State    = new float[heads * keyDim * valueDim];
    }

    public int     Channels { get; }
    public int     Width    { get; }

    /// <summary>The last <see cref="Width"/> conv inputs, [channel][time] oldest first.</summary>
    public float[] Conv     { get; private set; }

    /// <summary>Delta-rule state, [head][key][value].</summary>
    public float[] State    { get; private set; }

    public override LayerCache Clone()
    {
        var clone = new RecurrentCache(Channels, Width, 0, 0, 0) { Conv = (float[])Conv.Clone(), State = (float[])State.Clone() };
        return clone;
    }
}

/// <summary>
/// The Qwen3.5 text backbone (<c>Qwen3_5TextModel</c>): 32 decoder layers, three Gated DeltaNet ("linear attention")
/// layers for every gated full-attention layer, SwiGLU MLPs and zero-centred RMSNorms, all computed in fp32 from
/// weights in any <see cref="WeightFormat"/>.
/// </summary>
public sealed class Qwen35TextModel
{
    private const string Prefix = "model.language_model.";

    private readonly WeightStore     _weights;
    private readonly DecoderLayer[]  _layers;
    private readonly float[]         _finalNorm;
    private readonly float[]         _invFreq;

    public Qwen35TextModel(Qwen35TextConfig config, WeightStore weights)
    {
        Config     = config;
        _weights   = weights;
        Embeddings = weights.Matrix(Prefix + "embed_tokens.weight");
        LmHead     = weights.Matrix("lm_head.weight");
        _finalNorm = weights.Vector(Prefix + "norm.weight");
        _layers    = new DecoderLayer[config.NumLayers];
        for (int i = 0; i < config.NumLayers; i++) _layers[i] = new DecoderLayer(config, weights, i);

        var rotary = config.RotaryDim;
        _invFreq = new float[rotary / 2];
        for (int i = 0; i < _invFreq.Length; i++) _invFreq[i] = (float)(1.0 / Math.Pow(config.RopeTheta, (double)(2 * i) / rotary));
    }

    public Qwen35TextConfig Config     { get; }
    public WeightMatrix     Embeddings { get; }
    public WeightMatrix     LmHead     { get; }

    public TextModelCache CreateCache() => new(Config);

    /// <summary>Token embeddings, [count, hidden].</summary>
    public float[] Embed(ReadOnlySpan<int> ids)
    {
        var hidden = Config.HiddenSize;
        var result = new float[(long)ids.Length * hidden];
        for (int i = 0; i < ids.Length; i++) Embeddings.GetRow(ids[i], result.AsSpan((long)i * hidden, hidden));
        return result;
    }

    /// <summary>
    /// Runs <paramref name="count"/> tokens through every layer, appending them to <paramref name="cache"/>.
    /// Returns the final-norm hidden states, [count, hidden]. <paramref name="layerOutput"/> sees each layer's output.
    /// </summary>
    public float[] Forward(float[] embeddings, int count, PositionIds positions, TextModelCache cache, Action<int, float[]>? layerOutput = null)
    {
        if (positions.Count != count) throw new ArgumentException("One position per token is required", nameof(positions));
        return Run(embeddings, count, positions, [new Segment(cache, 0, count)], layerOutput);
    }

    /// <summary>
    /// One token for each of several sequences at once (batched decoding): row i of <paramref name="embeddings"/>
    /// continues <paramref name="caches"/>[i] at <paramref name="positions"/> row i. The linear layers run as one
    /// matrix product over all rows; attention and the delta rule run per sequence.
    /// </summary>
    public float[] ForwardBatch(float[] embeddings, PositionIds positions, IReadOnlyList<TextModelCache> caches)
    {
        if (positions.Count != caches.Count) throw new ArgumentException("One position per sequence is required", nameof(positions));
        var segments = caches.Select((cache, row) => new Segment(cache, row, 1)).ToArray();
        return Run(embeddings, caches.Count, positions, segments, null);
    }

    private float[] Run(float[] embeddings, int rows, PositionIds positions, Segment[] segments, Action<int, float[]>? layerOutput)
    {
        var x    = embeddings;
        var rope = Rope(positions);
        for (int i = 0; i < _layers.Length; i++)
        {
            x = _layers[i].Forward(x, rows, rope, segments, i);
            layerOutput?.Invoke(i, x);
        }

        foreach (var segment in segments) segment.Cache.Length += segment.Count;
        var output = new float[x.Length];
        ParallelFor.Run(rows, r => Kernels.RmsNorm(x.AsSpan((long)r * Config.HiddenSize, Config.HiddenSize), output.AsSpan((long)r * Config.HiddenSize, Config.HiddenSize), _finalNorm, Config.HiddenSize, Config.RmsNormEps, offsetOne: true));
        return output;
    }

    /// <summary>One layer on its own (for layer-by-layer validation).</summary>
    public float[] ForwardLayer(int layer, float[] input, int count, PositionIds positions, TextModelCache cache)
        => _layers[layer].Forward(input, count, Rope(positions), [new Segment(cache, 0, count)], layer);

    /// <summary>Rows [First, First + Count) of a batch belong to one sequence and continue its cache.</summary>
    private readonly record struct Segment(TextModelCache Cache, int First, int Count);

    /// <summary>Logits of the given rows of final hidden states, [rows, vocab].</summary>
    public float[] Logits(ReadOnlySpan<float> hidden, int rows)
    {
        var logits = new float[(long)rows * LmHead.Rows];
        LmHead.MatMul(hidden, rows, logits);
        return logits;
    }

    /// <summary>cos/sin tables for the rotary dims, [token][rotaryDim] each (rotate-half layout).</summary>
    internal (float[] Cos, float[] Sin) Rope(PositionIds positions)
    {
        var half = _invFreq.Length;
        var dim  = 2 * half;
        var cos  = new float[positions.Count * dim];
        var sin  = new float[positions.Count * dim];
        for (int t = 0; t < positions.Count; t++)
        {
            for (int i = 0; i < half; i++)
            {
                // Interleaved M-RoPE: frequency i follows the height axis when i % 3 == 1, the width axis when
                // i % 3 == 2 (within each section's range), the temporal axis otherwise.
                int position = positions.T[t];
                if (Config.MropeInterleaved)
                {
                    if (i % 3 == 1 && i < Config.MropeSection[1] * 3) position = positions.H[t];
                    else if (i % 3 == 2 && i < Config.MropeSection[2] * 3) position = positions.W[t];
                }

                var angle = (float)position * _invFreq[i];
                var c     = (float)Math.Cos(angle);
                var s     = (float)Math.Sin(angle);
                cos[t * dim + i] = cos[t * dim + i + half] = c;
                sin[t * dim + i] = sin[t * dim + i + half] = s;
            }
        }

        return (cos, sin);
    }

    private sealed class DecoderLayer
    {
        private readonly Qwen35TextConfig _config;
        private readonly bool             _full;
        private readonly float[]          _inputNorm;
        private readonly float[]          _postNorm;
        private readonly WeightMatrix     _gate;
        private readonly WeightMatrix     _up;
        private readonly WeightMatrix     _down;

        // Full attention
        private readonly WeightMatrix? _q, _k, _v, _o;
        private readonly float[]?      _qNorm, _kNorm;

        // Gated DeltaNet
        private readonly WeightMatrix? _qkv, _z, _b, _a, _out;
        private readonly float[]?      _conv, _aLog, _dtBias, _gatedNorm;

        public DecoderLayer(Qwen35TextConfig config, WeightStore weights, int index)
        {
            _config = config;
            _full   = config.IsFullAttention(index);
            var p   = $"{Prefix}layers.{index}.";
            _inputNorm = weights.Vector(p + "input_layernorm.weight");
            _postNorm  = weights.Vector(p + "post_attention_layernorm.weight");
            _gate      = weights.Matrix(p + "mlp.gate_proj.weight");
            _up        = weights.Matrix(p + "mlp.up_proj.weight");
            _down      = weights.Matrix(p + "mlp.down_proj.weight");
            if (_full)
            {
                _q     = weights.Matrix(p + "self_attn.q_proj.weight");
                _k     = weights.Matrix(p + "self_attn.k_proj.weight");
                _v     = weights.Matrix(p + "self_attn.v_proj.weight");
                _o     = weights.Matrix(p + "self_attn.o_proj.weight");
                _qNorm = weights.Vector(p + "self_attn.q_norm.weight");
                _kNorm = weights.Vector(p + "self_attn.k_norm.weight");
            }
            else
            {
                _qkv       = weights.Matrix(p + "linear_attn.in_proj_qkv.weight");
                _z         = weights.Matrix(p + "linear_attn.in_proj_z.weight");
                _b         = weights.Matrix(p + "linear_attn.in_proj_b.weight");
                _a         = weights.Matrix(p + "linear_attn.in_proj_a.weight");
                _out       = weights.Matrix(p + "linear_attn.out_proj.weight");
                _conv      = weights.Vector(p + "linear_attn.conv1d.weight");
                _aLog      = weights.Vector(p + "linear_attn.A_log");
                _dtBias    = weights.Vector(p + "linear_attn.dt_bias");
                _gatedNorm = weights.Vector(p + "linear_attn.norm.weight");
            }
        }

        public float[] Forward(float[] x, int count, (float[] Cos, float[] Sin) rope, Segment[] segments, int layer)
        {
            var hidden = _config.HiddenSize;
            var normed = new float[x.Length];
            Kernels.RmsNorm(x, normed, _inputNorm, hidden, _config.RmsNormEps, offsetOne: true);
            var mixed = _full
                ? Attention(normed, count, rope, segments, layer)
                : DeltaNet(normed, count, segments, layer);

            var residual = new float[x.Length];
            for (long i = 0; i < x.Length; i++) residual[i] = x[i] + mixed[i];

            Kernels.RmsNorm(residual, normed, _postNorm, hidden, _config.RmsNormEps, offsetOne: true);
            var mlp = Mlp(normed, count);
            Kernels.AddInPlace(residual, mlp);
            return residual;
        }

        private float[] Mlp(float[] x, int count)
        {
            var inter = _config.IntermediateSize;
            var gate  = new float[(long)count * inter];
            var up    = new float[(long)count * inter];
            _gate.MatMul(x, count, gate);
            _up.MatMul(x, count, up);
            ParallelFor.Run(count, t =>
            {
                var g = gate.AsSpan((long)t * inter, inter);
                var u = up.AsSpan((long)t * inter, inter);
                for (int i = 0; i < inter; i++) g[i] = Kernels.Silu(g[i]) * u[i];
            });
            var output = new float[(long)count * _config.HiddenSize];
            _down.MatMul(gate, count, output);
            return output;
        }

        private float[] Attention(float[] x, int count, (float[] Cos, float[] Sin) rope, Segment[] segments, int layer)
        {
            var heads   = _config.NumAttentionHeads;
            var kvHeads = _config.NumKeyValueHeads;
            var dim     = _config.HeadDim;
            var rotary  = _config.RotaryDim;
            var eps     = _config.RmsNormEps;

            var qg = new float[(long)count * heads * dim * 2];
            var k  = new float[(long)count * kvHeads * dim];
            var v  = new float[(long)count * kvHeads * dim];
            _q!.MatMul(x, count, qg);
            _k!.MatMul(x, count, k);
            _v!.MatMul(x, count, v);

            // Split each head's [query | gate], normalize and rotate.
            var q    = new float[(long)count * heads * dim];
            var gate = new float[(long)count * heads * dim];
            for (int t = 0; t < count; t++)
            {
                for (int h = 0; h < heads; h++)
                {
                    var source = qg.AsSpan(((long)t * heads + h) * dim * 2, dim * 2);
                    var qh     = q.AsSpan(((long)t * heads + h) * dim, dim);
                    Kernels.RmsNorm(source[..dim], qh, _qNorm, dim, eps, offsetOne: true);
                    source[dim..].CopyTo(gate.AsSpan(((long)t * heads + h) * dim, dim));
                    ApplyRope(qh, rope, t, rotary);
                }

                for (int h = 0; h < kvHeads; h++)
                {
                    var kh = k.AsSpan(((long)t * kvHeads + h) * dim, dim);
                    Kernels.RmsNorm(kh, kh, _kNorm, dim, eps, offsetOne: true);
                    ApplyRope(kh, rope, t, rotary);
                }
            }

            // Each sequence appends its rows to its own cache, then each row attends to its sequence's past and itself.
            var past = new int[count];
            var owner = new AttentionCache[count];
            foreach (var segment in segments)
            {
                var cache = (AttentionCache)segment.Cache.Layers[layer];
                var start = (long)segment.First * kvHeads * dim;
                var size  = segment.Count * kvHeads * dim;
                for (int r = 0; r < segment.Count; r++)
                {
                    past[segment.First + r]  = cache.Length + r;
                    owner[segment.First + r] = cache;
                }

                cache.Append(k.AsSpan(start, size), v.AsSpan(start, size), segment.Count);
            }

            var output = new float[(long)count * heads * dim];
            var scale  = 1f / MathF.Sqrt(dim);
            var group  = heads / kvHeads;

            // Prompt-sized segments: blocked attention through the GEMM kernel (scores and values as matrix products).
            var blocked = segments.Where(seg => seg.Count >= 16).ToList();
            foreach (var segment in blocked)
            {
                var cache = (AttentionCache)segment.Cache.Layers[layer];
                var total = cache.Length;
                var start = past[segment.First];
                var vt    = new float[(long)kvHeads * dim * total];
                ParallelFor.Run(kvHeads, h =>
                {
                    for (int j = 0; j < total; j++)
                    {
                        var row = cache.Values.AsSpan(((long)h * cache.Capacity + j) * dim, dim);
                        for (int d = 0; d < dim; d++) vt[((long)h * dim + d) * total + j] = row[d];
                    }
                });

                const int chunk = 64;
                var chunks = (segment.Count + chunk - 1) / chunk;
                unsafe
                {
                    fixed (float* qp = q)
                    fixed (float* kp = cache.Keys)
                    fixed (float* vp = vt)
                    fixed (float* op = output)
                    {
                        var (qq, kk, vv, oo) = ((nint)qp, (nint)kp, (nint)vp, (nint)op);
                        var capacity = cache.Capacity;
                        var first    = segment.First;
                        ParallelFor.Run(heads * chunks, job =>
                        {
                            var h    = job / chunks;
                            var row0 = job % chunks * chunk;
                            var rows = Math.Min(chunk, segment.Count - row0);
                            var kvh  = h / group;
                            BlockAttention.Compute(
                                (float*)qq + ((long)(first + row0) * heads + h) * dim, heads * dim, rows,
                                (float*)kk + (long)kvh * capacity * dim, dim,
                                (float*)vv + (long)kvh * dim * total, total, total, dim, scale,
                                i => start + row0 + i + 1,
                                (float*)oo + ((long)(first + row0) * heads + h) * dim, heads * dim);
                        });
                    }
                }
            }

            var single = new bool[count];
            foreach (var segment in segments)
            {
                if (segment.Count >= 16) continue;
                for (int r = 0; r < segment.Count; r++) single[segment.First + r] = true;
            }

            ParallelFor.Run(count * heads, job =>
            {
                if (!single[job / heads])
                {
                    var tg = job / heads;
                    var hg = job % heads;
                    var og = output.AsSpan(((long)tg * heads + hg) * dim, dim);
                    var gg = gate.AsSpan(((long)tg * heads + hg) * dim, dim);
                    for (int d = 0; d < dim; d++) og[d] *= Kernels.Sigmoid(gg[d]);
                    return;
                }

                var t       = job / heads;
                var h       = job % heads;
                var cache   = owner[t];
                var kvh     = h / group;
                var visible = past[t] + 1;
                var scores  = new float[visible];
                unsafe
                {
                    fixed (float* qp = &q[((long)t * heads + h) * dim])
                    fixed (float* kp = &cache.Keys[(long)kvh * cache.Capacity * dim])
                    {
                        for (int j = 0; j < visible; j++) scores[j] = Gemm.Dot(qp, kp + (long)j * dim, dim) * scale;
                    }
                }

                Kernels.Softmax(scores);
                var o  = output.AsSpan(((long)t * heads + h) * dim, dim);
                var vs = cache.Values.AsSpan((long)kvh * cache.Capacity * dim);
                for (int j = 0; j < visible; j++) Kernels.AddScaled(o, vs.Slice(j * dim, dim), scores[j]);

                var g = gate.AsSpan(((long)t * heads + h) * dim, dim);
                for (int d = 0; d < dim; d++) o[d] *= Kernels.Sigmoid(g[d]);
            });

            var result = new float[(long)count * _config.HiddenSize];
            _o!.MatMul(output, count, result);
            return result;
        }

        private static void ApplyRope(Span<float> x, (float[] Cos, float[] Sin) rope, int t, int rotary)
        {
            var half = rotary / 2;
            var cos  = rope.Cos.AsSpan(t * rotary, rotary);
            var sin  = rope.Sin.AsSpan(t * rotary, rotary);
            for (int i = 0; i < half; i++)
            {
                var a = x[i];
                var b = x[i + half];
                x[i]        = a * cos[i] - b * sin[i];
                x[i + half] = b * cos[i + half] + a * sin[i + half];
            }
        }

        private float[] DeltaNet(float[] x, int count, Segment[] segments, int layer)
        {
            var kHeads   = _config.LinearKeyHeads;
            var vHeads   = _config.LinearValueHeads;
            var kDim     = _config.LinearKeyHeadDim;
            var vDim     = _config.LinearValueHeadDim;
            var keyWidth = kHeads * kDim;
            var channels = 2 * keyWidth + vHeads * vDim;
            var kernel   = _config.ConvKernel;
            var history  = kernel - 1;

            var qkv = new float[(long)count * channels];
            var z   = new float[(long)count * vHeads * vDim];
            var b   = new float[(long)count * vHeads];
            var a   = new float[(long)count * vHeads];
            _qkv!.MatMul(x, count, qkv);
            _z!.MatMul(x, count, z);
            _b!.MatMul(x, count, b);
            _a!.MatMul(x, count, a);

            var conv   = new float[qkv.Length];
            var core   = new float[(long)count * vHeads * vDim];
            var w      = _conv!;
            var aLog   = _aLog!;
            var dtBias = _dtBias!;
            var ratio  = vHeads / kHeads;
            var qScale = 1f / MathF.Sqrt(kDim);

            // Causal depthwise conv over time (each sequence's state holds its previous inputs), then SiLU.
            var blocks = (channels + 255) / 256;
            ParallelFor.Run(segments.Length * blocks, job =>
            {
                var segment = segments[job / blocks];
                var block   = job % blocks;
                var state   = ((RecurrentCache)segment.Cache.Layers[layer]).Conv;
                var first   = segment.First;
                var n       = segment.Count;
                var end     = Math.Min(channels, (block + 1) * 256);
                Span<float> window = stackalloc float[history + 1];
                for (int c = block * 256; c < end; c++)
                {
                    for (int t = 0; t < n; t++)
                    {
                        float sum = 0;
                        for (int j = 0; j < kernel; j++)
                        {
                            var source = t - history + j;
                            var value  = source >= 0 ? qkv[(long)(first + source) * channels + c] : state[c * history + history + source];
                            sum += w[c * kernel + j] * value;
                        }

                        conv[(long)(first + t) * channels + c] = Kernels.Silu(sum);
                    }

                    // New state: the last `history` inputs of (old state ++ these inputs).
                    for (int j = 0; j < history; j++) window[j] = state[c * history + j];
                    for (int j = 0; j < history; j++)
                    {
                        var source = n - history + j;
                        state[c * history + j] = source >= 0 ? qkv[(long)(first + source) * channels + c] : window[history + source];
                    }
                }
            });

            ParallelFor.Run(segments.Length * vHeads, job =>
            {
                var segment = segments[job / vHeads];
                var h       = job % vHeads;
                var kh      = h / ratio;
                var S       = ((RecurrentCache)segment.Cache.Layers[layer]).State.AsSpan(h * kDim * vDim, kDim * vDim);
                var q       = new float[kDim];
                var k       = new float[kDim];
                var kv      = new float[vDim];
                var delta   = new float[vDim];
                var decayRate = -MathF.Exp(aLog[h]);
                for (int step = 0; step < segment.Count; step++)
                {
                    var t   = segment.First + step;
                    var row = conv.AsSpan((long)t * channels, channels);
                    row.Slice(kh * kDim, kDim).CopyTo(q);
                    row.Slice(keyWidth + kh * kDim, kDim).CopyTo(k);
                    var v = row.Slice(2 * keyWidth + h * vDim, vDim);
                    L2Normalize(q, qScale);
                    L2Normalize(k, 1f);

                    var beta  = Kernels.Sigmoid(b[(long)t * vHeads + h]);
                    var g     = decayRate * Kernels.Softplus(a[(long)t * vHeads + h] + dtBias[h]);
                    var decay = MathF.Exp(g);

                    // S ← decay·S;  kv = Sᵀk;  δ = β(v − kv);  S ← S + k δᵀ;  o = Sᵀq.
                    Array.Clear(kv);
                    for (int i = 0; i < kDim; i++)
                    {
                        var Si = S.Slice(i * vDim, vDim);
                        var ki = k[i];
                        for (int j = 0; j < vDim; j++)
                        {
                            Si[j] *= decay;
                            kv[j] += ki * Si[j];
                        }
                    }

                    for (int j = 0; j < vDim; j++) delta[j] = (v[j] - kv[j]) * beta;
                    var o = core.AsSpan(((long)t * vHeads + h) * vDim, vDim);
                    for (int i = 0; i < kDim; i++)
                    {
                        var Si = S.Slice(i * vDim, vDim);
                        var ki = k[i];
                        var qi = q[i];
                        for (int j = 0; j < vDim; j++)
                        {
                            Si[j] += ki * delta[j];
                            o[j]  += qi * Si[j];
                        }
                    }
                }
            });

            // Gated RMSNorm per head: norm(o) · weight · silu(z).
            var eps = _config.RmsNormEps;
            var nw  = _gatedNorm!;
            ParallelFor.Run(count, t =>
            {
                for (int h = 0; h < vHeads; h++)
                {
                    var o  = core.AsSpan(((long)t * vHeads + h) * vDim, vDim);
                    var zz = z.AsSpan(((long)t * vHeads + h) * vDim, vDim);
                    var inv = 1f / MathF.Sqrt(Kernels.MeanSquare(o) + eps);
                    for (int j = 0; j < vDim; j++) o[j] = o[j] * inv * nw[j] * Kernels.Silu(zz[j]);
                }
            });

            var result = new float[(long)count * _config.HiddenSize];
            _out!.MatMul(core, count, result);
            return result;
        }

        private static void L2Normalize(Span<float> x, float scale)
        {
            double sum = 0;
            foreach (var v in x) sum += (double)v * v;
            var inv = (float)(1.0 / Math.Sqrt(sum + 1e-6)) * scale;
            for (int i = 0; i < x.Length; i++) x[i] *= inv;
        }
    }
}
