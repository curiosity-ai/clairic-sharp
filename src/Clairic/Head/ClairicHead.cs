using System.Text.Json;
using Clairic.IO;
using Clairic.Numerics;
using static Clairic.Head.HeadConstants;

namespace Clairic.Head;

/// <summary>What the head reads for one field: its kind, the query token, and the item cue tokens of a list.</summary>
public sealed record HeadField(string Kind, int Query, int[] Items);

/// <summary>Everything <see cref="ClairicHead.Forward"/> produces, keyed and shaped as the reference's output dict.</summary>
public sealed class HeadOutput
{
    /// <summary>Tensors as flat arrays with their shapes.</summary>
    public Dictionary<string, (float[] Values, int[] Shape)> Tensors { get; } = new(StringComparer.Ordinal);

    public void Add(string name, float[] values, params int[] shape) => Tensors[name] = (values, shape);

    public bool Has(string name) => Tensors.ContainsKey(name);

    public float[] this[string name] => Tensors[name].Values;
}

/// <summary>
/// The Clairic typed-readout head with its lexical readout (<c>ClairicHead.forward_lexical</c>): a two-layer
/// transformer decoder routes each field query over the input's token states, and small heads read null
/// probabilities, spans, numbers (sign/exponent/digits, digit groups, a copy pointer), dates, times and estimates.
/// Runs in fp32 on the backbone's final hidden states.
/// </summary>
public sealed class ClairicHead
{
    private const float NormEps = 1e-5f;

    private readonly int _hidden;
    private readonly int _routeWidth;
    private readonly int _routeHeads;
    private readonly int _slotRank;
    private readonly int _pointerWidth;
    private readonly bool _estimateLexical, _spanTrim, _numberGroups, _numberPointer;

    private readonly Dictionary<string, float[]>     _v = new(StringComparer.Ordinal);
    private readonly Dictionary<string, WeightMatrix> _m = new(StringComparer.Ordinal);
    private readonly int _routeLayers;

    private readonly float[] _digitUnit, _monthUnit, _signUnit;
    private readonly int[,]  _yearIndex;

    public ClairicHead(string directory)
    {
        using var config = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(directory, "clair_head_config.json")));
        var c = config.RootElement;
        if (c.GetProperty("readout").GetString() != "lexical") throw new NotSupportedException("Only the lexical readout is supported");
        _hidden        = c.GetProperty("hidden_size").GetInt32();
        _routeWidth    = c.GetProperty("route_width").GetInt32();
        _routeHeads    = c.GetProperty("route_heads").GetInt32();
        _routeLayers   = c.GetProperty("route_layers").GetInt32();
        _slotRank      = c.GetProperty("slot_rank").GetInt32();
        _pointerWidth  = c.GetProperty("pointer_width").GetInt32();
        _estimateLexical = Flag(c, "estimate_lexical");
        _spanTrim        = Flag(c, "span_trim");
        _numberGroups    = Flag(c, "number_groups");
        _numberPointer   = Flag(c, "number_pointer");
        Bins             = c.GetProperty("bins").GetInt32();

        using var file = new SafeTensorsFile(Path.Combine(directory, "clair_head.safetensors"));
        foreach (var name in file.Names)
        {
            var tensor = file[name];
            var values = tensor.ToFloatArray();
            if (tensor.Shape.Length == 2 && name.EndsWith("weight", StringComparison.Ordinal) && !name.Contains("_rows") && name != "kind_embedding.weight")
            {
                _m[name] = new F32Matrix(values, (int)tensor.Shape[0], (int)tensor.Shape[1]);
            }

            _v[name] = values;
        }

        _digitUnit = UnitRows(_v["digit_rows"], 10);
        _monthUnit = UnitRows(_v["month_rows"], 12);
        _signUnit  = UnitRows(_v["sign_rows"], 2);
        _yearIndex = new int[YearDigits, YearOutside];
        for (int year = YearLow; year <= YearHigh; year++)
        {
            var digits = year.ToString("D4");
            for (int p = 0; p < YearDigits; p++) _yearIndex[p, year - YearLow] = digits[p] - '0';
        }
    }

    public int  Bins            { get; }
    public bool EstimateLexical => _estimateLexical;
    public bool NumberGroupsEnabled => _numberGroups;
    public bool NumberPointer   => _numberPointer;
    public bool SpanTrim        => _spanTrim;

    private static bool Flag(JsonElement config, string name) => config.TryGetProperty(name, out var value) && value.GetBoolean();

    private float[] UnitRows(float[] rows, int count)
    {
        var result = (float[])rows.Clone();
        for (int r = 0; r < count; r++) Normalize(result.AsSpan(r * _hidden, _hidden));
        return result;
    }

    /// <summary>F.normalize: x / max(‖x‖, 1e-12).</summary>
    private static void Normalize(Span<float> x)
    {
        double sum = 0;
        foreach (var v in x) sum += (double)v * v;
        var norm = (float)Math.Max(Math.Sqrt(sum), 1e-12);
        for (int i = 0; i < x.Length; i++) x[i] /= norm;
    }

    private float[] Linear(string name, float[] x, int rows, bool bias = true)
    {
        var w = _m[name + ".weight"];
        var y = new float[(long)rows * w.Rows];
        w.MatMul(x, rows, y, bias && _v.TryGetValue(name + ".bias", out var b) ? b : default);
        return y;
    }

    private float[] LayerNorm(string name, float[] x, int width)
    {
        var y = new float[x.Length];
        Kernels.LayerNorm(x, y, _v[name + ".weight"], _v[name + ".bias"], width, NormEps);
        return y;
    }

    private float[] Gather(float[] hidden, IReadOnlyList<int> positions)
    {
        var result = new float[(long)positions.Count * _hidden];
        for (int i = 0; i < positions.Count; i++) hidden.AsSpan((long)positions[i] * _hidden, _hidden).CopyTo(result.AsSpan((long)i * _hidden, _hidden));
        return result;
    }

    /// <summary>
    /// <c>forward_lexical</c>: <paramref name="hidden"/> is the backbone's final hidden states [tokens, hidden];
    /// the input text occupies tokens [<paramref name="start"/>, <paramref name="stop"/>).
    /// </summary>
    public HeadOutput Forward(float[] hidden, int start, int stop, IReadOnlyList<HeadField> fields)
    {
        var output = new HeadOutput();
        var count  = fields.Count;
        int[] Rows(params string[] kinds) => Enumerable.Range(0, count).Where(i => kinds.Contains(fields[i].Kind)).ToArray();
        var textRows     = Rows("text");
        var tagsRows     = Rows("text_list");
        var numberRows   = Rows("number");
        var dateRows     = Rows("date", "datetime");
        var timeRows     = Rows("time", "datetime");
        var estimateRows = Rows("estimate");
        var listRows     = ListKinds.ToDictionary(k => k, k => Rows(k));

        // Query positions: one per field, then every list item cue (number lists first, then date lists).
        var positions = fields.Select(f => f.Query).ToList();
        var kinds     = new int[count];
        void Mark(int[] rows, int kind) { foreach (var r in rows) kinds[r] = kind; }
        Mark(textRows, 0); Mark(tagsRows, 1); Mark(numberRows, 2); Mark(dateRows, 3); Mark(timeRows, 4); Mark(estimateRows, 5);
        Mark(listRows["number_list"], 6); Mark(listRows["date_list"], 7);
        var allKinds = kinds.ToList();
        var itemKinds = ListKinds.Where(k => listRows[k].Length > 0).ToList();
        foreach (var kind in itemKinds)
        {
            foreach (var row in listRows[kind])
            {
                positions.AddRange(fields[row].Items);
                allKinds.AddRange(Enumerable.Repeat(RouteKinds.Length + Array.IndexOf(ListKinds, kind), fields[row].Items.Length));
            }
        }

        var (gated, routed) = Route(hidden, positions, allKinds, stop);
        var raw    = Gather(hidden, positions);
        var states = LayerNorm("norm", raw, _hidden);
        Kernels.AddInPlace(states, gated);

        var fieldStates = states[..(count * _hidden)];
        var fieldRaw    = raw[..(count * _hidden)];
        var fieldRouted = routed[..(count * _routeWidth)];
        output.Add("null", Linear("null", fieldStates, count), count);

        var pointed = _numberPointer && numberRows.Length > 0;
        float[]? tokens = null;
        var length = stop - start;
        if (textRows.Length > 0 || tagsRows.Length > 0 || pointed)
        {
            tokens = LayerNorm("token_norm", hidden[(start * _hidden)..(stop * _hidden)], _hidden);
            if (_spanTrim && (textRows.Length > 0 || tagsRows.Length > 0)) output.Add("trim", Linear("trim", tokens, length), length, 2, TrimClasses);
        }

        var scale = 1f / MathF.Sqrt(_pointerWidth);
        if (pointed)
        {
            var numberStates = Select(fieldStates, numberRows, _hidden);
            var query        = Linear("copy_query", numberStates, numberRows.Length);
            var keys         = Linear("span_key", tokens!, length);
            output.Add("number_copy", SpanScores(query, keys, numberRows.Length, length, scale), numberRows.Length, length, MaxSpan);
            output.Add("number_copy_gate", Linear("copy_gate", numberStates, numberRows.Length), numberRows.Length);
        }

        if (textRows.Length > 0)
        {
            var query = Linear("span_query", Select(fieldStates, textRows, _hidden), textRows.Length);
            var keys  = Linear("span_key", tokens!, length);
            output.Add("text", SpanScores(query, keys, textRows.Length, length, scale), textRows.Length, length, MaxSpan);
        }

        if (tagsRows.Length > 0)
        {
            var query = Linear("tag_query", Select(fieldStates, tagsRows, _hidden), tagsRows.Length);
            var keys  = Linear("tag_key", tokens!, length);
            var bias  = _v["tag_bias"];
            var tags  = new float[tagsRows.Length * length * 3];
            for (int r = 0; r < tagsRows.Length; r++)
            {
                for (int t = 0; t < length; t++)
                {
                    float begin = 0, inside = 0;
                    for (int d = 0; d < _pointerWidth; d++)
                    {
                        begin  += query[r * 2 * _pointerWidth + d] * keys[t * _pointerWidth + d];
                        inside += query[r * 2 * _pointerWidth + _pointerWidth + d] * keys[t * _pointerWidth + d];
                    }

                    tags[(r * length + t) * 3 + 1] = begin * scale + bias[0];
                    tags[(r * length + t) * 3 + 2] = inside * scale + bias[1];
                }
            }

            output.Add("tags", tags, tagsRows.Length, length, 3);
        }

        var typedRows = numberRows.Concat(dateRows).Concat(timeRows).ToArray();
        if (typedRows.Length > 0)
        {
            var typed = TypedOutputs(Select(fieldRaw, typedRows, _hidden), Select(fieldStates, typedRows, _hidden), Select(fieldRouted, typedRows, _routeWidth), typedRows.Length);
            int offset = 0;
            foreach (var (group, rows, width) in new[] { ("number", numberRows, NumberWidth), ("date", dateRows, DateWidth), ("time", timeRows, TimeWidth) })
            {
                if (rows.Length > 0) output.Add(group, typed[group][(offset * width)..((offset + rows.Length) * width)], rows.Length, width);
                offset += rows.Length;
            }

            if (numberRows.Length > 0 && _numberGroups)
            {
                output.Add("number_groups", GroupScores(Select(fieldStates, numberRows, _hidden), numberRows.Length), numberRows.Length, NumberGroups, GroupClasses);
            }
        }

        if (estimateRows.Length > 0)
        {
            var n              = estimateRows.Length;
            var estimateStates = Select(fieldStates, estimateRows, _hidden);
            output.Add("estimate", Linear("bins", estimateStates, n), n, Bins);
            output.Add("estimate_offset", Linear("offset", estimateStates, n), n, Bins);
            output.Add("estimate_overflow", Linear("overflow", estimateStates, n), n, 2);
            if (_estimateLexical)
            {
                var number = TypedOutputs(Select(fieldRaw, estimateRows, _hidden), estimateStates, Select(fieldRouted, estimateRows, _routeWidth), n)["number"];
                output.Add("estimate_number_raw", number, n, NumberWidth);
                output.Add("estimate_number", TemperNumber(number, Linear("estimate_spread", estimateStates, n), n), n, NumberWidth);
                output.Add("estimate_gate", Linear("estimate_gate", estimateStates, n), n);
            }
        }

        var itemOffset = count;
        foreach (var kind in itemKinds)
        {
            var rows  = listRows[kind].Length;
            var size  = rows * ListSlots;
            var range = (itemOffset * _hidden)..((itemOffset + size) * _hidden);
            var itemStates = states[range];
            var itemRaw    = raw[range];
            var itemRouted = routed[(itemOffset * _routeWidth)..((itemOffset + size) * _routeWidth)];
            itemOffset += size;
            output.Add($"{kind}_end", Linear("item_end", itemStates, size), rows, ListSlots);
            var group  = kind == "number_list" ? "number" : "date";
            var width  = group == "number" ? NumberWidth : DateWidth;
            output.Add(kind, TypedOutputs(itemRaw, itemStates, itemRouted, size)[group], rows, ListSlots, width);
            if (kind == "number_list" && _numberGroups) output.Add("number_list_groups", GroupScores(itemStates, size), rows, ListSlots, NumberGroups, GroupClasses);
        }

        return output;
    }

    private static float[] Select(float[] rows, int[] indices, int width)
    {
        var result = new float[indices.Length * width];
        for (int i = 0; i < indices.Length; i++) rows.AsSpan(indices[i] * width, width).CopyTo(result.AsSpan(i * width, width));
        return result;
    }

    /// <summary>span_scores: score[q, s, w] = start[q]·key[s] + end[q]·key[s + w] + length_bias[w] (−∞ past the end).</summary>
    private float[] SpanScores(float[] query, float[] keys, int rows, int length, float scale)
    {
        var p      = _pointerWidth;
        var bias   = _v["length_bias"];
        var result = new float[rows * length * MaxSpan];
        var startS = new float[length];
        var endS   = new float[length];
        for (int r = 0; r < rows; r++)
        {
            for (int t = 0; t < length; t++)
            {
                float s = 0, e = 0;
                for (int d = 0; d < p; d++)
                {
                    s += query[r * 2 * p + d] * keys[t * 2 * p + d];
                    e += query[r * 2 * p + p + d] * keys[t * 2 * p + p + d];
                }

                startS[t] = s * scale;
                endS[t]   = e * scale;
            }

            for (int t = 0; t < length; t++)
            {
                for (int w = 0; w < MaxSpan; w++)
                {
                    result[(r * length + t) * MaxSpan + w] = t + w < length ? startS[t] + endS[t + w] + bias[w] : float.NegativeInfinity;
                }
            }
        }

        return result;
    }

    private float[] GroupScores(float[] states, int rows)
    {
        var down = Linear("number_group_down", states, rows);
        Kernels.GeluInPlace(down);
        return Linear("number_group_up", down, rows);
    }

    /// <summary>The route: field queries (+ kind embeddings) through the decoder layers over the input's token memory.</summary>
    private (float[] Gated, float[] Routed) Route(float[] hidden, List<int> positions, List<int> kinds, int stop)
    {
        var n       = positions.Count;
        var queries = Linear("route_in", LayerNorm("norm", Gather(hidden, positions), _hidden), n, bias: false);
        var embed   = _v["kind_embedding.weight"];
        for (int i = 0; i < n; i++)
        {
            for (int d = 0; d < _routeWidth; d++) queries[i * _routeWidth + d] += embed[kinds[i] * _routeWidth + d];
        }

        var memory = Linear("memory_in", LayerNorm("token_norm", hidden[..(stop * _hidden)], _hidden), stop, bias: false);
        for (int l = 0; l < _routeLayers; l++) queries = DecoderLayer($"route_layers.{l}", queries, n, memory, stop);

        var routed = LayerNorm("route_norm", queries, _routeWidth);
        var gate   = Kernels.Sigmoid(_v["route_gate"][0]);
        var gated  = Linear("route_out", routed, n);
        Kernels.Scale(gated, gate);
        return (gated, routed);
    }

    /// <summary>nn.TransformerDecoderLayer(norm_first=True, activation="gelu"), no masks.</summary>
    private float[] DecoderLayer(string p, float[] x, int n, float[] memory, int m)
    {
        var w = _routeWidth;
        var normed = LayerNorm(p + ".norm1", x, w);
        Kernels.AddInPlace(x, MultiHead(p + ".self_attn", normed, n, normed, n));
        normed = LayerNorm(p + ".norm2", x, w);
        Kernels.AddInPlace(x, MultiHead(p + ".multihead_attn", normed, n, memory, m));
        normed = LayerNorm(p + ".norm3", x, w);
        var h = Linear(p + ".linear1", normed, n);
        Kernels.GeluInPlace(h);
        Kernels.AddInPlace(x, Linear(p + ".linear2", h, n));
        return x;
    }

    private unsafe float[] MultiHead(string p, float[] query, int n, float[] source, int m)
    {
        var w      = _routeWidth;
        var inW    = _m[p + ".in_proj_weight"];
        var inB    = _v[p + ".in_proj_bias"];
        var all    = inW.ToFloatArray();
        var q      = new float[n * w];
        var k      = new float[m * w];
        var v      = new float[m * w];
        new F32Matrix(all[..(w * w)], w, w).MatMul(query, n, q, inB.AsSpan(0, w));
        new F32Matrix(all[(w * w)..(2 * w * w)], w, w).MatMul(source, m, k, inB.AsSpan(w, w));
        new F32Matrix(all[(2 * w * w)..], w, w).MatMul(source, m, v, inB.AsSpan(2 * w, w));

        var heads = _routeHeads;
        var dim   = w / heads;
        var scale = 1f / MathF.Sqrt(dim);
        var output = new float[n * w];
        ParallelFor.Run(n * heads, job =>
        {
            var i = job / heads;
            var h = job % heads;
            var scores = new float[m];
            for (int j = 0; j < m; j++)
            {
                float s = 0;
                for (int d = 0; d < dim; d++) s += q[i * w + h * dim + d] * k[j * w + h * dim + d];
                scores[j] = s * scale;
            }

            Kernels.Softmax(scores);
            for (int j = 0; j < m; j++)
            {
                var a = scores[j];
                for (int d = 0; d < dim; d++) output[i * w + h * dim + d] += a * v[j * w + h * dim + d];
            }
        });

        return Linear(p + ".out_proj", output, n);
    }

    /// <summary>typed_logits + typed_outputs: number [n, 151], date [n, 484], time [n, 144].</summary>
    private Dictionary<string, float[]> TypedOutputs(float[] raw, float[] states, float[] routed, int n)
    {
        var lexical = _v["lexical_scale"].Select(s => MathF.Exp(MathF.Min(s, MathF.Log(100f)))).ToArray();
        var down    = Linear("slot_down", raw, n, bias: false);  // [n, (DigitSlots + 2) · rank]
        var residualGate = Kernels.Sigmoid(_v["residual_gate"][0]);
        var residual = Linear("slot_residual", routed, n);
        Kernels.Scale(residual, residualGate);
        var slotUp  = _v["slot_up"];
        var monthUp = _v["month_up"];
        var signUp  = _v["sign_up"];
        var rank    = _slotRank;
        var residualWidth = DigitSlots * 10 + 12 + 2;

        var digits = new float[n * DigitSlots * 10];
        var months = new float[n * 12];
        var signs  = new float[n * 2];
        var unit   = new float[_hidden];
        for (int i = 0; i < n; i++)
        {
            raw.AsSpan(i * _hidden, _hidden).CopyTo(unit);
            Normalize(unit);
            Span<float> digitPrior = stackalloc float[10];
            for (int c = 0; c < 10; c++) digitPrior[c] = Kernels.Dot(unit, _digitUnit.AsSpan(c * _hidden, _hidden));
            for (int s = 0; s < DigitSlots; s++)
            {
                for (int c = 0; c < 10; c++)
                {
                    float sum = 0;
                    for (int r = 0; r < rank; r++) sum += down[i * (DigitSlots + 2) * rank + s * rank + r] * slotUp[(s * rank + r) * 10 + c];
                    digits[(i * DigitSlots + s) * 10 + c] = lexical[0] * digitPrior[c] + sum + residual[i * residualWidth + s * 10 + c];
                }
            }

            for (int c = 0; c < 12; c++)
            {
                float sum = 0;
                for (int r = 0; r < rank; r++) sum += down[i * (DigitSlots + 2) * rank + DigitSlots * rank + r] * monthUp[r * 12 + c];
                months[i * 12 + c] = lexical[1] * Kernels.Dot(unit, _monthUnit.AsSpan(c * _hidden, _hidden)) + sum + residual[i * residualWidth + DigitSlots * 10 + c];
            }

            for (int c = 0; c < 2; c++)
            {
                float sum = 0;
                for (int r = 0; r < rank; r++) sum += down[i * (DigitSlots + 2) * rank + (DigitSlots + 1) * rank + r] * signUp[r * 2 + c];
                signs[i * 2 + c] = lexical[2] * Kernels.Dot(unit, _signUnit.AsSpan(c * _hidden, _hidden)) + sum + residual[i * residualWidth + DigitSlots * 10 + 12 + c];
            }
        }

        var exponent = Linear("exponent", states, n);
        var number   = new float[n * NumberWidth];
        var date     = new float[n * DateWidth];
        var time     = new float[n * TimeWidth];
        for (int i = 0; i < n; i++)
        {
            var slots = digits.AsSpan(i * DigitSlots * 10, DigitSlots * 10);
            var num   = number.AsSpan(i * NumberWidth, NumberWidth);
            signs.AsSpan(i * 2, 2).CopyTo(num);
            exponent.AsSpan(i * ExponentClasses, ExponentClasses).CopyTo(num[2..]);
            slots[..(NumberDigits * 10)].CopyTo(num[(2 + ExponentClasses)..]);

            var d = date.AsSpan(i * DateWidth, DateWidth);
            var years = slots.Slice(YearSlot * 10, YearDigits * 10);
            years.CopyTo(d);
            ComposeYears(years, d.Slice(YearDigits * 10, YearClasses));
            months.AsSpan(i * 12, 12).CopyTo(d.Slice(YearDigits * 10 + YearClasses, 12));
            ComposeTwoDigits(slots.Slice(DaySlot * 10, 20), 1, 31, d.Slice(YearDigits * 10 + YearClasses + 12, 31));

            var t = time.AsSpan(i * TimeWidth, TimeWidth);
            ComposeTwoDigits(slots.Slice(HourSlot * 10, 20), 0, 24, t[..24]);
            ComposeTwoDigits(slots.Slice(MinuteSlot * 10, 20), 0, 60, t.Slice(24, 60));
            ComposeTwoDigits(slots.Slice(SecondSlot * 10, 20), 0, 60, t.Slice(84, 60));
        }

        return new Dictionary<string, float[]> { ["number"] = number, ["date"] = date, ["time"] = time };
    }

    private static void ComposeTwoDigits(ReadOnlySpan<float> slots, int first, int count, Span<float> output)
    {
        for (int v = 0; v < count; v++)
        {
            var value = first + v;
            output[v] = slots[value / 10] + slots[10 + value % 10];
        }
    }

    private void ComposeYears(ReadOnlySpan<float> slots, Span<float> output)
    {
        for (int y = 0; y < YearOutside; y++)
        {
            float sum = 0;
            for (int p = 0; p < YearDigits; p++) sum += slots[p * 10 + _yearIndex[p, y]];
            output[y] = sum;
        }

        double total = 0;
        for (int p = 0; p < YearDigits; p++) total += Kernels.LogSumExp(slots.Slice(p * 10, 10));
        var inside  = Kernels.LogSumExp(output[..YearOutside]);
        var gap     = Math.Min(inside - total, -1e-6);
        output[YearOutside] = (float)(total + Math.Log(-Expm1(gap)));
    }

    private static double Expm1(double x) => Math.Abs(x) < 1e-5 ? x + x * x / 2 + x * x * x / 6 : Math.Exp(x) - 1;

    private static float[] TemperNumber(float[] logits, float[] spread, int n)
    {
        var result = (float[])logits.Clone();
        var width  = 1 + LexicalDigits;
        for (int i = 0; i < n; i++)
        {
            var temperature = new float[width];
            for (int j = 0; j < width; j++) temperature[j] = MathF.Exp(EstimateSpreadLimit * MathF.Tanh(spread[i * width + j] / EstimateSpreadLimit));
            var row = result.AsSpan(i * NumberWidth, NumberWidth);
            for (int e = 0; e < ExponentClasses; e++) row[2 + e] /= temperature[0];
            for (int d = 0; d < LexicalDigits; d++)
            {
                for (int c = 0; c < 10; c++) row[2 + ExponentClasses + d * 10 + c] /= temperature[1 + d];
            }
        }

        return result;
    }
}
