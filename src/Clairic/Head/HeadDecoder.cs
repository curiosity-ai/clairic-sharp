using System.Globalization;
using System.Text.Json.Nodes;
using Clairic.Numerics;
using Clairic.Runtime;
using static Clairic.Head.HeadConstants;

namespace Clairic.Head;

/// <summary>One field of an encoded typed record, as the decoder needs it.</summary>
public sealed record DecodeField(string Name, string Kind, JsonObject Spec);

/// <summary>
/// Turns head outputs into typed answers (<c>model.decode_record</c>): numbers from sign/exponent/digit (or digit
/// group) distributions with an optional pointer copy of a printed numeral, calendar-valid dates, times, estimate
/// distributions with quantiles, and number/date lists.
/// </summary>
public static class HeadDecoder
{
    public static Dictionary<string, JsonObject> Decode(
        HeadOutput            output,
        IReadOnlyList<DecodeField> fields,
        string                text,
        IReadOnlyList<(int Start, int End)> offsets,
        bool                  hasImages)
    {
        var predictions = new Dictionary<string, JsonObject>(StringComparer.Ordinal);
        var nulls = output["null"];
        int Row(int position, params string[] kinds)
        {
            int row = 0;
            for (int i = 0; i < position; i++) if (kinds.Contains(fields[i].Kind)) row++;
            return row;
        }

        for (int position = 0; position < fields.Count; position++)
        {
            var (name, kind, spec) = (fields[position].Name, fields[position].Kind, fields[position].Spec);
            if (kind == "estimate")
            {
                predictions[name] = DecodeEstimate(output, Row(position, "estimate"), spec);
                continue;
            }

            if (kind is "number_list" or "date_list")
            {
                predictions[name] = DecodeList(output, kind, Row(position, kind), spec);
                continue;
            }

            if (kind is "text" or "text_list") throw new NotSupportedException("Text fields are answered by generation, not by the typed head");

            var pNull      = Kernels.Sigmoid(nulls[position]);
            var prediction = new JsonObject { ["p_null"] = (double)pNull };
            JsonNode? value;
            double confidence;
            if (kind == "number")
            {
                var row    = Row(position, "number");
                var logits = output["number"].AsSpan(row * NumberWidth, NumberWidth).ToArray();
                float[]? groups = output.Has("number_groups") ? output["number_groups"].AsSpan(row * NumberGroups * GroupClasses, NumberGroups * GroupClasses).ToArray() : null;
                (value, confidence) = DecodeNumber(logits, spec, groups);
                var copied = hasImages || text.Length == 0 ? null : CopiedNumber(output, row, text, offsets, spec, value);
                if (copied is not null && value is not null && Numerals.Spans(text, ToDecimal(value), every: false).Count > 0) copied = null;
                if (copied is { } c)
                {
                    (value, confidence) = (c.Value, c.Confidence);
                    prediction["span"] = new JsonArray(c.Start, c.End);
                    prediction["source"] = "input";
                }

                if (FieldSchema.Str(spec, "type") == "duration") prediction["unit"] = FieldSchema.DurationUnit(spec);
            }
            else if (kind == "date")
            {
                var (day, p) = DecodeDate(output["date"].AsSpan(Row(position, "date", "datetime") * DateWidth, DateWidth));
                (value, confidence) = (day, p);
            }
            else if (kind == "time")
            {
                var (clock, p) = DecodeTime(output["time"].AsSpan(Row(position, "time", "datetime") * TimeWidth, TimeWidth));
                (value, confidence) = (clock, p);
            }
            else
            {
                var (day, dayP)     = DecodeDate(output["date"].AsSpan(Row(position, "date", "datetime") * DateWidth, DateWidth));
                var (clock, clockP) = DecodeTime(output["time"].AsSpan(Row(position, "time", "datetime") * TimeWidth, TimeWidth));
                (value, confidence) = ($"{day}T{clock}", dayP * clockP);
            }

            prediction["guess"]      = value?.DeepClone();
            prediction["confidence"] = confidence;
            prediction["value"]      = pNull >= FieldSchema.NullThreshold(spec) ? null : value?.DeepClone();
            predictions[name] = prediction;
        }

        return predictions;
    }

    internal static decimal ToDecimal(JsonNode value) => value.GetValue<object>() switch
    {
        long l   => l,
        int i    => i,
        double d => (decimal)d,
        decimal m => m,
        _        => decimal.Parse(value.ToJsonString(), CultureInfo.InvariantCulture),
    };

    private static double[] LogSoftmax(ReadOnlySpan<float> logits)
    {
        var lse    = Kernels.LogSumExp(logits);
        var result = new double[logits.Length];
        for (int i = 0; i < logits.Length; i++) result[i] = logits[i] - lse;
        return result;
    }

    private static int ArgMax(IReadOnlyList<double> values)
    {
        int best = 0;
        for (int i = 1; i < values.Count; i++) if (values[i] > values[best]) best = i;
        return best;
    }

    private static double LogSumExp(IEnumerable<double> values)
    {
        var list = values.ToList();
        var max  = list.Max();
        if (double.IsNegativeInfinity(max)) return max;
        return max + Math.Log(list.Sum(v => Math.Exp(v - max)));
    }

    /// <summary>A number value as the reference returns it: an int when integral (or integer-typed), else a float.</summary>
    private static JsonNode NumberNode(decimal value, int? decimals)
    {
        if (value == 0) return JsonValue.Create(0L);
        if (decimals == 0 || (value == decimal.Truncate(value) && Math.Abs(value) < 9007199254740992m)) return JsonValue.Create((long)value);
        return JsonValue.Create((double)value);
    }

    private static decimal Quantize(decimal value, int decimals) => Math.Round(value, decimals, MidpointRounding.AwayFromZero);

    /// <summary><c>decode_number</c>.</summary>
    public static (JsonNode Value, double Confidence) DecodeNumber(float[] logits, JsonObject spec, float[]? groups)
    {
        var decimals    = FieldSchema.AllowedDecimals(spec);
        var exponentLog = LogSoftmax(logits.AsSpan(2, ExponentClasses));
        var exponentClass = ArgMax(exponentLog);
        var logProbability = exponentLog[exponentClass];
        if (exponentClass == 0) return (JsonValue.Create(0L), Math.Exp(logProbability));
        var power = exponentClass - 1 + MinExponent;
        var kept  = decimals is null ? NumberDigits : power + decimals.Value + 1;
        if (kept < 0) return (JsonValue.Create(0L), Math.Exp(logProbability));

        var digitLog = new double[NumberDigits][];
        for (int s = 0; s < NumberDigits; s++) digitLog[s] = LogSoftmax(logits.AsSpan(2 + ExponentClasses + s * 10, 10));
        digitLog[0][0] = Masked;
        var digits = digitLog.Select(ArgMax).ToArray();
        var signLog = LogSoftmax(logits.AsSpan(0, 2));
        var sign    = ArgMax(signLog);
        kept = Math.Min(kept, NumberDigits);
        logProbability += signLog[sign];

        if (groups is null)
        {
            for (int p = 0; p < kept; p++) logProbability += digitLog[p][digits[p]];
            if (kept < NumberDigits) logProbability += LogSumExp(digits[kept] >= 5 ? digitLog[kept][5..] : digitLog[kept][..5]);
        }
        else
        {
            var (scores, present, slots) = GroupLogits(logits, exponentClass, groups);
            var counted = new HashSet<int>();
            var groupLog = new double[NumberGroups][];
            for (int g = 0; g < NumberGroups; g++)
            {
                groupLog[g] = LogSoftmax(scores.AsSpan(g * GroupClasses, GroupClasses));
                if (!present[g]) continue;
                var best = ArgMax(groupLog[g]);
                for (int place = 0; place < GroupDigits; place++)
                {
                    if (slots[g, place] < NumberDigits) digits[slots[g, place]] = GroupDigit(best, place);
                }

                if (Enumerable.Range(0, GroupDigits).Any(place => slots[g, place] < kept))
                {
                    counted.Add(g);
                    logProbability += groupLog[g][best];
                }
            }

            if (kept < NumberDigits)
            {
                var handled = false;
                for (int g = 0; g < NumberGroups && !handled; g++)
                {
                    var place = Enumerable.Range(0, GroupDigits).FirstOrDefault(p => slots[g, p] == kept, -1);
                    if (place < 0) continue;
                    handled = true;
                    if (counted.Contains(g)) break;
                    var high = digits[kept] >= 5;
                    logProbability += LogSumExp(Enumerable.Range(0, GroupClasses).Where(c => (GroupDigit(c, place) >= 5) == high).Select(c => groupLog[g][c]));
                }

                if (!handled) logProbability += LogSumExp(digits[kept] >= 5 ? digitLog[kept][5..] : digitLog[kept][..5]);
            }
        }

        decimal magnitude = 0;
        foreach (var d in digits) magnitude = magnitude * 10 + d;
        magnitude = Numerals.ScaleB(magnitude, power - NumberDigits + 1);
        if (decimals is { } places) magnitude = Quantize(magnitude, places);
        if (magnitude == 0) return (JsonValue.Create(0L), Math.Exp(logProbability));
        return (NumberNode(sign == 1 ? -magnitude : magnitude, decimals), Math.Exp(logProbability));
    }

    private static int GroupDigit(int groupClass, int place) => groupClass / (int)Math.Pow(10, GroupDigits - 1 - place) % 10;

    /// <summary><c>number_group_logits</c> for one number: scores [groups × 1000], which groups hold kept digits, and each group's digit slots.</summary>
    private static (float[] Scores, bool[] Present, int[,] Slots) GroupLogits(float[] logits, int exponentClass, float[] learned)
    {
        var power = exponentClass - 1 + MinExponent;
        var log   = new double[NumberDigits + 1][];
        for (int s = 0; s < NumberDigits; s++) log[s] = LogSoftmax(logits.AsSpan(2 + ExponentClasses + s * 10, 10));
        log[0][0] = Masked;
        log[NumberDigits] = Enumerable.Repeat((double)Masked, 10).ToArray();
        log[NumberDigits][0] = 0;

        var slots   = new int[NumberGroups, GroupDigits];
        var present = new bool[NumberGroups];
        for (int g = 0; g < NumberGroups; g++)
        {
            for (int place = 0; place < GroupDigits; place++)
            {
                var slot   = power - ((GroupLow + g) * GroupDigits + (GroupDigits - 1 - place));
                var inside = slot >= 0 && slot < NumberDigits && exponentClass > 0;
                slots[g, place] = inside ? slot : NumberDigits;
                present[g] |= inside;
            }
        }

        var scores = new float[NumberGroups * GroupClasses];
        for (int g = 0; g < NumberGroups; g++)
        {
            for (int c = 0; c < GroupClasses; c++)
            {
                double sum = 0;
                for (int place = 0; place < GroupDigits; place++) sum += (float)log[slots[g, place]][GroupDigit(c, place)];
                scores[g * GroupClasses + c] = (float)sum + learned[g * GroupClasses + c];
            }
        }

        return (scores, present, slots);
    }

    /// <summary><c>decode_date</c>.</summary>
    public static (string Value, double Confidence) DecodeDate(ReadOnlySpan<float> logits)
    {
        var classLog  = LogSoftmax(logits.Slice(YearDigits * 10, YearClasses));
        var yearClass = ArgMax(classLog);
        var logProbability = classLog[yearClass];
        int year;
        if (yearClass < YearOutside)
        {
            year = YearLow + yearClass;
        }
        else
        {
            var digitLog = new double[YearDigits][];
            for (int p = 0; p < YearDigits; p++) digitLog[p] = LogSoftmax(logits.Slice(p * 10, 10));
            var digits = digitLog.Select(ArgMax).ToArray();
            if (digits.All(d => d == 0))
            {
                var masked = (double[])digitLog[3].Clone();
                masked[0] = Masked;
                digits[3] = ArgMax(masked);
            }

            year = int.Parse(string.Concat(digits), CultureInfo.InvariantCulture);
            for (int p = 0; p < YearDigits; p++) logProbability += digitLog[p][digits[p]];
        }

        var monthLog = LogSoftmax(logits.Slice(YearDigits * 10 + YearClasses, 12));
        var dayLog   = LogSoftmax(logits.Slice(YearDigits * 10 + YearClasses + 12, 31));
        int best = 0;
        double bestValue = double.NegativeInfinity;
        for (int m = 0; m < 12; m++)
        {
            var length = DateTime.DaysInMonth(Math.Clamp(year, 1, 9999), m + 1);
            for (int d = 0; d < 31; d++)
            {
                var joint = d >= length ? Masked : monthLog[m] + dayLog[d];
                if (joint > bestValue)
                {
                    bestValue = joint;
                    best      = m * 31 + d;
                }
            }
        }

        logProbability += bestValue;
        var (month, day) = Math.DivRem(best, 31);
        return ($"{year:D4}-{month + 1:D2}-{day + 1:D2}", Math.Exp(logProbability));
    }

    /// <summary><c>decode_time</c>.</summary>
    public static (string Value, double Confidence) DecodeTime(ReadOnlySpan<float> logits)
    {
        var hour   = LogSoftmax(logits[..24]);
        var minute = LogSoftmax(logits.Slice(24, 60));
        var second = LogSoftmax(logits.Slice(84, 60));
        var (h, m, s) = (ArgMax(hour), ArgMax(minute), ArgMax(second));
        return (FieldSchema.FormatTime(h, m, s), Math.Exp(hour[h] + minute[m] + second[s]));
    }

    private static JsonObject DecodeList(HeadOutput output, string kind, int row, JsonObject spec)
    {
        var ends = output[$"{kind}_end"];
        var width = kind == "number_list" ? NumberWidth : DateWidth;
        var values = new JsonArray();
        var confidences = new JsonArray();
        double logProbability = 0;
        for (int slot = 0; slot < ListSlots; slot++)
        {
            var end = Kernels.Sigmoid(ends[row * ListSlots + slot]);
            if (end >= 0.5)
            {
                logProbability += Math.Log(Math.Max(end, 1e-12));
                break;
            }

            logProbability += Math.Log(Math.Max(1.0 - end, 1e-12));
            var logits = output[kind].AsSpan((row * ListSlots + slot) * width, width).ToArray();
            JsonNode value;
            double confidence;
            if (kind == "number_list")
            {
                float[]? groups = output.Has("number_list_groups") ? output["number_list_groups"].AsSpan((row * ListSlots + slot) * NumberGroups * GroupClasses, NumberGroups * GroupClasses).ToArray() : null;
                (value, confidence) = DecodeNumber(logits, spec, groups);
            }
            else
            {
                var (day, p) = DecodeDate(logits);
                (value, confidence) = (JsonValue.Create(day)!, p);
            }

            values.Add(value);
            confidences.Add(confidence);
            logProbability += Math.Log(Math.Max(confidence, 1e-12));
        }

        return new JsonObject { ["value"] = values, ["confidences"] = confidences, ["confidence"] = Math.Exp(logProbability) };
    }

    // --- estimates --------------------------------------------------------------------------------------------------

    private static (int[] Sign, int[] Class, int[] Digits, double[] Fraction)? EdgeParts(JsonObject spec, int bins)
    {
        if (FieldSchema.IsDateEstimate(spec) && FieldSchema.DateGranularity(spec) != "year") return null;
        var (low, high, scale) = FieldSchema.EstimateRange(spec);
        var sign = new int[bins + 1];
        var cls  = new int[bins + 1];
        var digs = new int[(bins + 1) * LexicalDigits];
        var frac = new double[bins + 1];
        for (int i = 0; i <= bins; i++)
        {
            var value = FieldSchema.FromUnit((double)i / bins, low, high, scale);
            if (value == 0 || !double.IsFinite(value))
            {
                (sign[i], cls[i], frac[i]) = (EdgeZero, 1, 0);
                continue;
            }

            var text     = Math.Abs(value).ToString("E" + (LexicalDigits + 8), CultureInfo.InvariantCulture);
            var parts    = text.Split('E');
            var exponent = int.Parse(parts[1], CultureInfo.InvariantCulture);
            var digits   = parts[0].Replace(".", "");
            sign[i] = value < 0 ? EdgeNegative : EdgePositive;
            if (exponent < MinExponent)
            {
                cls[i] = 1;
                continue;
            }

            if (exponent > MaxExponent)
            {
                (cls[i], frac[i]) = (ExponentClasses - 1, 1.0);
                for (int d = 0; d < LexicalDigits; d++) digs[i * LexicalDigits + d] = 9;
                continue;
            }

            cls[i] = exponent - MinExponent + 1;
            for (int d = 0; d < LexicalDigits; d++) digs[i * LexicalDigits + d] = digits[d] - '0';
            frac[i] = double.Parse("0." + digits[LexicalDigits..], CultureInfo.InvariantCulture);
        }

        return (sign, cls, digs, frac);
    }

    /// <summary><c>lexical_bin_log_probs</c>: the bin distribution the number readout implies, in double precision.</summary>
    private static double[] LexicalBinLogProbs(ReadOnlySpan<float> number, (int[] Sign, int[] Class, int[] Digits, double[] Fraction) edges)
    {
        double[] Softmax(ReadOnlySpan<float> x, int skip = -1)
        {
            var max = double.NegativeInfinity;
            for (int i = 0; i < x.Length; i++) if (i != skip) max = Math.Max(max, x[i]);
            var r = new double[x.Length];
            double sum = 0;
            for (int i = 0; i < x.Length; i++)
            {
                r[i] = i == skip ? 0 : Math.Exp(x[i] - max);
                sum += r[i];
            }

            for (int i = 0; i < x.Length; i++) r[i] /= sum;
            return r;
        }

        var signP     = Softmax(number[..2]);
        var exponentP = Softmax(number.Slice(2, ExponentClasses));
        var zero      = exponentP[0];
        var nonzero   = exponentP[1..].Select(p => p / Math.Max(1.0 - zero, 1e-300)).ToArray();
        var belowClass = new double[nonzero.Length];
        double running = 0;
        for (int i = 0; i < nonzero.Length; i++)
        {
            running += nonzero[i];
            belowClass[i] = running - nonzero[i];
        }

        var digitP = new double[LexicalDigits][];
        var belowDigit = new double[LexicalDigits][];
        for (int p = 0; p < LexicalDigits; p++)
        {
            digitP[p] = Softmax(number.Slice(2 + ExponentClasses + p * 10, 10), p == 0 ? 0 : -1);
            belowDigit[p] = new double[10];
            double r = 0;
            for (int c = 0; c < 10; c++)
            {
                r += digitP[p][c];
                belowDigit[p][c] = r - digitP[p][c];
            }
        }

        var count = edges.Sign.Length;
        var cdf   = new double[count];
        for (int e = 0; e < count; e++)
        {
            var within = edges.Fraction[e];
            for (int p = LexicalDigits - 1; p >= 0; p--)
            {
                var index = edges.Digits[e * LexicalDigits + p];
                within = belowDigit[p][index] + digitP[p][index] * within;
            }

            var cls       = Math.Clamp(edges.Class[e] - 1, 0, nonzero.Length - 1);
            var magnitude = belowClass[cls] + nonzero[cls] * within;
            var negative  = signP[1] * (1.0 - zero);
            var positive  = signP[0] * (1.0 - zero);
            cdf[e] = edges.Sign[e] switch
            {
                EdgeNegative => negative * (1.0 - magnitude),
                EdgeZero     => negative,
                _            => negative + zero + positive * magnitude,
            };
        }

        var mass = new double[count - 1];
        double total = 0;
        for (int i = 0; i < mass.Length; i++)
        {
            mass[i] = Math.Max(cdf[i + 1] - cdf[i], 0.0) + 1e-30;
            total  += mass[i];
        }

        var logTotal = Math.Log(total);
        return mass.Select(m => (double)(float)(Math.Log(m) - logTotal)).ToArray();
    }

    private static double LogSigmoid(double x) => x >= 0 ? -Math.Log(1 + Math.Exp(-x)) : x - Math.Log(1 + Math.Exp(x));

    private static double[] EstimateRowLogProbs(HeadOutput output, int row, JsonObject spec, int bins)
    {
        var logits = output["estimate"].AsSpan(row * bins, bins);
        var range  = LogSoftmax(logits).Select(v => (double)(float)v).ToArray();
        if (!output.Has("estimate_number")) return range;
        var edges = EdgeParts(spec, bins);
        if (edges is null) return range;
        var lexical = LexicalBinLogProbs(output["estimate_number"].AsSpan(row * NumberWidth, NumberWidth), edges.Value);
        var gate    = (double)output["estimate_gate"][row];
        var result  = new double[bins];
        for (int i = 0; i < bins; i++)
        {
            var a = LogSigmoid(gate) + lexical[i];
            var b = LogSigmoid(-gate) + range[i];
            var m = Math.Max(a, b);
            result[i] = (float)(m + Math.Log(Math.Exp(a - m) + Math.Exp(b - m)));
        }

        return result;
    }

    /// <summary><c>decode_estimate</c>.</summary>
    private static JsonObject DecodeEstimate(HeadOutput output, int row, JsonObject spec)
    {
        var bins     = output.Tensors["estimate"].Shape[1];
        var logProbs = EstimateRowLogProbs(output, row, spec, bins);
        var maxLog   = logProbs.Max();
        var probabilities = logProbs.Select(l => (double)(float)Math.Exp(l - maxLog)).ToArray();
        var sumP     = probabilities.Sum();
        probabilities = probabilities.Select(p => (double)(float)(p / sumP)).ToArray();
        var cdf = new double[bins];
        float running = 0;
        for (int i = 0; i < bins; i++)
        {
            running += (float)probabilities[i];
            cdf[i] = running;
        }

        var offsets = output["estimate_offset"].AsSpan(row * bins, bins).ToArray();
        var (low, high, scale) = FieldSchema.EstimateRange(spec);
        var centers = Enumerable.Range(0, bins).Select(i => (i + (double)Kernels.Sigmoid(offsets[i])) / bins).ToArray();
        double mean = 0, centerMean = 0;
        for (int i = 0; i < bins; i++)
        {
            mean       += probabilities[i] * FieldSchema.FromUnit(centers[i], low, high, scale);
            centerMean += probabilities[i] * centers[i];
        }

        var quantiles = new List<double>();
        for (int fraction = 1; fraction < 100; fraction++) quantiles.Add(FieldSchema.FromUnit(QuantileFromCdf(cdf, probabilities, fraction / 100.0, bins), low, high, scale));
        var value = scale == "log" ? FieldSchema.FromUnit(centerMean, low, high, scale) : mean;
        var step  = FieldSchema.EstimateStep(spec);
        if (step > 0)
        {
            quantiles = quantiles.Select(q => FieldSchema.SnapQuantile(q, step, low, high)).ToList();
            value     = FieldSchema.Snap(mean, step, low, high);
        }

        var prediction = new JsonObject
        {
            ["value"]     = FieldSchema.EstimateValue(spec, value),
            ["mean"]      = FieldSchema.EstimateValue(spec, mean),
            ["median"]    = FieldSchema.EstimateValue(spec, quantiles[49]),
            ["p10"]       = FieldSchema.EstimateValue(spec, quantiles[9]),
            ["p90"]       = FieldSchema.EstimateValue(spec, quantiles[89]),
            ["quantiles"] = new JsonArray(quantiles.Select(q => (JsonNode?)FieldSchema.EstimateValue(spec, q)).ToArray()),
        };
        if (!FieldSchema.IsDateEstimate(spec))
        {
            var overflow = output["estimate_overflow"].AsSpan(row * 2, 2);
            var sides    = new[] { 0.0, overflow[0], overflow[1] };
            var m        = sides.Max();
            var e        = sides.Select(s => Math.Exp(s - m)).ToArray();
            prediction["p_below"] = (double)(float)(e[Below] / e.Sum());
            prediction["p_above"] = (double)(float)(e[Above] / e.Sum());
        }

        return prediction;
    }

    private static double QuantileFromCdf(double[] cdf, double[] probabilities, double fraction, int bins)
    {
        var index = Array.BinarySearch(cdf, fraction);
        if (index < 0) index = ~index;
        else while (index > 0 && cdf[index - 1] == fraction) index--;
        index = Math.Min(index, bins - 1);
        var previous = index > 0 ? cdf[index - 1] : 0.0;
        var inside   = probabilities[index] > 0 ? (fraction - previous) / probabilities[index] : 0.5;
        return (index + Math.Min(1.0, Math.Max(0.0, inside))) / bins;
    }

    // --- number copy pointer -----------------------------------------------------------------------------------------

    private static (JsonNode Value, double Confidence, int Start, int End)? CopiedNumber(
        HeadOutput output, int row, string text, IReadOnlyList<(int Start, int End)> offsets, JsonObject spec, JsonNode? readout)
    {
        if (!output.Has("number_copy_gate")) return null;
        var gate = (double)Kernels.Sigmoid(output["number_copy_gate"][row]);
        if (gate < 0.5) return null;
        var shape  = output.Tensors["number_copy"].Shape;
        var size   = shape[1] * shape[2];
        var scores = output["number_copy"].AsSpan(row * size, size);
        var best   = Kernels.ArgMax(scores);
        var lse    = Kernels.LogSumExp(scores);
        var probability = Math.Exp(scores[best] - lse);
        var (start, length) = Math.DivRem(best, MaxSpan);
        var last = Math.Min(start + length, offsets.Count - 1);
        if (start >= offsets.Count) return null;
        var (charStart, charEnd) = (offsets[start].Start, offsets[last].End);
        while (charStart < charEnd && !char.IsLetterOrDigit(text[charStart])) charStart++;

        var around = Numerals.Read(text, every: true).Where(n => n.Start < charEnd && n.End > charStart).ToList();
        if (around.Count == 0) return null;
        var nearest = around.OrderBy(n => Math.Abs(n.Start - charStart) + Math.Abs(n.End - charEnd)).ThenByDescending(n => n.End - n.Start).First();
        var whole   = Numerals.Read(text).Where(n => n.Start <= charStart && n.End >= charEnd && n.End - n.Start > nearest.End - nearest.Start).ToList();
        var choices = whole.Take(1).Append(nearest).ToList();
        if (gate * probability < CopyMinConfidence) return null;
        var sure = gate >= CopyConfident;
        double? readoutValue = readout is null ? null : (double)ToDecimal(readout);
        var numberLogits = output["number"].AsSpan(row * NumberWidth, NumberWidth).ToArray();
        JsonNode? value = null;
        var (numeralStart, numeralEnd) = (nearest.Start, nearest.End);
        foreach (var choice in choices)
        {
            var run     = Numerals.Run().Match(text, choice.Start);
            var printed = run.Success && run.Index == choice.Start ? text[choice.Start..Math.Min(choice.End, run.Index + run.Length)] : "";
            var settled = Numerals.Convention(text) is not null && Numerals.Values(printed).Count > 1;
            var enclosing = whole.Count > 0 && choice.Start == whole[0].Start && choice.End == whole[0].End;
            value = FromNumerals(choice.Values, numberLogits, spec, readoutValue, settled || (sure && enclosing && choice.Values.Count == 1));
            if (value is not null)
            {
                (numeralStart, numeralEnd) = (choice.Start, choice.End);
                break;
            }
        }

        if (value is null && sure)
        {
            (numeralStart, numeralEnd) = (choices[0].Start, choices[0].End);
            value = FromNumerals(choices[0].Values, numberLogits, spec, readoutValue, confident: true);
        }

        if (value is null || (readoutValue is { } r && Rescaled(r, (double)ToDecimal(value)))) return null;
        return (value, gate * probability, numeralStart, numeralEnd);
    }

    private static JsonNode? FromNumeral(decimal magnitude, float[] logits, JsonObject spec, bool checkExponent = true)
    {
        if (checkExponent)
        {
            var exponentClass = Kernels.ArgMax(logits.AsSpan(2, ExponentClasses));
            if (magnitude == 0)
            {
                if (exponentClass != 0) return null;
            }
            else
            {
                var power = (int)Math.Floor(Math.Log10((double)Math.Abs(magnitude)));
                var text  = ((double)Math.Abs(magnitude)).ToString("E" + (NumberDigits - 1), CultureInfo.InvariantCulture);
                power = int.Parse(text.Split('E')[1], CultureInfo.InvariantCulture);
                if (power < MinExponent || power > MaxExponent || exponentClass != power - MinExponent + 1) return null;
            }
        }

        var decimals = FieldSchema.AllowedDecimals(spec);
        if (decimals is { } places) magnitude = Quantize(magnitude, places);
        if (magnitude == 0) return JsonValue.Create(0L);
        var negative = logits[1] > logits[0];
        return NumberNode(negative ? -magnitude : magnitude, decimals);
    }

    private static JsonNode? FromNumerals(IReadOnlyList<decimal> values, float[] logits, JsonObject spec, double? readout, bool confident)
    {
        var agreeing = values.Select(v => FromNumeral(v, logits, spec)).Where(v => v is not null).ToList();
        if (agreeing.Count == 0 && confident && values.Count > 0)
        {
            double Distance(decimal magnitude) => readout is null || readout == 0 || magnitude == 0 ? 0.0 : Math.Abs(Math.Log10((double)magnitude) - Math.Log10(Math.Abs(readout.Value)));
            var closest = values.OrderBy(Distance).First();
            agreeing = new[] { FromNumeral(closest, logits, spec, checkExponent: false) }.Where(v => v is not null).ToList();
        }

        if (agreeing.Count == 0) return null;
        if (readout is null) return agreeing[0];
        return agreeing.OrderBy(v => Math.Abs((double)ToDecimal(v!) - readout.Value)).First();
    }

    private static bool Rescaled(double readout, double copied)
    {
        string Digits(double v)
        {
            var text = Math.Abs((decimal)v).ToString(CultureInfo.InvariantCulture).Replace(".", "").TrimStart('0').TrimEnd('0');
            return text;
        }

        if (readout == 0 || copied == 0 || Math.Abs(readout) == Math.Abs(copied)) return false;
        return Digits(readout) == Digits(copied);
    }
}
