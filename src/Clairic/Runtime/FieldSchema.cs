using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace Clairic.Runtime;

/// <summary>Field-specification helpers (clairic_runtime/schema.py). Specs are JSON objects, as in the request.</summary>
public static partial class FieldSchema
{
    public const int    MaxListItems         = 32;
    public const int    MaxDecimals          = 6;
    public const int    MaxForecastHorizon   = 64;
    public const double DefaultNullThreshold = 0.5;
    public const string EvidenceConstruction = "evidence-v1";

    public static readonly string[] ReadTypes       = ["text", "number", "date", "time", "datetime", "duration"];
    public static readonly string[] FieldTypes      = [.. ReadTypes, "list", "estimate"];
    public static readonly string[] ListItemTypes   = ["text", "number", "date"];
    public static readonly string[] DurationUnits   = ["seconds", "minutes", "hours", "days", "weeks", "months", "years"];
    public static readonly string[] ForecastIntervals = ["step", "minute", "hour", "day", "week", "month", "quarter", "year"];

    public const string SystemPreamble = "Fill each field from the input with a value of its type. Text copies a span of the input. Numbers, dates, times, datetimes, and durations are read from the input or worked out from it. A list holds every matching value in input order. A field is not stated when the input does not determine it. Estimates predict a value inside the declared range.";
    public const string EvidenceSystemPreamble = "Fill each field with a value of its type, following its instructions and the question's scope. For document-specific extraction, use the supplied input and return not stated when the requested information is missing. Preserve exact text, names and numbers unless normalization or a derived answer is requested. General factual questions may use reliable prior knowledge unless the instructions restrict answers to the supplied evidence; return not stated when the answer cannot be determined reliably. A list holds every matching item in the requested order, including repeated items. Estimates and forecasts predict distributions over the declared range and supported below-range or above-range outcomes. Follow the requested units, time intervals and horizons.";

    [GeneratedRegex(@"^[A-Za-z_][A-Za-z0-9_.\-]{0,63}$")]
    private static partial Regex FieldNamePattern();

    public static string Type(JsonObject spec) => spec["type"]?.GetValue<string>() ?? throw new ArgumentException("A field needs a type");

    public static string? Str(JsonObject spec, string key) => spec[key] is JsonValue v && v.TryGetValue<string>(out var s) ? s : null;

    public static bool Bool(JsonObject spec, string key, bool fallback = false) => spec[key] is JsonValue v && v.TryGetValue<bool>(out var b) ? b : fallback;

    public static double? Number(JsonNode? node) => node is JsonValue v ? (v.TryGetValue<double>(out var d) ? d : v.TryGetValue<long>(out var l) ? l : v.TryGetValue<int>(out var i) ? i : v.TryGetValue<decimal>(out var m) ? (double)m : null) : null;

    public static string Instructions(JsonObject spec) => Str(spec, "instructions") ?? "";

    public static bool Nullable(JsonObject spec) => Bool(spec, "nullable", true);

    public static string ListItemName(string parent, int index)
    {
        var suffix = $".item{index}";
        if (parent.Length + suffix.Length <= 64) return parent + suffix;
        var digest = Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(parent)))[..8];
        return parent[..(64 - suffix.Length - 9)] + "_" + digest + suffix;
    }

    /// <summary>Python's <c>f"{value:.6g}"</c>-style bound formatting.</summary>
    public static string FormatBound(double value)
    {
        if (Math.Floor(value) == value && Math.Abs(value) < 1e15) return ((long)value).ToString(CultureInfo.InvariantCulture);
        return PythonFormat.G(value, 6);
    }

    public static string NumberOptions(JsonObject spec)
    {
        if (Bool(spec, "integer")) return ", integer";
        if (spec["decimals"] is JsonValue d) return $", {(int)Number(d)!} decimals";
        return "";
    }

    public static string DurationUnit(JsonObject spec)
    {
        var unit = Str(spec, "unit");
        return string.IsNullOrEmpty(unit) ? "seconds" : unit;
    }

    public static int? AllowedDecimals(JsonObject spec)
    {
        if (Bool(spec, "integer")) return 0;
        return spec["decimals"] is JsonValue d ? (int)Number(d)! : null;
    }

    public static double NullThreshold(JsonObject spec) => Number(spec["null_threshold"]) ?? DefaultNullThreshold;

    /// <summary>The one-line field description of the typed prompt (<c>schema.field_line</c>).</summary>
    public static string FieldLine(string name, JsonObject spec, bool preserveInstructions = false)
    {
        var kind = Type(spec);
        var unit = (spec["unit"] is JsonValue u ? u.ToString() : "").Trim();
        string head;
        if (kind == "estimate" && IsDateEstimate(spec))
        {
            head = $"estimate date, {Str(spec, "min")} to {Str(spec, "max")}";
            var granularity = DateGranularity(spec);
            if (granularity != "day") head += $", by {granularity}";
            else if (Number(spec["step"]) is { } step && step != 1) head += $", step {FormatBound(step)} days";
        }
        else if (kind == "estimate")
        {
            head = $"estimate{(unit.Length > 0 ? " " + unit : "")}, {FormatBound(Number(spec["min"])!.Value)} to {FormatBound(Number(spec["max"])!.Value)}, {Str(spec, "scale") ?? "linear"} scale";
            if (Number(spec["step"]) is { } step && step != 0) head += $", step {FormatBound(step)}";
        }
        else if (kind == "list")
        {
            head = $"list of {ItemsText(spec)}{NumberOptions(spec)}{(unit.Length > 0 ? " (" + unit + ")" : "")}";
        }
        else if (kind == "duration")
        {
            head = $"duration in {DurationUnit(spec)}{NumberOptions(spec)}";
        }
        else
        {
            head = $"{kind}{(kind == "number" ? NumberOptions(spec) : "")}{(unit.Length > 0 ? " (" + unit + ")" : "")}";
        }

        var instructions = Instructions(spec);
        if (!preserveInstructions) instructions = string.Join(' ', instructions.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
        return $"{name}: {head}." + (instructions.Length > 0 ? " " + instructions : "");
    }

    /// <summary>A list's <c>items</c> as Python's f-string shows it (a type name, or a dict repr for row items).</summary>
    public static string ItemsText(JsonObject spec) => spec["items"] switch
    {
        JsonValue v => v.ToString(),
        JsonNode n  => PythonRepr.Of(n),
        _           => "None",
    };

    public static string ForecastInstructions(string instructions, int step, string interval)
    {
        var what = string.Join(' ', instructions.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)).TrimEnd('.');
        if (what.Length == 0) what = "the series";
        var unit = interval == "step" ? "step" : interval;
        return $"Forecast {what} {step} {unit}{(step > 1 ? "s" : "")} after the last observation.";
    }

    /// <summary>Forecast fields become one estimate per step (<c>schema.expand_forecasts</c>).</summary>
    public static (List<(string Name, JsonObject Spec)> Fields, Dictionary<string, List<string>> Groups) ExpandForecasts(IEnumerable<(string Name, JsonObject Spec)> fields)
    {
        var all      = fields.ToList();
        var names    = all.Select(f => f.Name).ToHashSet();
        var expanded = new List<(string, JsonObject)>();
        var groups   = new Dictionary<string, List<string>>();
        foreach (var (name, spec) in all)
        {
            if (Str(spec, "type") != "forecast")
            {
                expanded.Add((name, spec));
                continue;
            }

            if (spec["horizon"] is not JsonValue h || !h.TryGetValue<int>(out var horizon) || h.GetValueKind() != System.Text.Json.JsonValueKind.Number || horizon < 1 || horizon > MaxForecastHorizon)
            {
                throw new ArgumentException($"forecast {name} needs an integer horizon from 1 to {MaxForecastHorizon}");
            }

            var interval = Str(spec, "interval") ?? "step";
            if (!ForecastIntervals.Contains(interval)) throw new ArgumentException($"forecast {name} has an unknown interval '{interval}'");
            groups[name] = [];
            for (int step = 1; step <= horizon; step++)
            {
                var stepName = $"{name}.{step}";
                if (names.Contains(stepName) || expanded.Any(e => e.Item1 == stepName)) throw new ArgumentException($"forecast {name} step {stepName} collides with another field");
                var child = new JsonObject { ["type"] = "estimate" };
                foreach (var (key, value) in spec)
                {
                    if (key is "type" or "horizon" or "interval" or "instructions") continue;
                    child[key] = value?.DeepClone();
                }

                child["instructions"] = ForecastInstructions(Instructions(spec), step, interval);
                expanded.Add((stepName, child));
                groups[name].Add(stepName);
            }
        }

        return (expanded, groups);
    }

    // --- estimates -------------------------------------------------------------------------------------------------

    public static bool IsDateEstimate(JsonObject spec) => Str(spec, "type") == "estimate" && spec["min"] is JsonValue v && v.GetValueKind() == System.Text.Json.JsonValueKind.String;

    public static string DateGranularity(JsonObject spec)
    {
        var step = Str(spec, "step");
        return step is "month" or "year" ? step : "day";
    }

    public static double DateIndex(string value, string granularity = "day")
    {
        var date = DateOnly.ParseExact(value, "yyyy-MM-dd", CultureInfo.InvariantCulture);
        return granularity switch
        {
            "month" => date.Year * 12 + date.Month - 1,
            "year"  => date.Year,
            _       => date.DayNumber + 1,  // Python's date.toordinal(): 0001-01-01 is 1.
        };
    }

    public static string IndexDate(double index, string granularity = "day")
    {
        var whole = (long)Math.Round(index, MidpointRounding.ToEven);
        return granularity switch
        {
            "month" => new DateOnly((int)(whole / 12), (int)(whole % 12) + 1, 1).ToString("yyyy-MM-dd", CultureInfo.InvariantCulture),
            "year"  => new DateOnly((int)whole, 1, 1).ToString("yyyy-MM-dd", CultureInfo.InvariantCulture),
            _       => DateOnly.FromDayNumber((int)whole - 1).ToString("yyyy-MM-dd", CultureInfo.InvariantCulture),
        };
    }

    public static (double Low, double High, string Scale) EstimateRange(JsonObject spec)
    {
        if (IsDateEstimate(spec))
        {
            var granularity = DateGranularity(spec);
            return (DateIndex(Str(spec, "min")!, granularity), DateIndex(Str(spec, "max")!, granularity), "linear");
        }

        return (Number(spec["min"])!.Value, Number(spec["max"])!.Value, Str(spec, "scale") ?? "linear");
    }

    public static double EstimateStep(JsonObject spec)
    {
        if (IsDateEstimate(spec)) return DateGranularity(spec) != "day" ? 1.0 : Number(spec["step"]) is { } s && s != 0 ? s : 1.0;
        return Number(spec["step"]) ?? 0.0;
    }

    public static double RawUnit(double value, double low, double high, string scale)
    {
        if (scale == "log") return value <= 0 ? -1.0 : (Math.Log(value) - Math.Log(low)) / (Math.Log(high) - Math.Log(low));
        return (value - low) / (high - low);
    }

    public static double FromUnit(double position, double low, double high, string scale)
    {
        position = Math.Min(1.0, Math.Max(0.0, position));
        var value = scale == "log"
            ? Math.Exp(Math.Log(low) + position * (Math.Log(high) - Math.Log(low)))
            : low + position * (high - low);
        return Math.Min(high, Math.Max(low, value));
    }

    private static (double First, double Last) GridBounds(double step, double low, double high)
    {
        var first = Math.Ceiling(low / step - 1e-9) * step;
        var last  = Math.Floor(high / step + 1e-9) * step;
        return (PythonFormat.Round12(first), PythonFormat.Round12(last));
    }

    public static double Snap(double value, double step, double low, double high)
    {
        var (first, last) = GridBounds(step, low, high);
        return PythonFormat.Round12(Math.Min(last, Math.Max(first, Math.Round(value / step, MidpointRounding.ToEven) * step)));
    }

    public static double SnapQuantile(double value, double step, double low, double high)
    {
        var (first, last) = GridBounds(step, low, high);
        return PythonFormat.Round12(Math.Min(last, Math.Max(first, Math.Ceiling((value - step / 2) / step - 1e-9) * step)));
    }

    /// <summary>A date estimate's numeric value as an ISO date; numbers unchanged.</summary>
    public static JsonNode EstimateValue(JsonObject spec, double number)
    {
        if (!IsDateEstimate(spec)) return JsonValue.Create(number);
        var (low, high, _) = EstimateRange(spec);
        return JsonValue.Create(IndexDate(Math.Min(Math.Max(number, low), high), DateGranularity(spec)))!;
    }

    public static string FormatTime(int hour, int minute, int second) => $"{hour:D2}:{minute:D2}:{second:D2}";

    /// <summary>The checks of <c>schema.validate_fields</c>.</summary>
    public static void ValidateFields(IReadOnlyList<(string Name, JsonObject Spec)> fields)
    {
        if (fields.Count == 0) throw new ArgumentException("record must declare at least one field");
        foreach (var (name, spec) in fields)
        {
            if (!FieldNamePattern().IsMatch(name)) throw new ArgumentException($"invalid field name '{name}'");
            var kind = Str(spec, "type");
            if (spec.ContainsKey("knowledge"))
            {
                if (spec["knowledge"] is not JsonValue k || k.GetValueKind() is not (System.Text.Json.JsonValueKind.True or System.Text.Json.JsonValueKind.False)) throw new ArgumentException($"field {name}: knowledge must be true or false");
                if (kind is not ("text" or "number") && !(kind == "list" && Str(spec, "items") is "text" or "number")) throw new ArgumentException($"field {name}: knowledge applies to text and number fields only");
            }

            if (kind == "compute")
            {
                if (!Nullable(spec) || new[] { "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "enum" }.Any(spec.ContainsKey)) throw new ArgumentException($"compute {name} does not support AR grammar constraints");
                kind = "number";
            }

            if (kind is null || !(FieldTypes.Contains(kind) || kind is "boolean" or "enum" or "object")) throw new ArgumentException($"field {name} has unknown type '{kind}'");
            if (spec.ContainsKey("null_threshold"))
            {
                if (kind is "estimate" or "list") throw new ArgumentException($"{kind} {name} does not take null_threshold");
                var threshold = Number(spec["null_threshold"]);
                if (threshold is null || spec["null_threshold"]!.GetValueKind() is System.Text.Json.JsonValueKind.True or System.Text.Json.JsonValueKind.False || !(threshold > 0 && threshold <= 1)) throw new ArgumentException($"field {name} needs null_threshold in (0, 1]");
            }

            var rowItems = spec["items"] is JsonObject items && Str(items, "type") == "object";
            if (kind == "list" && !rowItems && !ListItemTypes.Contains(Str(spec, "items"))) throw new ArgumentException($"list {name} needs items in (text, number, date)");
            if (kind == "duration" && !DurationUnits.Contains(DurationUnit(spec))) throw new ArgumentException($"duration {name} needs a unit in (seconds, minutes, hours, days, weeks, months, years)");
            var numeric = kind is "number" or "duration" || (kind == "list" && Str(spec, "items") == "number");
            if (!numeric && (spec.ContainsKey("integer") || spec.ContainsKey("decimals"))) throw new ArgumentException($"field {name}: integer and decimals apply to numbers and durations only");
            if (spec.ContainsKey("decimals"))
            {
                var decimals = spec["decimals"] is JsonValue d && d.TryGetValue<int>(out var di) ? di : -1;
                if (decimals < 0 || decimals > MaxDecimals) throw new ArgumentException($"field {name}: decimals must be an integer from 0 to {MaxDecimals}");
                if (Bool(spec, "integer") && decimals != 0) throw new ArgumentException($"field {name}: an integer field has 0 decimals");
            }

            if (kind == "estimate") ValidateEstimateRange(name, spec);
        }
    }

    private static void ValidateEstimateRange(string name, JsonObject spec)
    {
        try
        {
            var (low, high, scale) = EstimateRange(spec);
            if (IsDateEstimate(spec))
            {
                var step = DateGranularity(spec) == "day" && Number(spec["step"]) is { } s ? s : 1.0;
                if (spec["max"] is not JsonValue m || m.GetValueKind() != System.Text.Json.JsonValueKind.String || scale != "linear" || !(low < high)) throw new ArgumentException($"date estimate {name} has an invalid range");
                if (step != Math.Floor(step) || step < 1 || (high - low) / step < 1) throw new ArgumentException($"date estimate {name} has an invalid step");
                return;
            }

            if (!(double.IsFinite(low) && double.IsFinite(high) && low < high) || scale is not ("linear" or "log")) throw new ArgumentException($"field {name} has an invalid range");
            if (scale == "log" && low <= 0) throw new ArgumentException($"log field {name} needs a positive minimum");
            if (Number(spec["step"]) is { } numberStep && (!double.IsFinite(numberStep) || numberStep <= 0 || (high - low) / numberStep < 1 || (high - low) / numberStep > 1e6))
            {
                throw new ArgumentException($"estimate {name} has an invalid step");
            }
        }
        catch (Exception error) when (error is FormatException or InvalidOperationException or NullReferenceException)
        {
            throw new ArgumentException($"estimate {name} needs numeric min, max, and step", error);
        }
    }

    public static void ValidateReferenceDate(string? value)
    {
        if (value is null) return;
        if (!DateOnly.TryParseExact(value, "yyyy-MM-dd", CultureInfo.InvariantCulture, DateTimeStyles.None, out _)) throw new ArgumentException($"reference_date must be an ISO date, got '{value}'");
    }
}

/// <summary>Python number formatting the prompts and outputs depend on.</summary>
public static class PythonFormat
{
    /// <summary><c>f"{value:.{digits}g}"</c>.</summary>
    public static string G(double value, int digits)
    {
        if (value == 0) return "0";
        if (double.IsNaN(value)) return "nan";
        if (double.IsInfinity(value)) return value > 0 ? "inf" : "-inf";
        var exponent = (int)Math.Floor(Math.Log10(Math.Abs(value)));
        var rounded  = double.Parse(value.ToString("E" + (digits - 1), CultureInfo.InvariantCulture), CultureInfo.InvariantCulture);
        if (rounded != 0) exponent = (int)Math.Floor(Math.Log10(Math.Abs(rounded)));
        if (exponent < -4 || exponent >= digits)
        {
            var mantissa = value.ToString("E" + (digits - 1), CultureInfo.InvariantCulture);
            var parts    = mantissa.Split('E');
            var m        = parts[0].Contains('.') ? parts[0].TrimEnd('0').TrimEnd('.') : parts[0];
            var e        = int.Parse(parts[1], CultureInfo.InvariantCulture);
            return $"{m}e{(e < 0 ? "-" : "+")}{Math.Abs(e):D2}";
        }

        var text = value.ToString("F" + Math.Max(0, digits - 1 - exponent), CultureInfo.InvariantCulture);
        return text.Contains('.') ? text.TrimEnd('0').TrimEnd('.') : text;
    }

    /// <summary><c>float(f"{value:.12g}")</c>.</summary>
    public static double Round12(double value) => double.Parse(G(value, 12), CultureInfo.InvariantCulture);

    /// <summary>Python's <c>repr(float)</c> / <c>str(float)</c>: shortest round-trip, always with a decimal point or exponent.</summary>
    public static string Float(double value)
    {
        if (double.IsNaN(value)) return "NaN";
        if (double.IsInfinity(value)) return value > 0 ? "Infinity" : "-Infinity";
        var r = value.ToString("R", CultureInfo.InvariantCulture);
        if (r.Contains('E'))
        {
            var parts = r.Split('E');
            var e     = int.Parse(parts[1], CultureInfo.InvariantCulture);
            if (e >= -4 && e < 16) return ((decimal)value).ToString(CultureInfo.InvariantCulture) is var d && d.Contains('.') ? d : d + ".0";
            return $"{parts[0]}e{(e < 0 ? "-" : "+")}{Math.Abs(e):D2}";
        }

        return r.Contains('.') ? r : r + ".0";
    }
}

/// <summary>Python <c>repr</c>/<c>str</c> of JSON-like values (dicts, lists, strings), for prompts built with f-strings.</summary>
public static class PythonRepr
{
    public static string Of(JsonNode? node) => node switch
    {
        null => "None",
        JsonObject o => "{" + string.Join(", ", o.Select(p => Str(p.Key) + ": " + Of(p.Value))) + "}",
        JsonArray a  => "[" + string.Join(", ", a.Select(Of)) + "]",
        JsonValue v when v.GetValueKind() == System.Text.Json.JsonValueKind.String => Str(v.GetValue<string>()),
        JsonValue v when v.GetValueKind() == System.Text.Json.JsonValueKind.True   => "True",
        JsonValue v when v.GetValueKind() == System.Text.Json.JsonValueKind.False  => "False",
        JsonValue v => v.ToJsonString(),
    };

    public static string Str(string value)
    {
        var quote = value.Contains('\'') && !value.Contains('"') ? '"' : '\'';
        var builder = new StringBuilder().Append(quote);
        foreach (var c in value)
        {
            builder.Append(c switch
            {
                '\\' => "\\\\",
                '\n' => "\\n",
                '\r' => "\\r",
                '\t' => "\\t",
                _ when c == quote => "\\" + c,
                _ => c.ToString(),
            });
        }

        return builder.Append(quote).ToString();
    }
}
