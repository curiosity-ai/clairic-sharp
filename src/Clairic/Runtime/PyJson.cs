using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Clairic.Runtime;

/// <summary>
/// JSON written exactly as Python's <c>json.dumps</c> writes it, because the prompts embed field schemas and property
/// specs serialized that way: Python escaping (<c>\n</c>, <c>\u00XX</c>), Python float repr (<c>5000.0</c>,
/// <c>1e+16</c>), and the compact or default separators.
/// </summary>
public static class PyJson
{
    public static string Dumps(JsonNode? node, bool compact = false, bool ensureAscii = false)
    {
        var builder = new StringBuilder();
        Write(builder, node, compact ? "," : ", ", compact ? ":" : ": ", ensureAscii);
        return builder.ToString();
    }

    private static void Write(StringBuilder builder, JsonNode? node, string itemSeparator, string keySeparator, bool ensureAscii)
    {
        switch (node)
        {
            case null:
                builder.Append("null");
                break;
            case JsonObject obj:
                builder.Append('{');
                var first = true;
                foreach (var (key, value) in obj)
                {
                    if (!first) builder.Append(itemSeparator);
                    first = false;
                    String(builder, key, ensureAscii);
                    builder.Append(keySeparator);
                    Write(builder, value, itemSeparator, keySeparator, ensureAscii);
                }

                builder.Append('}');
                break;
            case JsonArray array:
                builder.Append('[');
                for (int i = 0; i < array.Count; i++)
                {
                    if (i > 0) builder.Append(itemSeparator);
                    Write(builder, array[i], itemSeparator, keySeparator, ensureAscii);
                }

                builder.Append(']');
                break;
            case JsonValue value:
                switch (value.GetValueKind())
                {
                    case JsonValueKind.String: String(builder, value.GetValue<string>(), ensureAscii); break;
                    case JsonValueKind.True:   builder.Append("true"); break;
                    case JsonValueKind.False:  builder.Append("false"); break;
                    case JsonValueKind.Null:   builder.Append("null"); break;
                    case JsonValueKind.Number: builder.Append(Number(value)); break;
                    default: throw new NotSupportedException(value.GetValueKind().ToString());
                }

                break;
        }
    }

    /// <summary>A JSON number as Python re-serializes it after <c>json.loads</c>: integers verbatim, floats by repr.</summary>
    public static string Number(JsonValue value)
    {
        if (value.TryGetValue<long>(out var integer) && !IsFloatLiteral(value)) return integer.ToString(CultureInfo.InvariantCulture);
        if (value.TryGetValue<JsonElement>(out var element))
        {
            var raw = element.GetRawText();
            if (!IsFloatText(raw)) return raw.TrimStart('+');
            return FloatRepr(double.Parse(raw, CultureInfo.InvariantCulture));
        }

        if (value.TryGetValue<double>(out var d)) return FloatRepr(d);
        if (value.TryGetValue<decimal>(out var m)) return m == decimal.Truncate(m) && !IsFloatLiteral(value) ? m.ToString("0", CultureInfo.InvariantCulture) : FloatRepr((double)m);
        return value.ToJsonString();
    }

    private static bool IsFloatLiteral(JsonValue value)
        => value.TryGetValue<JsonElement>(out var element) ? IsFloatText(element.GetRawText()) : value.TryGetValue<double>(out _) && !value.TryGetValue<long>(out _) || value.GetValue<object>() is double or float;

    private static bool IsFloatText(string raw) => raw.Contains('.') || raw.Contains('e') || raw.Contains('E');

    /// <summary>Python's <c>repr(float)</c>.</summary>
    public static string FloatRepr(double value)
    {
        if (double.IsNaN(value)) return "NaN";
        if (double.IsPositiveInfinity(value)) return "Infinity";
        if (double.IsNegativeInfinity(value)) return "-Infinity";
        if (value == 0) return double.IsNegative(value) ? "-0.0" : "0.0";

        // Shortest round-trip digits and decimal exponent.
        var text = Math.Abs(value).ToString("R", CultureInfo.InvariantCulture);
        var e    = 0;
        if (text.IndexOf('E') is var mark and >= 0)
        {
            e    = int.Parse(text[(mark + 1)..], CultureInfo.InvariantCulture);
            text = text[..mark];
        }

        var point     = text.IndexOf('.');
        var intPart   = point < 0 ? text : text[..point];
        var all       = intPart + (point < 0 ? "" : text[(point + 1)..]);
        var nonZero   = all.TakeWhile(c => c == '0').Count();
        var digits    = all[nonZero..];
        var exponent  = e + (intPart.Length - 1 - nonZero);
        digits = digits.TrimEnd('0');
        if (digits.Length == 0) digits = "0";
        var sign = value < 0 ? "-" : "";
        if (exponent >= 16 || exponent < -4)
        {
            var mantissa = digits.Length > 1 ? digits[0] + "." + digits[1..] : digits;
            return $"{sign}{mantissa}e{(exponent < 0 ? "-" : "+")}{Math.Abs(exponent):D2}";
        }

        if (exponent >= 0)
        {
            var integerDigits = exponent + 1;
            var whole = digits.Length <= integerDigits ? digits + new string('0', integerDigits - digits.Length) : digits[..integerDigits];
            var frac  = digits.Length <= integerDigits ? "0" : digits[integerDigits..];
            return $"{sign}{whole}.{frac}";
        }

        return $"{sign}0.{new string('0', -exponent - 1)}{digits}";
    }

    private static void String(StringBuilder builder, string value, bool ensureAscii)
    {
        builder.Append('"');
        foreach (var c in value)
        {
            switch (c)
            {
                case '"':  builder.Append("\\\""); break;
                case '\\': builder.Append("\\\\"); break;
                case '\n': builder.Append("\\n"); break;
                case '\r': builder.Append("\\r"); break;
                case '\t': builder.Append("\\t"); break;
                case '\b': builder.Append("\\b"); break;
                case '\f': builder.Append("\\f"); break;
                default:
                    if (c < 0x20 || (ensureAscii && c > 0x7E)) builder.Append("\\u").Append(((int)c).ToString("x4", CultureInfo.InvariantCulture));
                    else builder.Append(c);
                    break;
            }
        }

        builder.Append('"');
    }
}
