using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Clairic.Generation;
using Clairic.Text;

namespace Clairic.Runtime;

/// <summary>
/// Turns a generation into a field answer (<c>backend.scalar_result</c>): parse and validate the JSON value, require
/// a grounded literal where grounding applies, round numbers, and score it — sequence confidence and the
/// first-step probability of <c>null</c>, both under the grammar mask.
/// </summary>
public static class ScalarResult
{
    public static JsonObject From(
        GenerationResult  result,
        JsonObject        spec,
        QwenTokenizer     tokenizer,
        int               eos,
        int               nullToken,
        string?           source,
        SourceGrounding?  evidence,
        SourceGrounding?  provenance)
    {
        var complete = result.Stopped && result.OutputIds.Count > 0 && result.OutputIds[^1] == eos;
        var ids      = complete ? result.OutputIds.Take(result.OutputIds.Count - 1).ToList() : result.OutputIds;
        var raw      = tokenizer.Decode(ids).Trim();

        JsonNode? value = null;
        var valid = false;
        int[]? span = null;
        string? failure = null;
        if (complete)
        {
            try
            {
                var parsed  = ParseStrict(raw);
                var literal = parsed.Literal;
                value = parsed.Value;
                if (!JsonSchemaCheck.IsValid(ArPrompts.Schema(spec), value)) throw new FormatException("schema");
                if (value is not null && evidence is not null)
                {
                    var (found, where) = evidence.Span(value, evidence.NormalizeWhitespace ? spec : null, literal);
                    span = where;
                    if (!found)
                    {
                        failure = "not_in_source";
                        throw new FormatException("AR extraction is not a literal source value");
                    }
                }

                if (value is not null && FieldSchema.Type(spec) == "number" && FieldSchema.AllowedDecimals(spec) is not null)
                {
                    value = ArPrompts.NormalizeNumber(literal, spec);
                    if (!JsonSchemaCheck.IsValid(ArPrompts.Schema(spec), value)) throw new FormatException("schema");
                }

                if (value is JsonObject row && FieldSchema.Type(spec) == "object")
                {
                    var normalized = new JsonObject();
                    foreach (var (name, childNode) in (JsonObject)spec["properties"]!)
                    {
                        var child = (JsonObject)childNode!;
                        normalized[name] = FieldSchema.Type(child) == "number" && row[name] is JsonValue number
                            ? ArPrompts.NormalizeNumber(decimal.Parse(number.ToJsonString(), NumberStyles.Float, CultureInfo.InvariantCulture), child)
                            : row[name]?.DeepClone();
                    }

                    value = normalized;
                    if (!JsonSchemaCheck.IsValid(ArPrompts.Schema(spec), value)) throw new FormatException("schema");
                }

                valid = true;
            }
            catch (Exception error) when (error is FormatException or JsonException or OverflowException or InvalidOperationException)
            {
                value = null;
            }
        }

        var prediction = new JsonObject
        {
            ["value"]    = value?.DeepClone(),
            ["valid"]    = valid,
            ["complete"] = complete,
            ["decoder"]  = ArPrompts.Version,
            ["tokens"]   = result.OutputIds.Count,
            ["raw"]      = raw,
            ["span"]     = valid && span is not null ? new JsonArray(span[0], span[1]) : null,
        };
        if (failure is not null) prediction["failure_reason"] = failure;
        if (valid && evidence is not null && value is not null)
        {
            prediction["grounding_method"] = "literal_source";
            if (span is not null) prediction["span_method"] = "unique_literal_match";
            if (evidence.NormalizeWhitespace && value is JsonValue s && s.GetValueKind() == JsonValueKind.String && !evidence.Text.Contains(s.GetValue<string>(), StringComparison.Ordinal))
            {
                prediction["grounding_method"] = "whitespace_normalized_source";
                if (span is not null) prediction["span_method"] = "unique_whitespace_normalized_match";
            }
        }

        if (!FieldSchema.Nullable(spec))
        {
            prediction["p_null"]        = 0.0;
            prediction["p_null_method"] = "schema_disallows_null";
        }
        else if (result.FirstScores.TryGetValue(nullToken, out var nullScore))
        {
            prediction["p_null"]        = Math.Exp(Math.Min(0.0, nullScore));
            prediction["p_null_method"] = "ar_first_token_null_probability";
        }

        if (valid && result.TokenLogProbs.Count > 0)
        {
            var logProbability = result.TokenLogProbs.Sum();
            prediction["confidence"]        = Math.Exp(Math.Min(0.0, logProbability));
            prediction["log_probability"]   = logProbability;
            prediction["confidence_method"] = "ar_sequence_probability";
        }
        else if (!valid)
        {
            prediction["confidence"] = 0.0;
        }

        if (valid && evidence is null && provenance is not null && value is not null && FieldSchema.Type(spec) == "number")
        {
            var (found, where) = provenance.Span(value, literal: ParseStrict(raw).Literal);
            if (found && where is not null)
            {
                prediction["span"]        = new JsonArray(where[0], where[1]);
                prediction["span_method"] = "unique_literal_match";
            }
        }

        if (valid && evidence is null && value is JsonValue text && text.GetValueKind() == JsonValueKind.String && text.GetValue<string>().Length > 0 && !string.IsNullOrEmpty(source))
        {
            var needle = text.GetValue<string>();
            var start  = source.IndexOf(needle, StringComparison.Ordinal);
            if (start >= 0 && source.IndexOf(needle, start + 1, StringComparison.Ordinal) < 0)
            {
                prediction["span"]        = new JsonArray(start, start + needle.Length);
                prediction["span_method"] = "unique_literal_match";
            }
        }

        return prediction;
    }

    /// <summary>
    /// <c>json.loads</c> rejecting NaN/Infinity: the value as Python would hold it (ints as ints, floats as floats) and,
    /// for a number, its exact decimal literal.
    /// </summary>
    public static (JsonNode? Value, decimal? Literal) ParseStrict(string raw)
    {
        using var document = JsonDocument.Parse(raw, new JsonDocumentOptions { AllowTrailingCommas = false, CommentHandling = JsonCommentHandling.Disallow });
        var value = Convert(document.RootElement);
        decimal? literal = document.RootElement.ValueKind == JsonValueKind.Number
            ? decimal.Parse(document.RootElement.GetRawText(), NumberStyles.Float, CultureInfo.InvariantCulture)
            : null;
        return (value, literal);
    }

    private static JsonNode? Convert(JsonElement element) => element.ValueKind switch
    {
        JsonValueKind.Null   => null,
        JsonValueKind.True   => JsonValue.Create(true),
        JsonValueKind.False  => JsonValue.Create(false),
        JsonValueKind.String => JsonValue.Create(element.GetString()),
        JsonValueKind.Number => element.GetRawText() is var text && (text.Contains('.') || text.Contains('e') || text.Contains('E'))
            ? JsonValue.Create(double.Parse(text, CultureInfo.InvariantCulture))
            : long.TryParse(element.GetRawText(), out var l) ? JsonValue.Create(l) : JsonValue.Create(double.Parse(element.GetRawText(), CultureInfo.InvariantCulture)),
        JsonValueKind.Array  => new JsonArray(element.EnumerateArray().Select(Convert).ToArray()),
        JsonValueKind.Object => Object(element),
        _ => throw new FormatException(),
    };

    private static JsonObject Object(JsonElement element)
    {
        var result = new JsonObject();
        foreach (var property in element.EnumerateObject()) result[property.Name] = Convert(property.Value);
        return result;
    }
}

/// <summary>The subset of JSON Schema 2020-12 the field schemas use, with jsonschema's semantics.</summary>
public static class JsonSchemaCheck
{
    public static bool IsValid(JsonObject schema, JsonNode? value)
    {
        if (schema["enum"] is JsonArray values && !values.Any(v => JsonEquals(v, value))) return false;
        if (schema["type"] is { } type)
        {
            var types = type is JsonArray array ? array.Select(t => t!.GetValue<string>()).ToList() : [type.GetValue<string>()];
            if (!types.Any(t => HasType(t, value))) return false;
        }

        switch (value)
        {
            case JsonValue v when v.GetValueKind() == JsonValueKind.String:
                var text   = v.GetValue<string>();
                var length = text.EnumerateRunes().Count();
                if (FieldSchema.Number(schema["minLength"]) is { } min && length < min) return false;
                if (FieldSchema.Number(schema["maxLength"]) is { } max && length > max) return false;
                if (FieldSchema.Str(schema, "pattern") is { } pattern && !Regex.IsMatch(text, pattern)) return false;
                break;
            case JsonValue v when v.GetValueKind() == JsonValueKind.Number:
                var number = v.GetValue<object>() is long l ? l : v.GetValue<double>();
                if (FieldSchema.Number(schema["minimum"]) is { } minimum && number < minimum) return false;
                if (FieldSchema.Number(schema["maximum"]) is { } maximum && number > maximum) return false;
                if (FieldSchema.Number(schema["exclusiveMinimum"]) is { } exclusiveMinimum && number <= exclusiveMinimum) return false;
                if (FieldSchema.Number(schema["exclusiveMaximum"]) is { } exclusiveMaximum && number >= exclusiveMaximum) return false;
                break;
            case JsonObject obj:
                if (schema["properties"] is JsonObject properties)
                {
                    foreach (var (name, child) in properties)
                    {
                        if (obj.ContainsKey(name) && !IsValid((JsonObject)child!, obj[name])) return false;
                    }

                    if (schema["additionalProperties"] is JsonValue additional && additional.GetValueKind() == JsonValueKind.False && obj.Any(p => !properties.ContainsKey(p.Key))) return false;
                }

                if (schema["required"] is JsonArray required && required.Any(r => !obj.ContainsKey(r!.GetValue<string>()))) return false;
                break;
        }

        return true;
    }

    private static bool HasType(string type, JsonNode? value) => type switch
    {
        "null"    => value is null,
        "boolean" => value is JsonValue b && b.GetValueKind() is JsonValueKind.True or JsonValueKind.False,
        "string"  => value is JsonValue s && s.GetValueKind() == JsonValueKind.String,
        "number"  => value is JsonValue n && n.GetValueKind() == JsonValueKind.Number,
        "integer" => value is JsonValue i && i.GetValueKind() == JsonValueKind.Number && (i.GetValue<object>() is long || Math.Floor(i.GetValue<double>()) == i.GetValue<double>()),
        "object"  => value is JsonObject,
        "array"   => value is JsonArray,
        _         => false,
    };

    private static bool JsonEquals(JsonNode? a, JsonNode? b)
    {
        if (a is null || b is null) return a is null && b is null;
        if (a.GetValueKind() == JsonValueKind.Number && b.GetValueKind() == JsonValueKind.Number) return FieldSchema.Number(a) == FieldSchema.Number(b);
        return JsonNode.DeepEquals(a, b);
    }
}
