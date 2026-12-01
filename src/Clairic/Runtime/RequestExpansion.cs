using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace Clairic.Runtime;

/// <summary>
/// Turns a request's public fields into the record the encoder reads (<c>backend.expand_request</c> and the field
/// rewrites that run before it): validation, forecast expansion, date-role guidance, list items as fields,
/// explicit temporal reads and source-only number reads.
/// </summary>
public static partial class RequestExpansion
{
    public const string DateGuidance = "Follow field instructions. Match the requested date role; null if unavailable.";

    // --- contracts.validate_public_fields --------------------------------------------------------------------------

    private static readonly string[] Common  = ["type", "instructions", "nullable"];
    private static readonly string[] Numeric = ["integer", "decimals", "unit"];
    private static readonly string[] GrammarNumber = ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "enum"];
    private static readonly Dictionary<string, string[]> Options = new()
    {
        ["text"]     = ["knowledge", "minLength", "maxLength", "pattern", "enum"],
        ["number"]   = [.. Numeric, .. GrammarNumber, "knowledge", "source_only"],
        ["compute"]  = [.. Numeric, "null_threshold"],
        ["date"]     = ["null_threshold", "source_only"],
        ["time"]     = ["null_threshold", "source_only"],
        ["datetime"] = ["null_threshold", "source_only"],
        ["duration"] = [.. Numeric, "null_threshold"],
        ["boolean"]  = [],
        ["enum"]     = ["enum"],
        ["object"]   = ["properties"],
        ["list"]     = ["items", "max_items", "knowledge", "source_only", .. Numeric, "enum"],
        ["estimate"] = ["min", "max", "scale", "step", "unit"],
        ["forecast"] = ["min", "max", "scale", "step", "unit", "horizon", "interval"],
    };

    public static void ValidatePublicFields(FieldMap fields)
    {
        foreach (var (name, spec) in fields)
        {
            var kind = FieldSchema.Str(spec, "type");
            if (kind is null || !Options.TryGetValue(kind, out var allowed)) throw new ArgumentException($"field {name}: unknown field type");
            var unknown = spec.Select(p => p.Key).Except(Common).Except(allowed).OrderBy(k => k, StringComparer.Ordinal).ToList();
            if (unknown.Count > 0) throw new ArgumentException($"field {name}: unknown options [{string.Join(", ", unknown.Select(u => "'" + u + "'"))}]");
            if (spec.ContainsKey("instructions") && spec["instructions"]?.GetValueKind() != JsonValueKind.String) throw new ArgumentException($"field {name}: instructions must be a string");
            if (spec.ContainsKey("nullable") && spec["nullable"]?.GetValueKind() is not (JsonValueKind.True or JsonValueKind.False)) throw new ArgumentException($"field {name}: nullable must be true or false");
            if (spec.ContainsKey("source_only"))
            {
                if (spec["source_only"]?.GetValueKind() is not (JsonValueKind.True or JsonValueKind.False)) throw new ArgumentException($"field {name}: source_only must be true or false");
                if (kind == "list" && FieldSchema.Str(spec, "items") is not ("date" or "number")) throw new ArgumentException($"field {name}: source_only lists require date or number items");
                if (FieldSchema.Bool(spec, "source_only") && spec.ContainsKey("null_threshold")) throw new ArgumentException($"field {name}: source_only does not support typed null_threshold");
                if (FieldSchema.Bool(spec, "source_only") && FieldSchema.Bool(spec, "knowledge")) throw new ArgumentException($"field {name}: source_only cannot permit knowledge answers");
            }

            if (spec.ContainsKey("enum") && (spec["enum"] is not JsonArray values || values.Count == 0)) throw new ArgumentException($"field {name}: enum must be a nonempty array");
            if (kind == "enum" && !spec.ContainsKey("enum")) throw new ArgumentException($"field {name}: enum values are required");
            if (kind == "object")
            {
                if (spec["properties"] is not JsonObject properties || properties.Count == 0) throw new ArgumentException($"field {name}: object properties are required");
                if (properties.Any(p => p.Value is not JsonObject child || FieldSchema.Str(child, "type") is not ("text" or "number" or "boolean" or "enum"))) throw new ArgumentException($"field {name}: row properties must be text, number, boolean or enum");
                if (properties.Any(p => FieldSchema.Bool((JsonObject)p.Value!, "source_only"))) throw new ArgumentException($"field {name}: source_only is supported on scalar numbers and number lists, not row properties");
                var children = new FieldMap(properties.Select(p => (p.Key, (JsonObject)p.Value!)));
                ValidatePublicFields(children);
                FieldSchema.ValidateFields(children);
            }

            if (kind == "list")
            {
                if (!spec.ContainsKey("items")) throw new ArgumentException($"list {name}: items are required");
                var child = ItemSpec(spec);
                if (spec["items"] is JsonObject && FieldSchema.Str(child, "type") != "object") throw new ArgumentException($"list {name}: structured items must be objects");
                if (FieldSchema.Str(child, "type") == "object")
                {
                    ValidatePublicFields(new FieldMap([(name + "[]", child)]));
                    if (spec.Select(p => p.Key).Intersect([.. Numeric, "knowledge", "enum"]).Any()) throw new ArgumentException($"list {name}: put numeric or knowledge options on row properties");
                }

                if (spec.ContainsKey("max_items") && (spec["max_items"] is not JsonValue m || !m.TryGetValue<int>(out var max) || m.GetValueKind() != JsonValueKind.Number || max < 0)) throw new ArgumentException($"list {name}: max_items must be a nonnegative integer");
            }
        }
    }

    public static JsonObject ItemSpec(JsonObject spec) => spec["items"] is JsonObject item
        ? (JsonObject)item.DeepClone()
        : new JsonObject { ["type"] = spec["items"]?.GetValue<string>() };

    // --- printed_temporal ------------------------------------------------------------------------------------------

    public const string TemporalCopyInstruction = " Copy only a date or time explicitly printed for this exact requested role. Return null if this role has no printed date or time. Do not use invoice or due dates for service or billing period boundaries. Do not infer a period from its duration. Copy the requested date or time exactly as printed, including AM or PM when present. Preserve every digit. Do not normalize or convert the value. Return null only if the requested value is absent.";

    [GeneratedRegex(@"\b(?:print\w*|explicit\w*|verbatim|shown)\b", RegexOptions.IgnoreCase)]
    private static partial Regex TemporalLiteral();

    [GeneratedRegex(@"\b(?:calculat\w*|comput\w*|deriv\w*|infer\w*|after|before|ago|next|previous|following|prior|add|subtract|plus|minus|earlier|later|offset|duration|terms)\b|\bnet\s*\d+\b|\b(?:first|last)\s+day\s+of\b", RegexOptions.IgnoreCase)]
    private static partial Regex TemporalDerived();

    [GeneratedRegex(@"\b(?:invoice|billing|service|subscription|document|receipt)\b", RegexOptions.IgnoreCase)]
    private static partial Regex DocumentDate();

    private static readonly string[] DateRoles = ["invoice_date", "due_date", "period_start", "period_end", "start_date", "end_date"];

    /// <summary><c>printed_temporal.explicit_fields</c>: dates the instructions ask to be copied as printed become source-only.</summary>
    public static FieldMap ExplicitTemporalFields(FieldMap fields)
    {
        var result = new FieldMap();
        foreach (var (name, spec) in fields)
        {
            var type     = FieldSchema.Str(spec, "type");
            var dateList = type == "list" && FieldSchema.Str(spec, "items") == "date";
            if ((type is not ("date" or "time" or "datetime") && !dateList) || spec.ContainsKey("source_only") || spec.ContainsKey("null_threshold") || FieldSchema.Bool(spec, "knowledge"))
            {
                result.Add((name, spec));
                continue;
            }

            var instructions = FieldSchema.Instructions(spec);
            var role = DateRoles.Contains(name.ToLowerInvariant()) && DocumentDate().IsMatch(instructions);
            if ((TemporalLiteral().IsMatch(instructions) || role) && !TemporalDerived().IsMatch(instructions))
            {
                var copy = (JsonObject)spec.DeepClone();
                copy["source_only"] = true;
                result.Add((name, copy));
            }
            else
            {
                result.Add((name, spec));
            }
        }

        return result;
    }

    /// <summary><c>printed_temporal.prepare</c>: source-only temporal fields become text reads, normalized afterwards.</summary>
    private static void PrepareTemporal(FieldMap fields, Dictionary<string, string> kinds)
    {
        for (int i = 0; i < fields.Count; i++)
        {
            var (name, spec) = fields[i];
            if (!FieldSchema.Bool(spec, "source_only")) continue;
            var type = FieldSchema.Type(spec);
            if (type == "list" && FieldSchema.Str(spec, "items") == "date")
            {
                spec["items"] = "text";
                spec["instructions"] = FieldSchema.Instructions(spec) + TemporalCopyInstruction;
                continue;
            }

            if (type is not ("date" or "time" or "datetime")) continue;
            kinds[name] = type;
            fields[i] = (name, new JsonObject
            {
                ["type"]         = "text",
                ["nullable"]     = FieldSchema.Nullable(spec),
                ["instructions"] = FieldSchema.Instructions(spec) + TemporalCopyInstruction,
            });
        }
    }

    // --- printed_numbers (scalar and list reads) --------------------------------------------------------------------

    public const string NumberCopyInstruction = " Copy the complete requested number exactly as printed, including every digit, currency symbol, grouping separator, sign or parentheses. Do not calculate, normalize or round. Return null only if this requested value is absent.";

    private static void PrepareNumbers(FieldMap fields, Dictionary<string, JsonObject> contracts)
    {
        for (int i = 0; i < fields.Count; i++)
        {
            var (name, spec) = fields[i];
            var type = FieldSchema.Type(spec);
            if (type == "number" && FieldSchema.Bool(spec, "source_only"))
            {
                contracts[name] = spec;
                fields[i] = (name, new JsonObject
                {
                    ["type"]         = "text",
                    ["nullable"]     = FieldSchema.Nullable(spec),
                    ["instructions"] = FieldSchema.Instructions(spec) + NumberCopyInstruction,
                });
            }
            else if (type == "list" && FieldSchema.Bool(spec, "source_only") && FieldSchema.Str(spec, "items") == "number")
            {
                var copy = (JsonObject)spec.DeepClone();
                copy["items"] = "text";
                copy["instructions"] = FieldSchema.Instructions(spec) + NumberCopyInstruction;
                fields[i] = (name, copy);
            }
        }
    }

    // --- financial_scope --------------------------------------------------------------------------------------------

    private const string TaxInstruction     = " A separately printed tax row is present even when its amount is zero or negative, including a tax refund. Copy every matching printed tax row. Do not return null or end the list while a matching printed tax row remains.";
    private const string ServiceInstruction = " Use the row's own printed label. Include an ordinary billed product or service charge. Exclude a row whose own label identifies it as a separately printed tax, fee, surcharge, subtotal, total or payment. A neighboring fee or tax does not exclude an otherwise eligible service row.";

    private static FieldMap FinancialScope(FieldMap fields, bool hasMedia)
    {
        if (hasMedia) return fields;
        var result = new FieldMap();
        foreach (var (name, spec) in fields)
        {
            if (FieldSchema.Str(spec, "type") != "list" || spec["items"] is not JsonObject item || FieldSchema.Str(item, "type") != "object" || item["properties"] is not JsonObject properties)
            {
                result.Add((name, spec));
                continue;
            }

            var children = properties.Select(p => p.Value as JsonObject).ToList();
            if (children.Count != 2 || children.Any(c => c is null) || children.Count(c => FieldSchema.Str(c!, "type") == "number") != 1
                || children.Count(c => FieldSchema.Str(c!, "type") == "text") != 1 || FieldSchema.Bool(spec, "knowledge") || children.Any(c => FieldSchema.Bool(c!, "knowledge")))
            {
                result.Add((name, spec));
                continue;
            }

            var instructions = FieldSchema.Instructions(spec);
            var positive     = Regex.Split(instructions, @"[.\n]|\bExclude\b", RegexOptions.IgnoreCase)[0];
            var copy         = (JsonObject)spec.DeepClone();
            if (Regex.IsMatch(positive, @"^\s*Only\b[^.\n]*\btax(?:es)?\b[^.\n]*\brows\b", RegexOptions.IgnoreCase)
                && !Regex.IsMatch(positive, @"\b(?:fees?|products?|services?|goods|summar\w*|calculat\w*|group\w*)\b", RegexOptions.IgnoreCase))
            {
                copy["instructions"] = instructions + TaxInstruction;
            }
            else if (Regex.IsMatch(positive, @"^\s*Only\s+billed\b[^.\n]*\brows\b", RegexOptions.IgnoreCase)
                && Regex.IsMatch(positive, @"\b(?:goods|products?|services?)\b", RegexOptions.IgnoreCase)
                && !Regex.IsMatch(positive, @"\b(?:tax(?:es)?|fees?|surcharges?|summar\w*|calculat\w*|group\w*|deduplicat\w*|aggregat\w*|combin\w*|normaliz\w*)\b", RegexOptions.IgnoreCase)
                && Regex.IsMatch(instructions, @"\bExclude\b[^.\n]*\b(?:fees?|surcharges?)\b", RegexOptions.IgnoreCase))
            {
                copy["instructions"] = instructions + ServiceInstruction;
            }

            result.Add((name, copy));
        }

        return result;
    }

    // --- lists.list_query_budget ------------------------------------------------------------------------------------

    [GeneratedRegex(@"\b(?:(?:extract|list|return|split|read)\s+(?:(?:the|of)\s+)?|(?:each|every|all|individual|separate)\s+)(?:(?:single|individual)\s+)?(?:characters?|letters?|digits?|symbols?)\b", RegexOptions.IgnoreCase)]
    private static partial Regex CharacterListRequest();

    /// <summary>How many item queries a list gets: max_items + 1, or one more than the units the state could hold.</summary>
    public static int ListQueryBudget(string text, JsonObject spec)
    {
        if (spec.ContainsKey("max_items")) return spec["max_items"]!.GetValue<int>() + 1;
        var instructions = FieldSchema.Instructions(spec);
        foreach (Match match in CharacterListRequest().Matches(instructions))
        {
            var before = instructions[Math.Max(0, match.Index - 25)..match.Index];
            if (!Regex.IsMatch(before, @"\b(?:preserv\w*|keep|retain\w*|including|with)\s*$", RegexOptions.IgnoreCase)) return text.Count(c => !char.IsWhiteSpace(c)) + 1;
        }

        var lines   = PythonText.SplitLines(text).Where(l => l.Trim().Length > 0).ToList();
        var rowList = Regex.IsMatch(instructions, @"\b(?:rows?|top to bottom|line items?|item lines?|receipt order|printed row order)\b", RegexOptions.IgnoreCase)
            || (Regex.IsMatch(instructions, @"\b(?:receipt|invoice|table)\b", RegexOptions.IgnoreCase) && Regex.IsMatch(instructions, @"\b(?:items?|products?|quantit\w*|prices?|amounts?|names?)\b", RegexOptions.IgnoreCase));
        if (rowList && lines.Count > 1) return lines.Count + 1;
        return Regex.Matches(text, @"\w+|[^\w\s]").Count + 1;
    }

    // --- expand_request ----------------------------------------------------------------------------------------------

    /// <summary>The record the encoder reads, from a validated request's fields.</summary>
    public static ExtractionRecord Expand(string state, FieldMap requested, string? referenceDate, bool hasMedia)
    {
        ValidatePublicFields(requested);
        var (expandedForecasts, forecasts) = FieldSchema.ExpandForecasts(FinancialScope(requested, hasMedia));
        var fields = new FieldMap(expandedForecasts.Select(f => (f.Name, (JsonObject)f.Spec.DeepClone())));
        FieldSchema.ValidateFields(fields);
        FieldSchema.ValidateReferenceDate(referenceDate);

        foreach (var (_, spec) in fields)
        {
            if (FieldSchema.Str(spec, "type") != "date") continue;
            var instructions = FieldSchema.Instructions(spec);
            spec["instructions"] = (instructions.Length > 0 ? instructions + "\n" : "") + DateGuidance;
        }

        var annotations = new Dictionary<string, ListAnnotation>(StringComparer.Ordinal);
        foreach (var (name, spec) in fields.ToList())
        {
            if (FieldSchema.Str(spec, "type") != "list") continue;
            var budget = hasMedia && !spec.ContainsKey("max_items") ? FieldSchema.MaxListItems + 1 : ListQueryBudget(state, spec);
            var item   = ItemSpec(spec);
            var queries = new List<string>();
            for (int index = 1; index <= budget; index++)
            {
                var child = FieldSchema.ListItemName(name, index);
                if (fields.Contains(child)) throw new ArgumentException("Generated list field conflicts with " + child);
                var childSpec = new JsonObject();
                foreach (var (key, value) in spec)
                {
                    if (key is "type" or "items" or "instructions" or "max_items") continue;
                    childSpec[key] = value?.DeepClone();
                }

                foreach (var (key, value) in item) childSpec[key] = value?.DeepClone();
                childSpec["type"] = item["type"]?.DeepClone();
                childSpec["instructions"] = $"Item {index} of {name}, following requested order and duplicate policy. {FieldSchema.Instructions(spec)} Return null if this item does not exist.".Trim();
                var itemType = FieldSchema.Str(item, "type");
                if (itemType is "text" or "number" or "object")
                {
                    childSpec["nullable"] = true;
                    if (childSpec["enum"] is JsonArray values && !values.Any(v => v is null)) values.Add(null);
                }

                fields.Add((child, childSpec));
                annotations[child] = new ListAnnotation(name, index, null);
                queries.Add(child);
            }

            annotations[name] = new ListAnnotation(null, 0, queries);
        }

        var temporal = new Dictionary<string, string>(StringComparer.Ordinal);
        PrepareTemporal(fields, temporal);
        var numbers = new Dictionary<string, JsonObject>(StringComparer.Ordinal);
        PrepareNumbers(fields, numbers);

        var record = new ExtractionRecord { Input = state, Fields = fields, ReferenceDate = referenceDate, Forecasts = forecasts, HasMedia = hasMedia };
        foreach (var (key, value) in annotations) record.Annotations[key] = value;
        foreach (var (key, value) in temporal) record.PrintedTemporal[key] = value;
        foreach (var (key, value) in numbers) record.PrintedNumbers[key] = value;
        return record;
    }
}

/// <summary>Python string behaviour the runtime relies on.</summary>
public static class PythonText
{
    /// <summary><c>str.splitlines()</c>.</summary>
    public static List<string> SplitLines(string text)
    {
        var lines = new List<string>();
        int start = 0;
        for (int i = 0; i < text.Length; i++)
        {
            var c = text[i];
            if (c is '\n' or '\r' or '\v' or '\f' or '\x1c' or '\x1d' or '\x1e' or '\x85' or '\u2028' or '\u2029')
            {
                lines.Add(text[start..i]);
                if (c == '\r' && i + 1 < text.Length && text[i + 1] == '\n') i++;
                start = i + 1;
            }
        }

        if (start < text.Length) lines.Add(text[start..]);
        return lines;
    }

    /// <summary><c>str.split()</c> joined by single spaces.</summary>
    public static string CollapseSpaces(string text) => string.Join(' ', text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
}
