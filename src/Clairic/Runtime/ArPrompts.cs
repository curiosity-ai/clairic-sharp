using System.Text.Json.Nodes;

namespace Clairic.Runtime;

/// <summary>The autoregressive field prompts and their output schemas (clairic_runtime/ar.py).</summary>
public static class ArPrompts
{
    public const string Version                = "parallel-ar-json-scalar-v1";
    public const string Eos                    = "<|im_end|>";
    public const string ExtractionInstruction  = "Extract the requested value from the supplied input, following the field instructions and scope.";
    public const string MediaEvidenceInstruction = "The attached images are the document pages and contain extraction evidence. Use all attached pages together with the accompanying text, following the field instructions and requested scope.";
    public const string ComputationInstruction = "Answer the requested field using the supplied input and field instructions. Perform any required arithmetic, reasoning, normalization, or unit conversion. A computable answer is available even when it is not written literally in the source.";
    public const string KnowledgeInstruction   = "Answer the requested field using reliable prior knowledge and any relevant supplied input. This field explicitly permits knowledge: true. The answer does not need to appear in the document. Missing source evidence does not make a known factual answer unavailable. Return null only when neither reliable prior knowledge nor the input determines the answer. Follow the field instructions and scope.";
    public const string RecoveryInstruction    = "Answer the requested field using the supplied input and field instructions. Copy the matching source value exactly. Check labels, surrounding context and requested entity. Do not calculate, convert units, complete a name, or substitute a related field. Return the value if it is explicitly present; return null if it is absent.";
    public const string BooleanInstruction     = " This field is a Boolean statement about the input. Evaluate its condition using the supplied evidence: return true when the condition is affirmed, false when the condition is explicitly negated, and null only when evidence does not determine whether it holds. The literal words true and false do not need to be printed.";
    public const string ImageCopyInstruction   = " Copy the complete printed value verbatim, including every digit, punctuation and suffix. Do not shorten, sanitize or canonicalize it.";

    private const string ScalarRules = " Return exactly one JSON scalar matching the field schema: quote and escape strings, write numbers without digit-group separators, and use null only when the value is unavailable and null is allowed. Zero is a present number. Preserve repeated source words and list entries. End immediately after the value.";

    /// <summary>Fields answered by generation (<c>ar.names</c>).</summary>
    public static List<string> Names(ExtractionRecord record)
        => record.Fields.Where(f => FieldSchema.Type(f.Spec) is "text" or "number" or "boolean" or "enum" or "object").Select(f => f.Name).ToList();

    /// <summary>The JSON schema a generated answer must match (<c>ar.schema</c>).</summary>
    public static JsonObject Schema(JsonObject spec)
    {
        var type     = FieldSchema.Type(spec);
        var nullable = FieldSchema.Nullable(spec);
        if (type == "object")
        {
            var properties = new JsonObject();
            foreach (var (name, child) in (JsonObject)spec["properties"]!) properties[name] = Schema((JsonObject)child!);
            return new JsonObject
            {
                ["type"]                 = nullable ? new JsonArray("object", "null") : "object",
                ["properties"]           = properties,
                ["required"]             = new JsonArray(((JsonObject)spec["properties"]!).Select(p => (JsonNode?)JsonValue.Create(p.Key)).ToArray()),
                ["additionalProperties"] = false,
            };
        }

        if (type == "boolean") return new JsonObject { ["type"] = nullable ? new JsonArray("boolean", "null") : "boolean" };
        if (type == "enum")
        {
            var values = (JsonArray)spec["enum"]!.DeepClone();
            if (nullable && !values.Any(v => v is null)) values.Add(null);
            return new JsonObject { ["enum"] = values };
        }

        var kind   = type == "text" ? "string" : FieldSchema.Bool(spec, "integer") ? "integer" : "number";
        var result = new JsonObject { ["type"] = nullable ? new JsonArray(kind, "null") : kind };
        var keys   = kind == "string" ? new[] { "minLength", "maxLength", "pattern", "enum" } : ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "enum"];
        foreach (var key in keys)
        {
            if (spec.ContainsKey(key)) result[key] = spec[key]?.DeepClone();
        }

        return result;
    }

    private static JsonObject CompleteSpec(ExtractionRecord record, string name)
    {
        var spec   = (JsonObject)record.Fields[name].DeepClone();
        var parent = record.Parent(name);
        if (parent is not null)
        {
            if (!record.Fields.TryGet(parent, out var parentSpec) || FieldSchema.Type(parentSpec) != "list") throw new ArgumentException("Missing parent list definition: " + name);
            spec["instructions"] = "Parent list " + parent + ": " + FieldSchema.Instructions(parentSpec) + "\nRequested element: " + FieldSchema.Instructions(spec);
        }

        return spec;
    }

    /// <summary>The user-turn instruction of a field's prompt (<c>ar.instruction</c>, compact list prompts).</summary>
    public static string Instruction(ExtractionRecord record, string name)
    {
        var spec   = CompleteSpec(record, name);
        var parent = record.Parent(name);
        if (FieldSchema.Type(spec) == "boolean" && parent is null) spec["instructions"] = FieldSchema.Instructions(spec) + BooleanInstruction;

        var numeric = "";
        if (FieldSchema.Type(spec) == "number" && spec["unit"] is JsonValue unit && unit.ToString().Length > 0) numeric += " Return the value in " + unit + ".";
        var intro = (FieldSchema.Bool(spec, "knowledge") ? KnowledgeInstruction : ExtractionInstruction) + ScalarRules;

        if (parent is not null && FieldSchema.Type(spec) != "object")
        {
            var index = record.Annotations[name].Index;
            return intro
                + "\nSchema: " + PyJson.Dumps(Schema(spec), compact: true)
                + "\nInstructions: " + FieldSchema.Instructions(record.Fields[parent])
                + numeric
                + $"\nList: {parent}\nRequested element: Item {index} of {parent}, "
                + "following requested order and duplicate policy. Return null if this item does not exist.\nField: "
                + name;
        }

        if (FieldSchema.Type(spec) == "object")
        {
            return "Extract one complete requested row from the supplied document. Return one JSON object matching the schema, or null only if that row does not exist. Keep all properties on the same physical row. "
                + "Use null for a missing cell in an existing row. Preserve distinct rows with identical values. Follow the requested row scope and exclusions. End immediately after the object or null."
                + "\nField: " + name
                + "\nSchema: " + PyJson.Dumps(Schema(spec), compact: true)
                + "\nInstructions: " + FieldSchema.Instructions(spec)
                + "\nProperty instructions: " + PyJson.Dumps(spec["properties"]);
        }

        return intro
            + "\nField: " + name
            + "\nSchema: " + PyJson.Dumps(Schema(spec), compact: true)
            + "\nInstructions: " + FieldSchema.Instructions(spec)
            + numeric;
    }

    /// <summary>
    /// The fields the typed head reads (<c>ar.typed_record</c>): everything generation does not answer, without lists
    /// whose every item is generated; compute fields read as numbers.
    /// </summary>
    public static FieldMap? TypedFields(ExtractionRecord record)
    {
        var active  = Names(record).ToHashSet();
        var omitted = new HashSet<string>(active);
        foreach (var (name, spec) in record.Fields)
        {
            var queries = record.Annotations.TryGetValue(name, out var a) ? a.QueryFields : null;
            if (FieldSchema.Type(spec) == "list" && queries is { Count: > 0 } && queries.All(active.Contains)) omitted.Add(name);
        }

        var fields = new FieldMap();
        foreach (var (name, spec) in record.Fields)
        {
            if (omitted.Contains(name)) continue;
            if (FieldSchema.Type(spec) == "compute")
            {
                var copy = (JsonObject)spec.DeepClone();
                copy["type"] = "number";
                fields.Add((name, copy));
            }
            else
            {
                fields.Add((name, spec));
            }
        }

        return fields.Count == 0 ? null : fields;
    }

    /// <summary>
    /// <c>ar.normalize_number</c> of an exact decimal literal: without decimals an integral value becomes an int and
    /// any other a float; with decimals it is rounded half up (an int at 0 decimals, else a float).
    /// </summary>
    public static JsonNode? NormalizeNumber(decimal? value, JsonObject spec)
    {
        if (value is null) return null;
        var decimals = FieldSchema.Type(spec) == "number" ? FieldSchema.AllowedDecimals(spec) : null;
        if (decimals is null) return value.Value == decimal.Truncate(value.Value) ? JsonValue.Create((long)value.Value) : JsonValue.Create((double)value.Value);
        var number = Math.Round(value.Value, decimals.Value, MidpointRounding.AwayFromZero);
        return decimals == 0 ? JsonValue.Create((long)number) : JsonValue.Create((double)number);
    }
}
