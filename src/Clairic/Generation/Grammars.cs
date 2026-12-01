using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Clairic.Generation;

/// <summary>
/// The output constraints the runtime decodes under, compiled to byte automata. They reproduce what the reference
/// asks xgrammar for: a JSON-schema value (<c>compile_json_schema(any_whitespace=True)</c>), the substring-of-source
/// EBNF of <c>grounding.text_grammar</c>, and the literal alternatives of grounded numbers.
/// </summary>
public static class Grammars
{
    /// <summary>A JSON value matching <paramref name="schema"/> (the subset <c>ar.schema</c> produces).</summary>
    public static ByteAutomaton JsonSchema(JsonNode schema)
    {
        var builder = new AutomatonBuilder();
        return builder.Build(Value(builder, schema));
    }

    /// <summary>Any of the given literal strings.</summary>
    public static ByteAutomaton Literals(IEnumerable<string> literals)
    {
        var builder = new AutomatonBuilder();
        return builder.Build(builder.Choice(literals.Select(l => builder.Literal(l)).ToArray()));
    }

    /// <summary>
    /// <c>grounding.text_grammar</c>: <c>null</c> (when nullable) or a JSON string whose content is a non-empty
    /// substring of <paramref name="source"/> — or of <paramref name="normalizedSource"/> — every character written as
    /// <c>json.dumps</c> writes it (ensure_ascii=False).
    /// </summary>
    public static ByteAutomaton Substring(string source, bool nullable, string? normalizedSource = null)
    {
        var builder = new AutomatonBuilder();
        if (source.Length == 0)
        {
            if (!nullable) throw new ArgumentException("Empty source permits no non-null text value");
            return builder.Build(builder.Literal("null"));
        }

        var options = new List<Fragment>();
        if (nullable) options.Add(builder.Literal("null"));
        var end = builder.Automaton.NewState();
        options.Add(SubstringStates(builder, source, end));
        if (normalizedSource is not null && normalizedSource != source) options.Add(SubstringStates(builder, normalizedSource, end));
        return builder.Build(builder.Choice(options.ToArray()));
    }

    /// <summary>The opening quote, then the suffix automaton of <paramref name="text"/> (over code points), closed by a quote into <paramref name="end"/>.</summary>
    private static Fragment SubstringStates(AutomatonBuilder builder, string text, int end)
    {
        var sam      = SuffixAutomaton.Build(text.EnumerateRunes().Select(r => r.Value).ToArray());
        var automata = builder.Automaton;
        var nodes    = new int[sam.Count];
        for (int i = 0; i < sam.Count; i++) nodes[i] = automata.NewState();

        var close = builder.Literal("\"");
        automata.AddEpsilon(close.End, end);
        for (int i = 0; i < sam.Count; i++)
        {
            if (i != 0) automata.AddEpsilon(nodes[i], close.Start);
            foreach (var (codePoint, target) in sam.Transitions[i])
            {
                var bytes = Encoding.UTF8.GetBytes(JsonEscape(codePoint));
                var at    = nodes[i];
                for (int b = 0; b < bytes.Length; b++)
                {
                    var next = b == bytes.Length - 1 ? nodes[target] : automata.NewState();
                    automata.AddEdge(at, bytes[b], bytes[b], next);
                    at = next;
                }
            }
        }

        var open = builder.Literal("\"");
        automata.AddEpsilon(open.End, nodes[0]);
        return new Fragment(open.Start, end);
    }

    /// <summary>One character as Python's <c>json.dumps(c, ensure_ascii=False)[1:-1]</c> writes it.</summary>
    public static string JsonEscape(int codePoint) => codePoint switch
    {
        '"'  => "\\\"",
        '\\' => "\\\\",
        '\n' => "\\n",
        '\r' => "\\r",
        '\t' => "\\t",
        '\b' => "\\b",
        '\f' => "\\f",
        < 0x20 => "\\u" + codePoint.ToString("x4", CultureInfo.InvariantCulture),
        >= 0xD800 and <= 0xDFFF => "\\u" + codePoint.ToString("x4", CultureInfo.InvariantCulture),
        _ => char.ConvertFromUtf32(codePoint),
    };

    private static Fragment Whitespace(AutomatonBuilder b) => b.Star(b.Ranges((0x20, 0x20), (0x0A, 0x0A), (0x09, 0x09), (0x0D, 0x0D)));

    private static Fragment Value(AutomatonBuilder b, JsonNode? schema)
    {
        if (schema is not JsonObject obj) throw new NotSupportedException("Schema must be an object");
        if (obj["enum"] is JsonArray values)
        {
            return b.Choice(values.Select(v => b.Literal(Serialize(v))).ToArray());
        }

        var type = obj["type"];
        if (type is JsonArray types) return b.Choice(types.Select(t => Typed(b, obj, t!.GetValue<string>())).ToArray());
        if (type is JsonValue single) return Typed(b, obj, single.GetValue<string>());
        throw new NotSupportedException("Schema needs a type or an enum");
    }

    /// <summary>A JSON value as xgrammar writes enum literals: compact, non-ASCII kept.</summary>
    public static string Serialize(JsonNode? value) => value is null
        ? "null"
        : value.ToJsonString(new JsonSerializerOptions { Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping });

    private static Fragment Typed(AutomatonBuilder b, JsonObject schema, string type) => type switch
    {
        "null"    => b.Literal("null"),
        "boolean" => b.Choice(b.Literal("true"), b.Literal("false")),
        "integer" => Integer(b),
        "number"  => Number(b),
        "string"  => String(b, schema),
        "object"  => Object(b, schema),
        "array"   => Array(b, schema),
        _         => throw new NotSupportedException($"Unsupported schema type {type}"),
    };

    private static Fragment Digits(AutomatonBuilder b) => b.Plus(() => b.Range((byte)'0', (byte)'9'));

    private static Fragment Integer(AutomatonBuilder b) => b.Sequence(
        b.Optional(b.Literal("-")),
        b.Choice(b.Literal("0"), b.Sequence(b.Range((byte)'1', (byte)'9'), b.Star(b.Range((byte)'0', (byte)'9')))));

    private static Fragment Number(AutomatonBuilder b) => b.Sequence(
        Integer(b),
        b.Optional(b.Sequence(b.Literal("."), Digits(b))),
        b.Optional(b.Sequence(b.Ranges(((byte)'e', (byte)'e'), ((byte)'E', (byte)'E')), b.Optional(b.Ranges(((byte)'+', (byte)'+'), ((byte)'-', (byte)'-'))), Digits(b))));

    /// <summary>One JSON string character: an unescaped code point (UTF-8) other than <c>"</c>, <c>\</c> and controls, or an escape.</summary>
    private static Fragment StringCharacter(AutomatonBuilder b)
    {
        Fragment Cont() => b.Range(0x80, 0xBF);
        var hex = new (byte, byte)[] { ((byte)'0', (byte)'9'), ((byte)'a', (byte)'f'), ((byte)'A', (byte)'F') };
        return b.Choice(
            b.Ranges((0x20, 0x21), (0x23, 0x5B), (0x5D, 0x7F)),
            b.Sequence(b.Range(0xC2, 0xDF), Cont()),
            b.Sequence(b.Range(0xE0, 0xE0), b.Range(0xA0, 0xBF), Cont()),
            b.Sequence(b.Range(0xE1, 0xEC), Cont(), Cont()),
            b.Sequence(b.Range(0xED, 0xED), b.Range(0x80, 0x9F), Cont()),
            b.Sequence(b.Range(0xEE, 0xEF), Cont(), Cont()),
            b.Sequence(b.Range(0xF0, 0xF0), b.Range(0x90, 0xBF), Cont(), Cont()),
            b.Sequence(b.Range(0xF1, 0xF3), Cont(), Cont(), Cont()),
            b.Sequence(b.Range(0xF4, 0xF4), b.Range(0x80, 0x8F), Cont(), Cont()),
            b.Sequence(b.Literal("\\"), b.Choice(
                b.Ranges(((byte)'"', (byte)'"'), ((byte)'\\', (byte)'\\'), ((byte)'/', (byte)'/'), ((byte)'b', (byte)'b'), ((byte)'f', (byte)'f'), ((byte)'n', (byte)'n'), ((byte)'r', (byte)'r'), ((byte)'t', (byte)'t')),
                b.Sequence(b.Literal("u"), b.Ranges(hex), b.Ranges(hex), b.Ranges(hex), b.Ranges(hex)))));
    }

    private static Fragment String(AutomatonBuilder b, JsonObject schema)
    {
        var min = schema["minLength"]?.GetValue<int>() ?? 0;
        int? max = schema["maxLength"]?.GetValue<int>();
        return b.Sequence(b.Literal("\""), b.Repeat(() => StringCharacter(b), min, max), b.Literal("\""));
    }

    private static Fragment Object(AutomatonBuilder b, JsonObject schema)
    {
        var parts = new List<Fragment> { b.Literal("{"), Whitespace(b) };
        if (schema["properties"] is JsonObject properties)
        {
            var first = true;
            foreach (var (name, property) in properties)
            {
                if (!first) parts.AddRange([b.Literal(","), Whitespace(b)]);
                first = false;
                parts.AddRange([b.Literal(Serialize(JsonValue.Create(name))), Whitespace(b), b.Literal(":"), Whitespace(b), Value(b, property), Whitespace(b)]);
            }
        }

        parts.Add(b.Literal("}"));
        return b.Sequence(parts.ToArray());
    }

    private static Fragment Array(AutomatonBuilder b, JsonObject schema)
    {
        var items = schema["items"];
        Fragment Item() => b.Sequence(Value(b, items), Whitespace(b));
        var body = b.Optional(b.Sequence(Item(), b.Star(b.Sequence(b.Literal(","), Whitespace(b), Item()))));
        return b.Sequence(b.Literal("["), Whitespace(b), body, b.Literal("]"));
    }
}

/// <summary>A suffix automaton (the minimal DFA of all substrings), built online as grounding._text_states does.</summary>
internal sealed class SuffixAutomaton
{
    public List<List<(int Symbol, int Target)>> Transitions { get; } = [];
    public int Count => Transitions.Count;

    public static SuffixAutomaton Build(int[] symbols)
    {
        var next    = new List<Dictionary<int, int>> { new() };
        var order   = new List<List<int>> { new() };
        var links   = new List<int> { -1 };
        var lengths = new List<int> { 0 };
        int last = 0;

        void Set(int state, int symbol, int target)
        {
            if (!next[state].ContainsKey(symbol)) order[state].Add(symbol);
            next[state][symbol] = target;
        }

        foreach (var symbol in symbols)
        {
            var current = next.Count;
            next.Add([]);
            order.Add([]);
            lengths.Add(lengths[last] + 1);
            links.Add(0);
            var parent = last;
            while (parent >= 0 && !next[parent].ContainsKey(symbol))
            {
                Set(parent, symbol, current);
                parent = links[parent];
            }

            if (parent >= 0)
            {
                var target = next[parent][symbol];
                if (lengths[parent] + 1 == lengths[target])
                {
                    links[current] = target;
                }
                else
                {
                    var clone = next.Count;
                    next.Add(new Dictionary<int, int>(next[target]));
                    order.Add([.. order[target]]);
                    lengths.Add(lengths[parent] + 1);
                    links.Add(links[target]);
                    while (parent >= 0 && next[parent].TryGetValue(symbol, out var t) && t == target)
                    {
                        Set(parent, symbol, clone);
                        parent = links[parent];
                    }

                    links[target] = links[current] = clone;
                }
            }

            last = current;
        }

        var result = new SuffixAutomaton();
        for (int i = 0; i < next.Count; i++) result.Transitions.Add(order[i].Select(s => (s, next[i][s])).ToList());
        return result;
    }
}
