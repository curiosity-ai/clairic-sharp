using System.Globalization;
using System.Text;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Clairic.Generation;

namespace Clairic.Runtime;

/// <summary>
/// Grounding of generated answers in the source text (clairic_runtime/grounding.py): which fields must copy from
/// the source, the grammar that enforces it, and the character span of a literal answer.
/// </summary>
public sealed partial class SourceGrounding
{
    public const int MaxGrammarCharacters = 4096;

    [GeneratedRegex(@"\b(?:from (?:the )?(?:accompanying (?:state )?|state )text only|supplied in the accompanying state text)\b", RegexOptions.IgnoreCase)]
    private static partial Regex StateOnlyPattern();

    [GeneratedRegex(@"(?:^|(?<=[.;\n]))\s*return\s+null\s+(?:only\s+)?if\s+(?:not\s+(?:explicitly\s+)?printed|absent|missing)\s*(?:[.;]|$)", RegexOptions.IgnoreCase)]
    private static partial Regex NullAbsenceGuard();

    [GeneratedRegex(@"\b(?:not|ignore|exclude|excluding)\b[^.;:\n]*$", RegexOptions.IgnoreCase)]
    private static partial Regex ExcludedSource();

    private const string Document = @"(?:(?:this|the)(?:\s+(?:supplied|provided))?|supplied|provided)\s+(?:note|document|text)";
    private static readonly Regex DocumentOnlyPattern = new($@"\b(?:use\s+(?:only\s+{Document}|{Document}\s+only)|from\s+{Document}\s+only)\b", RegexOptions.IgnoreCase | RegexOptions.Compiled);

    [GeneratedRegex(@"\b(?:not|never|don't|ignore|exclude|excluding)\b[^.;:\n]*$", RegexOptions.IgnoreCase)]
    private static partial Regex DocumentExcluded();

    [GeneratedRegex(@"\b(?:calculat\w*|comput\w*|deriv\w*|convert\w*|conversion\w*|count\w*|sum\w*|averag\w*|mean|median|difference|ratio|growth|product|multipli\w*|multiply|subtract\w*|minus|divid\w*|division|quotient|remainder|add|adding|addition|plus|times|percent\w*|proportion|fraction)\b|\b(?:how many|how much|total number of|number of (?:line )?(?:items|rows|entries|records))\b|[+*/×÷=]|\s[-−]\s", RegexOptions.IgnoreCase)]
    private static partial Regex DerivedNumber();

    [GeneratedRegex(@"\b(?:verbatim|raw|literal\w*|print\w*|exact\w*|characters?|digits?|whitespace|spacing|newlines?)\b|\b(?:line\s+breaks?|white\s+space|do\s+not\s+normaliz\w*)\b", RegexOptions.IgnoreCase)]
    private static partial Regex ExactText();

    [GeneratedRegex(@"\b(?:if|unless|compare|combine)\b", RegexOptions.IgnoreCase)]
    private static partial Regex Conditional();

    private static readonly HashSet<string> CurrencyCodes = ["USD", "EUR", "GBP", "JPY", "CNY", "INR", "AUD", "CAD", "CHF", "HKD", "NZD", "SGD", "SEK", "NOK", "DKK", "KRW", "BRL", "MXN", "ZAR"];

    private readonly Dictionary<string, ByteAutomaton> _grammars = new(StringComparer.Ordinal);
    private (string Text, List<(int Start, int End)> Offsets)? _collapsed;

    public SourceGrounding(string text, bool normalizeWhitespace)
    {
        Text                = text;
        NormalizeWhitespace = normalizeWhitespace;
        Numbers             = ReadNumbers(text);
    }

    public string Text { get; }
    public bool   NormalizeWhitespace { get; }

    /// <summary>Every number the source prints, with where it prints it (<c>grounding.numbers</c>).</summary>
    public Dictionary<decimal, List<(int Start, int End)>> Numbers { get; }

    public static bool AllowsWhitespaceNormalization(JsonObject spec)
        => FieldSchema.Type(spec) == "text" && !FieldSchema.Bool(spec, "knowledge") && !spec.ContainsKey("source_only")
        && !new[] { "enum", "pattern", "minLength", "maxLength" }.Any(spec.ContainsKey) && !ExactText().IsMatch(FieldSchema.Instructions(spec));

    public static bool StateOnly(JsonObject spec)
    {
        var instructions = FieldSchema.Instructions(spec);
        var scope        = NullAbsenceGuard().Replace(instructions, "");
        return FieldSchema.Type(spec) is "text" or "number" && !FieldSchema.Bool(spec, "knowledge") && !Conditional().IsMatch(scope)
            && StateOnlyPattern().Matches(instructions).Any(m => !ExcludedSource().IsMatch(instructions[..m.Index]));
    }

    public static bool DocumentOnly(JsonObject spec)
    {
        var instructions = FieldSchema.Instructions(spec);
        var scope        = NullAbsenceGuard().Replace(instructions, "");
        return FieldSchema.Type(spec) is "text" or "number" && !FieldSchema.Bool(spec, "knowledge") && !Conditional().IsMatch(scope)
            && !(FieldSchema.Type(spec) == "number" && DerivedNumber().IsMatch(scope))
            && DocumentOnlyPattern.Matches(instructions).Any(m => !DocumentExcluded().IsMatch(instructions[..m.Index]));
    }

    /// <summary><c>grounding.applies</c>: whether a field's answer must be a literal of the source text.</summary>
    public static bool Applies(JsonObject spec, bool hasMedia)
        => FieldSchema.Type(spec) is "text" or "number" && !hasMedia && !FieldSchema.Bool(spec, "knowledge")
        && (FieldSchema.Type(spec) == "text" || FieldSchema.Bool(spec, "source_only") || StateOnly(spec) || DocumentOnly(spec));

    public bool WhitespaceNormalization(JsonObject spec) => NormalizeWhitespace && AllowsWhitespaceNormalization(spec);

    /// <summary><c>collapse_whitespace</c>: each whitespace run becomes one space, with source ranges per character.</summary>
    private (string Text, List<(int Start, int End)> Offsets) Collapsed()
    {
        if (_collapsed is { } cached) return cached;
        var builder = new StringBuilder();
        var offsets = new List<(int, int)>();
        foreach (Match match in Regex.Matches(Text, @"\s+|\S"))
        {
            builder.Append(char.IsWhiteSpace(match.Value[0]) ? " " : match.Value);
            for (int i = 0; i < (char.IsWhiteSpace(match.Value[0]) ? 1 : match.Length); i++) offsets.Add((match.Index, match.Index + match.Length));
        }

        _collapsed = (builder.ToString(), offsets);
        return _collapsed.Value;
    }

    /// <summary>Where a literal answer occurs: (found, span when unique).</summary>
    public (bool Found, int[]? Span) Span(JsonNode? value, JsonObject? spec = null, decimal? literal = null)
    {
        if (value is JsonValue v && v.GetValueKind() == System.Text.Json.JsonValueKind.String)
        {
            var text = v.GetValue<string>();
            if (spec is not null && WhitespaceNormalization(spec)) return NormalizedSpan(text);
            if (text.Length == 0) return (false, null);
            var start = Text.IndexOf(text, StringComparison.Ordinal);
            if (start < 0) return (false, null);
            var unique = Text.IndexOf(text, start + 1, StringComparison.Ordinal) < 0;
            return (true, unique ? [start, start + text.Length] : null);
        }

        if (literal is null) return (false, null);
        var matches = Numbers.TryGetValue(literal.Value, out var spans) ? spans : [];
        return (matches.Count > 0, matches.Count == 1 ? [matches[0].Start, matches[0].End] : null);
    }

    private (bool, int[]?) NormalizedSpan(string value)
    {
        if (value.Length == 0) return (false, null);
        var matches = new HashSet<(int, int)>();
        for (var start = Text.IndexOf(value, StringComparison.Ordinal); start >= 0; start = Text.IndexOf(value, start + 1, StringComparison.Ordinal)) matches.Add((start, start + value.Length));
        var (normalized, offsets) = Collapsed();
        for (var start = normalized.IndexOf(value, StringComparison.Ordinal); start >= 0; start = normalized.IndexOf(value, start + 1, StringComparison.Ordinal))
        {
            matches.Add((offsets[start].Start, offsets[start + value.Length - 1].End));
        }

        return (matches.Count > 0, matches.Count == 1 ? [matches.First().Item1, matches.First().Item2] : null);
    }

    /// <summary>The grammar a grounded field decodes under (<c>Source.constraint</c>); null when the plain schema applies.</summary>
    public ByteAutomaton? Constraint(JsonObject spec)
    {
        var schema = ArPrompts.Schema(spec);
        var documentNumbers = FieldSchema.Type(spec) == "number" && DocumentOnly(spec) && !FieldSchema.Bool(spec, "source_only") && !StateOnly(spec);
        var key = PyJson.Dumps(schema) + documentNumbers + WhitespaceNormalization(spec);
        if (_grammars.TryGetValue(key, out var cached)) return cached;

        ByteAutomaton? grammar;
        if (FieldSchema.Type(spec) == "number" || schema.ContainsKey("enum"))
        {
            var numerals = documentNumbers
                ? Numbers.Where(p => p.Value.Any(span => DocumentNumberSpan(Text, span))).ToDictionary(p => p.Key, p => p.Value)
                : Numbers;
            var values = new List<string?>();
            if (schema["enum"] is JsonArray enumValues)
            {
                foreach (var candidate in enumValues)
                {
                    if (candidate is null) continue;
                    if (FieldSchema.Type(spec) == "number" && FieldSchema.Number(candidate) is { } number && Span(candidate, literal: (decimal)number).Found) values.Add(LiteralNumber((decimal)number));
                    else if (Span(candidate).Found) values.Add(Grammars.Serialize(candidate));
                }
            }
            else
            {
                foreach (var candidate in numerals.Keys)
                {
                    if (!SchemaAccepts(schema, candidate)) continue;
                    values.Add(LiteralNumber(candidate));
                }
            }

            if (Nullable(schema)) values.Add(null);
            if (values.Count == 0) throw new ArgumentException("Field constraints permit no literal source value or null");
            grammar = Grammars.Literals(values.Select(v => v ?? "null"));
        }
        else if (Text.Length > MaxGrammarCharacters || new[] { "minLength", "maxLength", "pattern" }.Any(schema.ContainsKey))
        {
            grammar = null;
        }
        else
        {
            var normalize = WhitespaceNormalization(spec);
            grammar = Grammars.Substring(Text, FieldSchema.Nullable(spec), normalize ? Collapsed().Text : null);
        }

        _grammars[key] = grammar!;
        return grammar;
    }

    private static bool Nullable(JsonObject schema)
        => schema["enum"] is JsonArray values ? values.Any(v => v is null) : schema["type"] is JsonArray types && types.Any(t => t?.GetValue<string>() == "null");

    private static bool SchemaAccepts(JsonObject schema, decimal value)
    {
        var types = schema["type"] is JsonArray array ? array.Select(t => t!.GetValue<string>()).ToList() : [schema["type"]!.GetValue<string>()];
        if (types.Contains("integer") && !types.Contains("number") && value != decimal.Truncate(value)) return false;
        double v = (double)value;
        if (FieldSchema.Number(schema["minimum"]) is { } min && v < min) return false;
        if (FieldSchema.Number(schema["maximum"]) is { } max && v > max) return false;
        if (FieldSchema.Number(schema["exclusiveMinimum"]) is { } emin && v <= emin) return false;
        if (FieldSchema.Number(schema["exclusiveMaximum"]) is { } emax && v >= emax) return false;
        return true;
    }

    /// <summary><c>str(Decimal(str(value)))</c> of a number literal as the grammar lists it (int, or float repr).</summary>
    private static string LiteralNumber(decimal value)
        => value == decimal.Truncate(value) ? value.ToString("0", CultureInfo.InvariantCulture) : PyJson.FloatRepr((double)value);

    private static bool DocumentNumberSpan(string text, (int Start, int End) span)
    {
        var left = span.Start;
        while (left > 0 && (char.IsLetterOrDigit(text[left - 1]) || "_./-".Contains(text[left - 1]))) left--;
        var prefix = text[left..span.Start].TrimStart('_', '.', '/', '-');
        return prefix.Length == 0 || !char.IsLetter(prefix[0]) || CurrencyCodes.Contains(prefix.ToUpperInvariant());
    }

    /// <summary><c>grounding.numbers</c>.</summary>
    private static Dictionary<decimal, List<(int Start, int End)>> ReadNumbers(string source)
    {
        var convention  = Numerals.Convention(source);
        var result      = new Dictionary<decimal, List<(int, int)>>();
        var consumedEnd = 0;
        foreach (Match run in Numerals.Run().Matches(source))
        {
            if (run.Index < consumedEnd) continue;
            var readings = new List<(string Printed, int Left, int End)> { (run.Value, run.Index, run.Index + run.Length) };
            if (Numerals.Values(run.Value, convention).Count == 0)
            {
                readings = Regex.Matches(run.Value, @"[^,     ]+").Select(m => (m.Value, run.Index + m.Index, run.Index + m.Index + m.Length)).ToList();
            }

            foreach (var (printed, leftStart, endStart) in readings)
            {
                var left   = leftStart;
                var end    = endStart;
                var values = Numerals.Values(printed, convention);
                if (values.Count == 0) continue;
                var exponent = Regex.Match(source[end..], @"^[eE]([-+]?\d+)");
                if (exponent.Success)
                {
                    consumedEnd = end + exponent.Length;
                    if (exponent.Groups[1].Value.TrimStart('+', '-').Length > 4 || Math.Abs(int.Parse(exponent.Groups[1].Value, CultureInfo.InvariantCulture)) > 308) continue;
                    try
                    {
                        values = values.Select(v => Numerals.ScaleB(v, int.Parse(exponent.Groups[1].Value, CultureInfo.InvariantCulture))).ToList();
                    }
                    catch (OverflowException)
                    {
                        continue;
                    }

                    end += exponent.Length;
                }

                var start = left;
                while (start > Math.Max(0, left - 32) && (" \t-+−".Contains(source[start - 1]) || CharUnicodeInfo.GetUnicodeCategory(source[start - 1]) == UnicodeCategory.CurrencySymbol)) start--;
                var signed   = source[start..left].Trim();
                var negative = (signed.Contains('-') || signed.Contains('−')) && (start == 0 || !char.IsLetterOrDigit(source[start - 1]));
                left = start + (source[start..left].Length - source[start..left].TrimStart().Length);
                var before = source[Math.Max(0, left - 32)..left];
                var after  = source[end..Math.Min(source.Length, end + 64)];
                var (prefix, suffix) = (before.TrimEnd(), after.TrimStart());
                var firstLine  = suffix.Length > 1 ? suffix[1..].Split('\n')[0].Trim() : "";
                var accounting = (printed + signed).Any(c => c is '.' or ',' || CharUnicodeInfo.GetUnicodeCategory(c) == UnicodeCategory.CurrencySymbol) || firstLine.Length == 0;
                if (prefix.EndsWith('(') && suffix.StartsWith(')') && accounting)
                {
                    negative = true;
                    left -= before.Length - prefix.Length + 1;
                    end  += after.Length - suffix.Length + 1;
                }

                foreach (var raw in values)
                {
                    var value = negative ? -raw : raw;
                    if (!result.TryGetValue(value, out var spans)) result[value] = spans = [];
                    spans.Add((left, end));
                }
            }
        }

        return result;
    }
}
