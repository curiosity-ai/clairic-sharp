using System.Collections.Concurrent;
using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;

namespace Clairic.Runtime;

/// <summary>A numeral found in text: its possible values and its character range.</summary>
public readonly record struct Numeral(IReadOnlyList<decimal> Values, int Start, int End);

/// <summary>
/// Reading printed numbers under the conventions a document may use (1,234.56 / 1.234,56 / 1 234.56 / lakh grouping /
/// Arabic separators) and scale words ("3.2 million") — clairic_runtime/model.py's numeral helpers.
/// </summary>
public static partial class Numerals
{
    public const string Separators = ",.'     ٫٬";
    private const int NumeralSpan = 48;

    [GeneratedRegex(@"(?:(?<![\d.])\.(?=\d))?\d+(?:[,.'     ٫٬]\d+)*")]
    public static partial Regex Run();

    private static readonly (Regex Form, string Separators, string Mark)[] Readings =
    [
        (new Regex(@"^(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)$", RegexOptions.Compiled), ",", "."),
        (new Regex(@"^(?:\d{1,3}(?:[.    ' ]\d{3})+(?:,\d+)?|\d+(?:,\d+)?)$", RegexOptions.Compiled), ".    ' ", ","),
        (new Regex(@"^(?:\d{1,3}(?:[    ' ]\d{3})+(?:\.\d+)?)$", RegexOptions.Compiled), "    ' ", "."),
        (new Regex(@"^(?:\d{1,2}(?:,\d{2})+,\d{3}(?:\.\d+)?)$", RegexOptions.Compiled), ",", "."),
        (new Regex(@"^(?:\d{1,3}(?:٬\d{3})+(?:٫\d+)?|\d+٫\d+)$", RegexOptions.Compiled), "٬", "٫"),
        (new Regex(@"^(?:\d{1,2}(?:٬\d{2})+٬\d{3}(?:٫\d+)?)$", RegexOptions.Compiled), "٬", "٫"),
    ];

    private static readonly Dictionary<string, int> Scales = new(StringComparer.Ordinal)
    {
        ["thousand"] = 3, ["thousands"] = 3, ["k"] = 3, ["K"] = 3, ["million"] = 6, ["millions"] = 6, ["mn"] = 6, ["mln"] = 6,
        ["M"] = 6, ["MM"] = 6, ["billion"] = 9, ["billions"] = 9, ["bn"] = 9, ["B"] = 9, ["trillion"] = 12, ["tn"] = 12,
        ["lakh"] = 5, ["lakhs"] = 5, ["lac"] = 5, ["lacs"] = 5, ["crore"] = 7, ["crores"] = 7, ["cr"] = 7, ["Cr"] = 7,
        ["Mn"] = 6, ["Bn"] = 9, ["Lakh"] = 5, ["Lakhs"] = 5, ["Crore"] = 7, ["Crores"] = 7, ["Million"] = 6, ["Billion"] = 9,
        ["Thousand"] = 3, ["Trillion"] = 12, ["MILLION"] = 6, ["BILLION"] = 9, ["ألف"] = 3, ["مليون"] = 6, ["مليار"] = 9,
        ["हज़ार"] = 3, ["लाख"] = 5, ["करोड़"] = 7,
    };

    private static readonly Regex Scale = new(
        @"\G(?:[    ]?(" +
        string.Join("|", Scales.Keys.Where(w => w.Length > 2 || w is "mn" or "bn" or "tn" or "cr" or "Cr" or "Mn" or "Bn" or "MM").OrderByDescending(w => w.Length).Select(Regex.Escape)) +
        @")|(k|K|M|B))(?![^\W\d_])",
        RegexOptions.Compiled);

    private static readonly Regex ConventionLanguage   = new(@"\b(?:Rechnung|Gesamtbetrag|Betrag|Lieferschein|Factuur|Bedrag|Totaal|Pakbon|Fattura|Importo|Totale|Fatura|Nota fiscal|Factura|Importe|Albarán|Facture|Montant)\b", RegexOptions.Compiled);
    private static readonly Regex ConventionLanguageUs = new(@"\b(?:México|Mexico|MXN|CFDI|RFC)\b", RegexOptions.Compiled);
    private static readonly Regex StatedEu = new(@"european (?:number )?(?:notation|format)|(?:dot|period|point)s? (?:separates?|for|marks?) (?:the )?thousands|comma (?:separates?|for|marks?|as) (?:the )?decimal|comma decimals?|decimal comma|dot thousands|1\.234,56|1 234,56", RegexOptions.IgnoreCase | RegexOptions.Compiled);
    private static readonly Regex StatedUs = new(@"comma (?:separates?|for|marks?) (?:the )?thousands|(?:dot|period|point) (?:separates?|for|marks?|as) (?:the )?decimal|comma thousands|dot decimals?|1,234\.56", RegexOptions.IgnoreCase | RegexOptions.Compiled);

    private static readonly ConcurrentDictionary<string, string?>                         ConventionCache = new();
    private static readonly ConcurrentDictionary<string, (Numeral Numeral, bool Whole)[]> CandidateCache  = new();

    /// <summary><c>numeral_values</c>: every value <paramref name="printed"/> can be read as.</summary>
    public static List<decimal> Values(string printed, string? convention = null)
    {
        var values = new List<decimal>();
        var both   = convention is not null && Readings.Take(2).All(r => r.Form.IsMatch(printed));
        for (int index = 0; index < Readings.Length; index++)
        {
            var (form, separators, mark) = Readings[index];
            if (both && index == (convention == "us" ? 1 : 0)) continue;
            if (!form.IsMatch(printed)) continue;
            var plain = new StringBuilder();
            foreach (var c in printed)
            {
                if (separators.Contains(c)) continue;
                if (mark.Contains(c)) plain.Append('.');
                else if (char.IsDigit(c)) plain.Append((char)('0' + (int)char.GetNumericValue(c)));
                else plain.Append(c);
            }

            if (decimal.TryParse(plain.ToString(), NumberStyles.AllowDecimalPoint, CultureInfo.InvariantCulture, out var value) && !values.Contains(value)) values.Add(value);
        }

        return values;
    }

    /// <summary><c>numeral_convention</c>: "us", "eu" or null.</summary>
    public static string? Convention(string text) => ConventionCache.GetOrAdd(text ?? "", t =>
    {
        var stated = new List<string>();
        if (StatedEu.IsMatch(t)) stated.Add("eu");
        if (StatedUs.IsMatch(t)) stated.Add("us");
        if (stated.Count == 1) return stated[0];
        var shown = new List<string>();
        foreach (Match run in Run().Matches(t))
        {
            var printed = run.Value;
            if (!printed.Contains(',') && !printed.Contains('.')) continue;
            var us = Readings[0].Form.IsMatch(printed);
            var eu = Readings[1].Form.IsMatch(printed);
            if (us != eu) shown.Add(us ? "us" : "eu");
        }

        if (shown.Count >= 2 && shown.Distinct().Count() == 1) return shown[0];
        if (shown.Count == 0 && ConventionLanguage.IsMatch(t) && !ConventionLanguageUs.IsMatch(t)) return "eu";
        return null;
    });

    private static (Numeral Numeral, bool Whole)[] Candidates(string text) => CandidateCache.GetOrAdd(text ?? "", t =>
    {
        var found      = new List<(Numeral, bool)>();
        var convention = Convention(t);
        foreach (Match run in Run().Matches(t))
        {
            var (begin, finish) = (run.Index, run.Index + run.Length);
            var cuts   = Enumerable.Range(begin, finish - begin).Where(i => Separators.Contains(t[i]) && i > begin).ToList();
            var starts = new List<int> { begin };
            starts.AddRange(cuts.Select(i => i + 1));
            var ends   = new List<int>(cuts) { finish };
            var scale  = Scale.Match(t, finish);
            int? exponent = scale.Success ? Scales[scale.Groups[1].Success ? scale.Groups[1].Value : scale.Groups[2].Value] : null;

            var runFound = new List<Numeral>();
            foreach (var start in starts)
            {
                foreach (var end in ends.Where(e => e >= start + 1))
                {
                    if (end - start > NumeralSpan) break;
                    var values = Values(t[start..end], convention);
                    if (values.Count == 0) continue;
                    if (end == finish && exponent is { } power)
                    {
                        var scaled = values.Select(v => ScaleB(v, power)).ToList();
                        scaled.AddRange(values.Where(v => !scaled.Contains(v)));
                        runFound.Add(new Numeral(scaled, start, scale.Index + scale.Length));
                    }
                    else
                    {
                        runFound.Add(new Numeral(values, start, end));
                    }
                }
            }

            var byStart = new Dictionary<int, Numeral>();
            foreach (var item in runFound)
            {
                if (!byStart.TryGetValue(item.Start, out var known) || item.End > known.End) byStart[item.Start] = item;
            }

            var whole    = new HashSet<(int, int)>();
            var position = begin;
            while (true)
            {
                var hasLongest = byStart.TryGetValue(position, out var longest);
                var target     = hasLongest ? longest.End : position + 1;
                var following  = starts.FindIndex(s => s >= target);
                if (hasLongest) whole.Add((longest.Start, longest.End));
                if (following < 0) break;
                position = starts[following];
            }

            found.AddRange(runFound.Select(n => (n, whole.Contains((n.Start, n.End)))));
        }

        return found.ToArray();
    });

    public static decimal ScaleB(decimal value, int power)
    {
        for (int i = 0; i < power; i++) value *= 10;
        for (int i = 0; i > power; i--) value /= 10;
        return value;
    }

    /// <summary><c>read_numerals</c>: whole numerals (or every reading with <paramref name="every"/>), by start then longest first.</summary>
    public static List<Numeral> Read(string text, bool every = false)
        => Candidates(text).Where(c => every || c.Whole).Select(c => c.Numeral).OrderBy(n => n.Start).ThenByDescending(n => n.End).ToList();

    /// <summary><c>numeral_spans</c>.</summary>
    public static List<(int Start, int End)> Spans(string text, decimal value, bool every = true)
    {
        var target     = Math.Abs(value);
        var candidates = Candidates(text);
        var whole      = candidates.Where(c => c.Whole && c.Numeral.Values.Contains(target)).Select(c => (c.Numeral.Start, c.Numeral.End)).OrderBy(s => s).ToList();
        if (whole.Count > 0 || !every) return whole;
        return candidates.Where(c => c.Numeral.Values.Contains(target)).Select(c => (c.Numeral.Start, c.Numeral.End)).Distinct().OrderBy(s => s.Start).ThenByDescending(s => s.End).ToList();
    }
}
