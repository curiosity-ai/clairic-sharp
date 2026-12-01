using System.Globalization;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace Clairic.Runtime;

/// <summary>Normalizing values copied verbatim from the source (printed_temporal.normalize, printed_numbers.normalize).</summary>
public static partial class PrintedValues
{
    [GeneratedRegex(@"^\s*(\d{1,2}):(\d{2})(?::(\d{2}))?\s*([AP]\.?M\.?)?\s*$", RegexOptions.IgnoreCase)]
    private static partial Regex ClockPattern();

    [GeneratedRegex(@"^(\d{1,2})([-/.])(\d{1,2})\2(\d{4})$")]
    private static partial Regex NumericDate();

    [GeneratedRegex(@"^(.+?)(?:T|\s+(?:at\s+)?)(\d{1,2}:\d{2}(?::\d{2})?\s*(?:[AP]\.?M\.?)?)$", RegexOptions.IgnoreCase)]
    private static partial Regex DateTimePattern();

    [GeneratedRegex(@"^\s*(?<open>\()?\s*(?<before>[+-]?)\s*(?:[$€£¥]|USD|EUR|GBP|CAD|AUD|JPY)?\s*(?<after>[+-]?)\s*(?<number>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*(?<close>\))?\s*$", RegexOptions.IgnoreCase)]
    private static partial Regex NumberPattern();

    public static string Clock(string value)
    {
        var match = ClockPattern().Match(value);
        if (!match.Success) throw new FormatException("Unsupported printed time");
        var hour   = int.Parse(match.Groups[1].Value, CultureInfo.InvariantCulture);
        var minute = int.Parse(match.Groups[2].Value, CultureInfo.InvariantCulture);
        var second = match.Groups[3].Success ? int.Parse(match.Groups[3].Value, CultureInfo.InvariantCulture) : 0;
        if (match.Groups[4].Success)
        {
            if (hour is < 1 or > 12) throw new FormatException("Invalid 12-hour clock");
            hour = hour % 12 + (match.Groups[4].Value.Replace(".", "").ToUpperInvariant() == "PM" ? 12 : 0);
        }

        if (hour is < 0 or >= 24 || minute is < 0 or >= 60 || second is < 0 or >= 60) throw new FormatException("Invalid printed time");
        return $"{hour:D2}:{minute:D2}:{second:D2}";
    }

    private static readonly string[] DayFormats =
    [
        "yyyy-MM-dd", "yyyy/MM/dd", "yyyy.MM.dd", "MMMM d, yyyy", "MMM d, yyyy", "MMMM d yyyy", "MMM d yyyy", "d MMMM yyyy", "d MMM yyyy",
    ];

    public static string Day(string value)
    {
        value = value.Trim();
        foreach (var format in DayFormats)
        {
            if (DateTime.TryParseExact(value, format, CultureInfo.InvariantCulture, DateTimeStyles.AllowInnerWhite, out var parsed)) return parsed.ToString("yyyy-MM-dd", CultureInfo.InvariantCulture);
        }

        // strptime's %m and %d also accept a missing leading zero.
        foreach (var format in new[] { "yyyy-M-d", "yyyy/M/d", "yyyy.M.d" })
        {
            if (DateTime.TryParseExact(value, format, CultureInfo.InvariantCulture, DateTimeStyles.None, out var parsed)) return parsed.ToString("yyyy-MM-dd", CultureInfo.InvariantCulture);
        }

        var numeric = NumericDate().Match(value);
        if (numeric.Success)
        {
            var first  = int.Parse(numeric.Groups[1].Value, CultureInfo.InvariantCulture);
            var second = int.Parse(numeric.Groups[3].Value, CultureInfo.InvariantCulture);
            var year   = int.Parse(numeric.Groups[4].Value, CultureInfo.InvariantCulture);
            var readings = new HashSet<string>();
            foreach (var (month, day) in new[] { (first, second), (second, first) })
            {
                if (month is >= 1 and <= 12 && year >= 1 && day >= 1 && day <= DateTime.DaysInMonth(year, month)) readings.Add($"{year:D4}-{month:D2}-{day:D2}");
            }

            if (readings.Count == 1) return readings.First();
        }

        throw new FormatException("Unsupported or ambiguous printed date");
    }

    public static string Temporal(string value, string kind)
    {
        if (kind == "time") return Clock(value);
        if (kind == "date") return Day(value);
        if (kind == "datetime")
        {
            var match = DateTimePattern().Match(value.Trim());
            if (!match.Success) throw new FormatException("Unsupported printed datetime");
            return Day(match.Groups[1].Value) + "T" + Clock(match.Groups[2].Value);
        }

        throw new FormatException("Unsupported temporal type");
    }

    /// <summary>A printed number ("$1,080.00", "(12.5)") as the field's typed value.</summary>
    public static JsonNode? Number(string value, JsonObject spec)
    {
        var raw  = value.Trim();
        var unit = FieldSchema.Str(spec, "unit");
        if (!string.IsNullOrEmpty(unit) && raw.EndsWith(unit, StringComparison.Ordinal)) raw = raw[..^unit.Length].TrimEnd();
        var match = NumberPattern().Match(raw);
        if (!match.Success
            || match.Groups["open"].Success != match.Groups["close"].Success
            || (match.Groups["before"].Value.Length > 0 && match.Groups["after"].Value.Length > 0)
            || (match.Groups["open"].Success && (match.Groups["before"].Value.Length > 0 || match.Groups["after"].Value.Length > 0)))
        {
            throw new FormatException("Unsupported printed number");
        }

        var number = decimal.Parse(match.Groups["number"].Value.Replace(",", ""), NumberStyles.Float, CultureInfo.InvariantCulture);
        if (match.Groups["open"].Success || match.Groups["before"].Value == "-" || match.Groups["after"].Value == "-") number = -number;
        var result = ArPrompts.NormalizeNumber(number, spec);
        if (!JsonSchemaCheck.IsValid(ArPrompts.Schema(spec), result)) throw new FormatException("schema");
        return result;
    }
}
