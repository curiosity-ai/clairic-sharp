using System.Text.Json.Nodes;

namespace Clairic.Runtime;

/// <summary>An ordered field map, as the request's <c>fields</c> object (insertion order is meaningful).</summary>
public sealed class FieldMap : List<(string Name, JsonObject Spec)>
{
    public FieldMap() { }

    public FieldMap(IEnumerable<(string Name, JsonObject Spec)> fields) : base(fields) { }

    public bool Contains(string name) => this.Any(f => f.Name == name);

    public JsonObject this[string name]
    {
        get => this.First(f => f.Name == name).Spec;
        set
        {
            var index = FindIndex(f => f.Name == name);
            if (index >= 0) this[index] = (name, value);
            else Add((name, value));
        }
    }

    public bool TryGet(string name, out JsonObject spec)
    {
        var index = FindIndex(f => f.Name == name);
        spec = index >= 0 ? this[index].Spec : null!;
        return index >= 0;
    }

    public FieldMap Clone() => new(this.Select(f => (f.Name, (JsonObject)f.Spec.DeepClone())));
}

/// <summary>Where a generated list item belongs: its parent list and 1-based index.</summary>
public sealed record ListAnnotation(string? Parent, int Index, List<string>? QueryFields);

/// <summary>
/// The expanded request the encoder works from (the runtime's <c>record</c> dict): list items as their own fields,
/// forecasts as estimate steps, temporal and printed-number reads as text, plus what each expansion means.
/// </summary>
public sealed class ExtractionRecord
{
    public required string   Input         { get; init; }
    public required FieldMap Fields        { get; init; }
    public string?           ReferenceDate { get; init; }

    public Dictionary<string, ListAnnotation>  Annotations     { get; } = new(StringComparer.Ordinal);
    public Dictionary<string, string>          PrintedTemporal { get; } = new(StringComparer.Ordinal);
    public Dictionary<string, JsonObject>      PrintedNumbers  { get; } = new(StringComparer.Ordinal);
    public Dictionary<string, List<string>>    Forecasts       { get; init; } = new(StringComparer.Ordinal);

    public bool HasMedia { get; init; }

    public string? Parent(string name) => Annotations.TryGetValue(name, out var a) ? a.Parent : null;
}
