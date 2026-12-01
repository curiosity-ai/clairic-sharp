using System.Text.Json;

namespace Clairic.Cli;

/// <summary>A folder of reference activations written by the validation/*.py scripts (manifest.json + raw float32 files).</summary>
internal sealed class Reference
{
    private readonly string _directory;

    public Reference(string directory)
    {
        _directory = directory;
        Manifest   = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(directory, "manifest.json"))).RootElement;
    }

    public JsonElement Manifest { get; }

    public bool Has(string name) => Manifest.GetProperty("tensors").TryGetProperty(name, out _);

    public int[] Shape(string name) => Manifest.GetProperty("tensors").GetProperty(name).EnumerateArray().Select(e => e.GetInt32()).ToArray();

    public float[] Read(string name)
    {
        var bytes  = File.ReadAllBytes(Path.Combine(_directory, name + ".f32"));
        var result = new float[bytes.Length / 4];
        Buffer.BlockCopy(bytes, 0, result, 0, bytes.Length);
        return result;
    }

    public int[] Ints(string property) => Manifest.GetProperty(property).EnumerateArray().Select(e => e.GetInt32()).ToArray();
}

/// <summary>How far an activation is from its reference.</summary>
internal readonly record struct Comparison(double MaxAbs, double RelativeL2, double Cosine, double ReferenceMaxAbs)
{
    public static Comparison Of(ReadOnlySpan<float> actual, ReadOnlySpan<float> expected)
    {
        if (actual.Length != expected.Length) throw new ArgumentException($"Length {actual.Length} vs {expected.Length}");
        double max = 0, diff = 0, norm = 0, dot = 0, actualNorm = 0, refMax = 0;
        for (int i = 0; i < actual.Length; i++)
        {
            double a = actual[i], e = expected[i], d = a - e;
            max        = Math.Max(max, Math.Abs(d));
            refMax     = Math.Max(refMax, Math.Abs(e));
            diff      += d * d;
            norm      += e * e;
            dot       += a * e;
            actualNorm += a * a;
        }

        return new Comparison(max, Math.Sqrt(diff / Math.Max(norm, 1e-30)), dot / Math.Sqrt(Math.Max(norm * actualNorm, 1e-30)), refMax);
    }

    public override string ToString() => $"max|Δ| {MaxAbs,10:E2}  rel-L2 {RelativeL2,10:E2}  cos {Cosine:F8}  (max|ref| {ReferenceMaxAbs:F2})";
}
