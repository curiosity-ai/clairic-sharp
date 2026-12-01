using System.Text;
using System.Text.Json;
using Clairic.Numerics;

namespace Clairic.IO;

/// <summary>
/// Resolves a model's tensors by name, from the original bf16 checkpoint or from a Clairic quantized file.
/// <para>
/// A quantized file is an ordinary safetensors file: a quantized matrix is stored as a <c>U8</c> tensor of shape
/// <c>[rows, rowBytes]</c>, and the header's <c>__metadata__</c> maps its name to <c>"q8_0:rows:cols"</c> or
/// <c>"q4_0:rows:cols"</c>. Every other tensor keeps its original dtype.
/// </para>
/// </summary>
public sealed unsafe class WeightStore : IDisposable
{
    public const string QuantizedFileName = "model.{0}.safetensors";

    private readonly SafeTensorsCollection _tensors;
    private readonly Dictionary<string, WeightMatrix> _matrices = new(StringComparer.Ordinal);
    private readonly Dictionary<string, float[]>     _vectors  = new(StringComparer.Ordinal);
    private readonly Dictionary<string, (WeightFormat Format, int Rows, int Cols)> _quantized = new(StringComparer.Ordinal);

    private WeightStore(SafeTensorsCollection tensors, string description)
    {
        _tensors    = tensors;
        Description = description;
    }

    public string Description { get; }

    /// <summary>
    /// Opens the weights in <paramref name="directory"/>. With <paramref name="format"/> null, a quantized file is used
    /// if exactly one exists, otherwise the bf16 shards.
    /// </summary>
    public static WeightStore Open(string directory, WeightFormat? format = null)
    {
        string? quantized = null;
        if (format is WeightFormat.Q8_0 or WeightFormat.Q4_0)
        {
            quantized = Path.Combine(directory, string.Format(QuantizedFileName, FormatName(format.Value)));
            if (!File.Exists(quantized)) throw new FileNotFoundException($"No {FormatName(format.Value)} weights; run `clairic quantize` first", quantized);
        }
        else if (format is null)
        {
            var candidates = new[] { WeightFormat.Q8_0, WeightFormat.Q4_0 }
               .Select(f => Path.Combine(directory, string.Format(QuantizedFileName, FormatName(f))))
               .Where(File.Exists)
               .ToArray();
            if (candidates.Length == 1 && !File.Exists(Path.Combine(directory, "model.safetensors.index.json"))) quantized = candidates[0];
        }

        if (quantized is not null)
        {
            var store = new WeightStore(new SafeTensorsCollection([quantized]), Path.GetFileName(quantized));
            store.ReadQuantizedMetadata(quantized);
            return store;
        }

        return new WeightStore(SafeTensorsCollection.OpenModel(directory), "bf16 checkpoint");
    }

    public static string FormatName(WeightFormat format) => format switch
    {
        WeightFormat.Q8_0 => "q8_0",
        WeightFormat.Q4_0 => "q4_0",
        WeightFormat.BF16 => "bf16",
        _                 => "f32",
    };

    public static WeightFormat ParseFormat(string value) => value.ToLowerInvariant() switch
    {
        "q8_0" or "q8" => WeightFormat.Q8_0,
        "q4_0" or "q4" => WeightFormat.Q4_0,
        "bf16"         => WeightFormat.BF16,
        "f32"          => WeightFormat.F32,
        _              => throw new ArgumentException($"Unknown weight format '{value}' (q8_0, q4_0, bf16, f32)"),
    };

    private void ReadQuantizedMetadata(string path)
    {
        using var file = new SafeTensorsFile(path);
        if (file.Metadata is null) return;
        foreach (var (name, value) in file.Metadata)
        {
            var parts = value.Split(':');
            if (parts.Length != 3) continue;
            _quantized[name] = (ParseFormat(parts[0]), int.Parse(parts[1]), int.Parse(parts[2]));
        }
    }

    public bool Contains(string name) => _tensors.Contains(name);

    public IEnumerable<string> Names => _tensors.Names;

    public TensorView Tensor(string name) => _tensors[name];

    /// <summary>A 2-D weight as a matrix in its stored format (read in place).</summary>
    public WeightMatrix Matrix(string name)
    {
        lock (_matrices)
        {
            if (_matrices.TryGetValue(name, out var cached)) return cached;
            var matrix = CreateMatrix(name);
            _matrices[name] = matrix;
            return matrix;
        }
    }

    /// <summary>A weight reshaped to <c>[rows, cols]</c> (for convolution kernels and other non-2-D tensors).</summary>
    public WeightMatrix Matrix(string name, int rows, int cols)
    {
        var tensor = _tensors[name];
        if (tensor.ElementCount != (long)rows * cols) throw new InvalidDataException($"'{name}' has {tensor.ElementCount} values, expected {rows}×{cols}");
        return tensor.DType switch
        {
            TensorDType.BF16 => new BF16Matrix((ushort*)tensor.Data, rows, cols),
            TensorDType.F32  => new F32Matrix((float*)tensor.Data, rows, cols),
            _                => new F32Matrix(tensor.ToFloatArray(), rows, cols),
        };
    }

    private WeightMatrix CreateMatrix(string name)
    {
        var tensor = _tensors[name];
        if (_quantized.TryGetValue(name, out var q)) return new QuantizedMatrix(q.Format, tensor.Data, q.Rows, q.Cols);
        if (tensor.Shape.Length != 2) throw new InvalidDataException($"'{name}' is not a matrix");
        var rows = checked((int)tensor.Shape[0]);
        var cols = checked((int)tensor.Shape[1]);
        return tensor.DType switch
        {
            TensorDType.BF16 => new BF16Matrix((ushort*)tensor.Data, rows, cols),
            TensorDType.F32  => new F32Matrix((float*)tensor.Data, rows, cols),
            _                => new F32Matrix(tensor.ToFloatArray(), rows, cols),
        };
    }

    /// <summary>A tensor of any shape copied into floats (norms, biases, small parameters).</summary>
    public float[] Vector(string name)
    {
        lock (_vectors)
        {
            if (_vectors.TryGetValue(name, out var cached)) return cached;
            if (_quantized.ContainsKey(name)) return _vectors[name] = Matrix(name).ToFloatArray();
            var values = _tensors[name].ToFloatArray();
            _vectors[name] = values;
            return values;
        }
    }

    public void Dispose() => _tensors.Dispose();
}

/// <summary>Writes a quantized copy of a checkpoint as one safetensors file (see <see cref="WeightStore"/>).</summary>
public static unsafe class WeightQuantizer
{
    /// <summary>Whether a tensor is quantized: every 2-D linear weight of the backbone, the embeddings and the LM head.</summary>
    public static bool ShouldQuantize(string name, TensorView tensor)
    {
        if (tensor.Shape.Length != 2) return false;
        if (tensor.DType is not (TensorDType.BF16 or TensorDType.F32 or TensorDType.F16)) return false;
        if (name.StartsWith("mtp.", StringComparison.Ordinal)) return false;
        if (name.Contains("pos_embed", StringComparison.Ordinal)) return false;
        return name.EndsWith(".weight", StringComparison.Ordinal) && tensor.Shape[1] >= QuantizedMatrix.BlockSize;
    }

    /// <summary>
    /// The format a tensor gets under a quantization target. <c>Q8_0</c> quantizes every eligible weight to 8 bits.
    /// <c>Q4_0</c> puts the backbone's MLP projections — about 60% of the parameters — in 4 bits and keeps the
    /// embeddings, the LM head, the attention and Gated DeltaNet projections and the vision tower in 8 bits (the
    /// layers a 4-bit rounding error hurts most); with <paramref name="uniform"/> every weight is 4-bit.
    /// </summary>
    public static WeightFormat FormatFor(string name, WeightFormat target, bool uniform)
    {
        if (target != WeightFormat.Q4_0 || uniform) return target;
        var mlp = name.StartsWith("model.language_model.layers.", StringComparison.Ordinal)
               && (name.EndsWith(".mlp.gate_proj.weight", StringComparison.Ordinal)
                || name.EndsWith(".mlp.up_proj.weight", StringComparison.Ordinal)
                || name.EndsWith(".mlp.down_proj.weight", StringComparison.Ordinal));
        return mlp ? WeightFormat.Q4_0 : WeightFormat.Q8_0;
    }

    /// <summary>Quantizes <paramref name="sourceDirectory"/>'s checkpoint into <paramref name="outputPath"/>.</summary>
    public static void Quantize(string sourceDirectory, string outputPath, WeightFormat format, Action<string>? progress = null, bool uniform = false)
    {
        if (format is not (WeightFormat.Q8_0 or WeightFormat.Q4_0)) throw new ArgumentException("Quantize to q8_0 or q4_0", nameof(format));

        using var source = SafeTensorsCollection.OpenModel(sourceDirectory);
        var names    = source.Names.Where(n => !n.StartsWith("mtp.", StringComparison.Ordinal)).OrderBy(n => n, StringComparer.Ordinal).ToList();
        var entries  = new List<(string Name, string DType, long[] Shape, long Bytes, bool Quantized)>();
        var metadata = new Dictionary<string, string> { ["format"] = "clairic-quantized", ["quantization"] = WeightStore.FormatName(format) + (uniform ? "-uniform" : "") };

        foreach (var name in names)
        {
            var tensor = source[name];
            if (ShouldQuantize(name, tensor))
            {
                var rows     = (int)tensor.Shape[0];
                var cols     = (int)tensor.Shape[1];
                var chosen   = FormatFor(name, format, uniform);
                var rowBytes = QuantizedMatrix.RowBytes(chosen, cols);
                entries.Add((name, "U8", [rows, rowBytes], rowBytes * rows, true));
                metadata[name] = $"{WeightStore.FormatName(chosen)}:{rows}:{cols}";
            }
            else
            {
                entries.Add((name, tensor.DType.ToString(), tensor.Shape, tensor.ByteLength, false));
            }
        }

        var header = new Dictionary<string, object> { ["__metadata__"] = metadata };
        long offset = 0;
        foreach (var entry in entries)
        {
            header[entry.Name] = new Dictionary<string, object>
            {
                ["dtype"]        = entry.DType,
                ["shape"]        = entry.Shape,
                ["data_offsets"] = new[] { offset, offset + entry.Bytes },
            };
            offset += entry.Bytes;
        }

        var json = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(header));
        var pad  = (8 - json.Length % 8) % 8;
        var temporary = outputPath + ".partial";
        using (var output = new FileStream(temporary, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20))
        {
            output.Write(BitConverter.GetBytes((long)(json.Length + pad)));
            output.Write(json);
            for (int i = 0; i < pad; i++) output.WriteByte((byte)' ');

            int done = 0;
            foreach (var entry in entries)
            {
                var tensor = source[entry.Name];
                if (entry.Quantized)
                {
                    var chosen = FormatFor(entry.Name, format, uniform);
                    var rows   = (int)tensor.Shape[0];
                    var cols   = (int)tensor.Shape[1];
                    const int chunk = 1024;
                    var floats = new float[(long)chunk * cols];
                    for (int r = 0; r < rows; r += chunk)
                    {
                        var n = Math.Min(chunk, rows - r);
                        ReadRows(tensor, r, n, cols, floats);
                        output.Write(QuantizedMatrix.Quantize(chosen, floats.AsSpan(0, n * cols), n, cols));
                    }
                }
                else
                {
                    output.Write(new ReadOnlySpan<byte>(tensor.Data, checked((int)tensor.ByteLength)));
                }

                done++;
                if (done % 25 == 0 || done == entries.Count) progress?.Invoke($"{done}/{entries.Count} tensors");
            }
        }

        File.Move(temporary, outputPath, overwrite: true);
        foreach (var config in new[] { "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json", "clair_head.safetensors", "clair_head_config.json", "chat_template.jinja" })
        {
            var from = Path.Combine(sourceDirectory, config);
            var to   = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(outputPath))!, config);
            if (File.Exists(from) && !File.Exists(to)) File.Copy(from, to);
        }
    }

    private static void ReadRows(TensorView tensor, int first, int count, int cols, float[] destination)
    {
        var n = (long)count * cols;
        fixed (float* d = destination)
        {
            switch (tensor.DType)
            {
                case TensorDType.BF16: BFloat16.ToSingle((ushort*)tensor.Data + (long)first * cols, d, checked((int)n)); break;
                case TensorDType.F32: Buffer.MemoryCopy((float*)tensor.Data + (long)first * cols, d, n * 4, n * 4); break;
                case TensorDType.F16:
                    var h = (Half*)tensor.Data + (long)first * cols;
                    for (long i = 0; i < n; i++) d[i] = (float)h[i];
                    break;
                default: throw new NotSupportedException(tensor.DType.ToString());
            }
        }
    }
}
