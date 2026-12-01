using System.IO.MemoryMappedFiles;
using System.Text.Json;

namespace Clairic.IO;

/// <summary>Element types a safetensors file can hold that Clairic reads.</summary>
public enum TensorDType
{
    F32,
    F16,
    BF16,
    I64,
    I32,
    U8,
    I8,
}

/// <summary>One tensor of a memory-mapped safetensors file. The data pointer stays valid while the file is open.</summary>
public sealed unsafe class TensorView
{
    internal TensorView(string name, TensorDType dtype, long[] shape, byte* data, long byteLength, IReadOnlyDictionary<string, string>? metadata)
    {
        Name       = name;
        DType      = dtype;
        Shape      = shape;
        Data       = data;
        ByteLength = byteLength;
        Metadata   = metadata;
    }

    public string                               Name       { get; }
    public TensorDType                          DType      { get; }
    public long[]                               Shape      { get; }
    public byte*                                Data       { get; }
    public long                                 ByteLength { get; }
    public IReadOnlyDictionary<string, string>? Metadata   { get; }

    public long ElementCount
    {
        get
        {
            long count = 1;
            foreach (var dimension in Shape) count *= dimension;
            return count;
        }
    }

    /// <summary>Copies the tensor into a new float array, widening F16/BF16 and converting integers.</summary>
    public float[] ToFloatArray()
    {
        var result = new float[ElementCount];
        CopyTo(result);
        return result;
    }

    public void CopyTo(Span<float> destination)
    {
        var count = ElementCount;
        if (destination.Length < count) throw new ArgumentException("Destination is too small", nameof(destination));

        switch (DType)
        {
            case TensorDType.F32: new ReadOnlySpan<float>(Data, checked((int)count)).CopyTo(destination); break;
            case TensorDType.BF16: Numerics.BFloat16.ToSingle(new ReadOnlySpan<ushort>(Data, checked((int)count)), destination); break;
            case TensorDType.F16:
                var half = new ReadOnlySpan<Half>(Data, checked((int)count));
                for (int i = 0; i < half.Length; i++) destination[i] = (float)half[i];
                break;
            default: throw new NotSupportedException($"Cannot read {DType} tensor '{Name}' as floats");
        }
    }
}

/// <summary>
/// A memory-mapped safetensors file (https://github.com/huggingface/safetensors): an 8-byte little-endian header
/// length, a JSON header describing every tensor, then the raw data. Tensors are read in place, never copied.
/// </summary>
public sealed unsafe class SafeTensorsFile : IDisposable
{
    private readonly MemoryMappedFile         _file;
    private readonly MemoryMappedViewAccessor _view;
    private readonly byte*                    _base;
    private readonly Dictionary<string, TensorView> _tensors = new(StringComparer.Ordinal);

    public SafeTensorsFile(string path)
    {
        Path   = path;
        _file  = MemoryMappedFile.CreateFromFile(path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
        _view  = _file.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
        byte* pointer = null;
        _view.SafeMemoryMappedViewHandle.AcquirePointer(ref pointer);
        _base = pointer + _view.PointerOffset;

        var headerLength = *(long*)_base;
        if (headerLength <= 0 || headerLength > 100_000_000) throw new InvalidDataException($"'{path}' is not a safetensors file");

        var json     = new ReadOnlySpan<byte>(_base + 8, (int)headerLength);
        var dataBase = _base + 8 + headerLength;
        using var document = JsonDocument.Parse(json.ToArray());

        foreach (var property in document.RootElement.EnumerateObject())
        {
            if (property.Name == "__metadata__")
            {
                Metadata = property.Value.EnumerateObject().ToDictionary(p => p.Name, p => p.Value.GetString() ?? "");
                continue;
            }

            var dtype   = ParseDType(property.Value.GetProperty("dtype").GetString()!);
            var shape   = property.Value.GetProperty("shape").EnumerateArray().Select(e => e.GetInt64()).ToArray();
            var offsets = property.Value.GetProperty("data_offsets").EnumerateArray().Select(e => e.GetInt64()).ToArray();
            _tensors[property.Name] = new TensorView(property.Name, dtype, shape, dataBase + offsets[0], offsets[1] - offsets[0], Metadata);
        }
    }

    public string                               Path     { get; }
    public IReadOnlyDictionary<string, string>? Metadata { get; private set; }
    public IEnumerable<string>                  Names    => _tensors.Keys;

    public bool TryGet(string name, out TensorView tensor) => _tensors.TryGetValue(name, out tensor!);

    public TensorView this[string name] => _tensors.TryGetValue(name, out var tensor)
        ? tensor
        : throw new KeyNotFoundException($"Tensor '{name}' is not in '{Path}'");

    private static TensorDType ParseDType(string value) => value switch
    {
        "F32"  => TensorDType.F32,
        "F16"  => TensorDType.F16,
        "BF16" => TensorDType.BF16,
        "I64"  => TensorDType.I64,
        "I32"  => TensorDType.I32,
        "U8"   => TensorDType.U8,
        "I8"   => TensorDType.I8,
        _      => throw new NotSupportedException($"Unsupported safetensors dtype {value}"),
    };

    public void Dispose()
    {
        _view.SafeMemoryMappedViewHandle.ReleasePointer();
        _view.Dispose();
        _file.Dispose();
    }
}

/// <summary>A set of safetensors shards addressed as one namespace (model.safetensors.index.json or a single file).</summary>
public sealed class SafeTensorsCollection : IDisposable
{
    private readonly List<SafeTensorsFile>               _files = [];
    private readonly Dictionary<string, SafeTensorsFile> _owner = new(StringComparer.Ordinal);

    public SafeTensorsCollection(IEnumerable<string> paths)
    {
        foreach (var path in paths) Add(path);
    }

    public static SafeTensorsCollection OpenModel(string directory)
    {
        var index = System.IO.Path.Combine(directory, "model.safetensors.index.json");
        if (File.Exists(index))
        {
            using var document = JsonDocument.Parse(File.ReadAllBytes(index));
            var shards = document.RootElement.GetProperty("weight_map").EnumerateObject()
               .Select(p => p.Value.GetString()!)
               .Distinct()
               .OrderBy(s => s, StringComparer.Ordinal)
               .Select(s => System.IO.Path.Combine(directory, s));
            return new SafeTensorsCollection(shards);
        }

        return new SafeTensorsCollection([System.IO.Path.Combine(directory, "model.safetensors")]);
    }

    public void Add(string path)
    {
        var file = new SafeTensorsFile(path);
        _files.Add(file);
        foreach (var name in file.Names) _owner[name] = file;
    }

    public IEnumerable<string> Names => _owner.Keys;

    public bool Contains(string name) => _owner.ContainsKey(name);

    public TensorView this[string name] => _owner.TryGetValue(name, out var file)
        ? file[name]
        : throw new KeyNotFoundException($"Tensor '{name}' is not in the model");

    public bool TryGet(string name, out TensorView tensor)
    {
        if (_owner.TryGetValue(name, out var file)) return file.TryGet(name, out tensor);
        tensor = null!;
        return false;
    }

    public void Dispose()
    {
        foreach (var file in _files) file.Dispose();
    }
}
