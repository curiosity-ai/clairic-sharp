using System.Diagnostics;
using Clairic.IO;
using Clairic.Numerics;

namespace Clairic.Cli;

internal static partial class Commands
{
    private const string Usage = """
        clairic <command> [options]

          download [--dir <folder>] [--repo <id>] [--revision <rev>] [--all]
              Download the model files (resumable, SHA-256 verified).
          quantize --model <folder> [--format q8_0|q4_0] [--uniform] [--out <file>]
              Write a quantized copy of the weights (model.q8_0.safetensors). q4_0 keeps the sensitive
              layers in 8 bits; --uniform makes every weight 4-bit.
          predict --model <folder> [--format q8_0|q4_0|bf16] <request.json | ->
              Answer a request and print the response.
          validate-text|validate-vision|validate-head|validate-typed|validate-prompts|validate-grammar ...
              Compare with reference activations (see validation/README.md).
        """;

    public static async Task<int> RunAsync(string[] args)
    {
        if (args.Length == 0 || args[0] is "-h" or "--help")
        {
            Console.WriteLine(Usage);
            return args.Length == 0 ? 1 : 0;
        }

        var options = Options.Parse(args.Skip(1));
        if (options.TryGet("threads") is { } threads) ParallelFor.Threads = int.Parse(threads);
        try
        {
            return args[0] switch
            {
                "download" => await DownloadAsync(options),
                "quantize" => Quantize(options),
                _          => Extra(args[0], options),
            };
        }
        catch (Exception error) when (error is ArgumentException or FileNotFoundException or InvalidDataException)
        {
            Console.Error.WriteLine("error: " + error.Message);
            return 2;
        }
    }

    private static partial int Extra(string command, Options options);

    private static async Task<int> DownloadAsync(Options options)
    {
        var directory = options.Get("dir", Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "clairic-flash"));
        using var downloader = new ModelDownloader();
        var lastFile = "";
        var progress = new Progress<DownloadProgress>(p =>
        {
            var percent = p.Total > 0 ? 100.0 * p.Received / p.Total : 0;
            if (p.File != lastFile) Console.WriteLine();
            lastFile = p.File;
            Console.Write($"\r[{p.FileIndex + 1}/{p.FileCount}] {p.File}: {p.Received / 1048576.0:F0}/{p.Total / 1048576.0:F0} MiB ({percent:F1}%)   ");
        });
        var commit = await downloader.DownloadAsync(directory, options.Get("repo", ModelDownloader.DefaultRepository), options.Get("revision", "main"), options.Has("all"), progress);
        Console.WriteLine($"\nDownloaded {options.Get("repo", ModelDownloader.DefaultRepository)}@{commit} to {directory}");
        return 0;
    }

    private static int Quantize(Options options)
    {
        var model  = options.Require("model");
        var format = WeightStore.ParseFormat(options.Get("format", "q8_0"));
        var output = options.Get("out", Path.Combine(model, string.Format(WeightStore.QuantizedFileName, WeightStore.FormatName(format))));
        var watch  = Stopwatch.StartNew();
        WeightQuantizer.Quantize(model, output, format, message => Console.WriteLine($"[{watch.Elapsed:mm\\:ss}] {message}"), options.Has("uniform"));
        Console.WriteLine($"Wrote {output} ({new FileInfo(output).Length / 1048576.0:F0} MiB) in {watch.Elapsed:mm\\:ss}");
        return 0;
    }
}

internal sealed class Options
{
    private readonly Dictionary<string, string> _values = new(StringComparer.Ordinal);
    private readonly List<string>               _positional = [];

    public IReadOnlyList<string> Positional => _positional;

    /// <summary>Options that never take a value.</summary>
    private static readonly HashSet<string> Flags = ["all", "compact", "quiet", "uniform"];

    public static Options Parse(IEnumerable<string> args)
    {
        var result = new Options();
        var list   = args.ToList();
        for (int i = 0; i < list.Count; i++)
        {
            if (list[i].StartsWith("--", StringComparison.Ordinal))
            {
                var name = list[i][2..];
                var eq   = name.IndexOf('=');
                if (eq >= 0) result._values[name[..eq]] = name[(eq + 1)..];
                else if (!Flags.Contains(name) && i + 1 < list.Count && !list[i + 1].StartsWith("--", StringComparison.Ordinal)) result._values[name] = list[++i];
                else result._values[name] = "true";
            }
            else
            {
                result._positional.Add(list[i]);
            }
        }

        return result;
    }

    public bool    Has(string name)                    => _values.ContainsKey(name);
    public string? TryGet(string name)                 => _values.TryGetValue(name, out var value) ? value : null;
    public string  Get(string name, string fallback)   => _values.TryGetValue(name, out var value) ? value : fallback;
    public int     GetInt(string name, int fallback)   => _values.TryGetValue(name, out var value) ? int.Parse(value) : fallback;
    public string  Require(string name)                => _values.TryGetValue(name, out var value) ? value : throw new ArgumentException($"--{name} is required");
}
