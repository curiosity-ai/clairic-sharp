using System.Diagnostics;
using Clairic.IO;
using Clairic.Models;
using Clairic.Numerics;

namespace Clairic.Cli;

internal static partial class Commands
{
    private static partial int Extra(string command, Options options) => command switch
    {
        "validate-text" => ValidateText(options),
        _               => UnknownCommand(command),
    };

    private static int UnknownCommand(string command)
    {
        Console.Error.WriteLine($"Unknown command '{command}'\n\n{Usage}");
        return 1;
    }

    private static WeightFormat? FormatOption(Options options)
        => options.TryGet("format") is { } value ? WeightStore.ParseFormat(value) : null;

    /// <summary>
    /// Compares the C# backbone with reference activations from validation/dump_text_reference.py:
    /// each layer fed the reference input (isolated error) and the whole stack from the embeddings (chained error).
    /// </summary>
    private static int ValidateText(Options options)
    {
        var model     = options.Require("model");
        var reference = new Reference(options.Require("reference"));
        var config    = Qwen35Config.Load(model);
        using var weights = WeightStore.Open(model, FormatOption(options));
        var text      = new Qwen35TextModel(config.Text, weights);
        var ids       = reference.Ints("ids");
        var count     = ids.Length;
        var positions = PositionIds.Sequential(0, count);
        var tolerance = double.Parse(options.Get("tolerance", "1e-3"), System.Globalization.CultureInfo.InvariantCulture);
        Console.WriteLine($"weights: {weights.Description}, {count} tokens");

        var embeddings = text.Embed(ids);
        var embedCheck = Comparison.Of(embeddings, reference.Read("embeddings"));
        Console.WriteLine($"embeddings      {embedCheck}");

        var worst = embedCheck.RelativeL2;
        var layers = Enumerable.Range(0, config.Text.NumLayers).Where(i => reference.Has($"layer_{i}")).ToList();
        Console.WriteLine("isolated (reference input → C# layer):");
        var input = reference.Read("embeddings");
        foreach (var i in layers)
        {
            var watch    = Stopwatch.StartNew();
            var output   = text.ForwardLayer(i, input, count, positions, text.CreateCache());
            var expected = reference.Read($"layer_{i}");
            var check    = Comparison.Of(output, expected);
            worst = Math.Max(worst, check.RelativeL2);
            Console.WriteLine($"  layer {i,2} {(config.Text.IsFullAttention(i) ? "attn " : "delta")} {check}  {watch.ElapsedMilliseconds} ms");
            input = expected;
        }

        if (layers.Count == config.Text.NumLayers)
        {
            Console.WriteLine("chained (C# embeddings → every C# layer):");
            var cache  = text.CreateCache();
            var final  = text.Forward(embeddings, count, positions, cache, (i, h) =>
            {
                if (i % 4 == 3 || i == config.Text.NumLayers - 1) Console.WriteLine($"  layer {i,2}       {Comparison.Of(h, reference.Read($"layer_{i}"))}");
            });
            var finalCheck = Comparison.Of(final, reference.Read("final_norm"));
            Console.WriteLine($"final norm      {finalCheck}");
            var logits      = text.Logits(final.AsSpan((count - 1) * config.Text.HiddenSize, config.Text.HiddenSize), 1);
            var expected    = reference.Read("logits_last");
            var logitCheck  = Comparison.Of(logits, expected);
            Console.WriteLine($"last logits     {logitCheck}  argmax C# {Kernels.ArgMax(logits)} / ref {Kernels.ArgMax(expected)}");

            // Decoding token by token from a cache must give the same last hidden state as one prefill.
            var split   = Math.Max(1, count - 3);
            var stepped = text.CreateCache();
            text.Forward(embeddings[..(split * config.Text.HiddenSize)], split, PositionIds.Sequential(0, split), stepped);
            float[] last = [];
            for (int t = split; t < count; t++)
            {
                last = text.Forward(embeddings[(t * config.Text.HiddenSize)..((t + 1) * config.Text.HiddenSize)], 1, PositionIds.Sequential(t, 1), stepped);
            }

            var cacheCheck = Comparison.Of(last, final.AsSpan((count - 1) * config.Text.HiddenSize, config.Text.HiddenSize));
            Console.WriteLine($"cached decode   {cacheCheck}");
            worst = Math.Max(worst, Math.Max(finalCheck.RelativeL2, cacheCheck.RelativeL2));
        }

        var passed = worst <= tolerance;
        Console.WriteLine($"{(passed ? "PASS" : "FAIL")}: worst relative L2 error {worst:E2} (tolerance {tolerance:E0})");
        return passed ? 0 : 1;
    }
}
