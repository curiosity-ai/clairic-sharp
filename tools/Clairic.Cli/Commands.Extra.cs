using System.Diagnostics;
using Clairic.IO;
using Clairic.Models;
using Clairic.Numerics;

namespace Clairic.Cli;

internal static partial class Commands
{
    private static partial int Extra(string command, Options options) => command switch
    {
        "validate-text"   => ValidateText(options),
        "validate-vision" => ValidateVision(options),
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

    /// <summary>Compares the C# image preprocessing and vision tower with validation/dump_vision_reference.py.</summary>
    private static int ValidateVision(Options options)
    {
        var model     = options.Require("model");
        var folder    = options.Require("reference");
        var reference = new Reference(folder);
        var config    = Qwen35Config.Load(model);
        using var weights = WeightStore.Open(model, FormatOption(options));
        var vision    = new Qwen35VisionModel(config.Vision, weights);
        var tolerance = double.Parse(options.Get("tolerance", "1e-3"), System.Globalization.CultureInfo.InvariantCulture);
        var grid      = reference.Ints("grid_thw");
        double worst  = 0;

        var image     = Clairic.Imaging.RasterImage.Decode(File.ReadAllBytes(Path.Combine(folder, "image.png")));
        var processed = new Qwen35ImageProcessor().Process(image);
        Console.WriteLine($"image {image.Width}x{image.Height} -> grid C# {processed.GridT}x{processed.GridH}x{processed.GridW}, ref {string.Join("x", grid)}");
        var expectedPixels = reference.Read("pixel_values");
        if (processed.GridH == grid[1] && processed.GridW == grid[2])
        {
            var pixelCheck = Comparison.Of(processed.Pixels, expectedPixels);
            double maxLevels = pixelCheck.MaxAbs * 127.5;
            Console.WriteLine($"pixel values    {pixelCheck}  (largest difference {maxLevels:F1} of 255 levels)");
            worst = Math.Max(worst, pixelCheck.RelativeL2);
        }
        else
        {
            Console.WriteLine("FAIL: grid differs");
            worst = double.PositiveInfinity;
        }

        // The tower is fed the reference pixels, so it is checked independently of the resize.
        var patches = new ImagePatches { Pixels = expectedPixels, GridT = grid[0], GridH = grid[1], GridW = grid[2], PatchSize = expectedPixels.Length / (grid[0] * grid[1] * grid[2]) };
        var x = vision.Embed(patches, (stage, value) =>
        {
            var name  = stage == -2 ? "patch_embed" : "pos_embed";
            var check = Comparison.Of(value, reference.Read(name));
            worst = Math.Max(worst, check.RelativeL2);
            Console.WriteLine($"{name,-15} {check}");
        });

        Console.WriteLine("blocks (isolated: reference input → C# block | chained):");
        var chained = (float[])x.Clone();
        var input   = reference.Read("pos_embed");
        for (int i = 0; i < vision.Depth; i++)
        {
            if (!reference.Has($"block_{i}")) break;
            var expected = reference.Read($"block_{i}");
            var isolated = (float[])input.Clone();
            vision.ForwardBlock(i, isolated, patches);
            vision.ForwardBlock(i, chained, patches);
            var a = Comparison.Of(isolated, expected);
            var b = Comparison.Of(chained, expected);
            worst = Math.Max(worst, a.RelativeL2);
            Console.WriteLine($"  block {i,2}  rel-L2 {a.RelativeL2,10:E2}  max|Δ| {a.MaxAbs,10:E2} | chained rel-L2 {b.RelativeL2,10:E2}  (max|ref| {a.ReferenceMaxAbs:F1})");
            input = expected;
        }

        if (reference.Has("merged") && reference.Has($"block_{vision.Depth - 1}"))
        {
            var merged = vision.Merge(chained, patches.Patches);
            var check  = Comparison.Of(merged, reference.Read("merged"));
            Console.WriteLine($"merged tokens   {check}");
            worst = Math.Max(worst, check.RelativeL2);
        }

        var passed = worst <= tolerance;
        Console.WriteLine($"{(passed ? "PASS" : "FAIL")}: worst relative L2 error {worst:E2} (tolerance {tolerance:E0})");
        return passed ? 0 : 1;
    }
}
