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
        "validate-head"   => ValidateHead(options),
        "validate-prompts" => ValidatePrompts(options),
        "predict"         => Predict(options),
        "validate-grammar" => ValidateGrammar(options),
        "validate-typed"  => ValidateTyped(options),
        "bench"           => Bench(options),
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

            // Two sequences decoded together (one batched step) must each match decoding alone.
            var hiddenSize = config.Text.HiddenSize;
            var a = text.CreateCache();
            var b = text.CreateCache();
            text.Forward(embeddings[..((count - 1) * hiddenSize)], count - 1, PositionIds.Sequential(0, count - 1), a);
            text.Forward(embeddings[..((count - 2) * hiddenSize)], count - 2, PositionIds.Sequential(0, count - 2), b);
            var pair = new float[2 * hiddenSize];
            embeddings.AsSpan((count - 1) * hiddenSize, hiddenSize).CopyTo(pair);
            embeddings.AsSpan((count - 2) * hiddenSize, hiddenSize).CopyTo(pair.AsSpan(hiddenSize));
            var batched = text.ForwardBatch(pair, new PositionIds([count - 1, count - 2], [count - 1, count - 2], [count - 1, count - 2]), [a, b]);
            var batchCheckA = Comparison.Of(batched.AsSpan(0, hiddenSize), final.AsSpan((count - 1) * hiddenSize, hiddenSize));
            var batchCheckB = Comparison.Of(batched.AsSpan(hiddenSize, hiddenSize), final.AsSpan((count - 2) * hiddenSize, hiddenSize));
            Console.WriteLine($"batched decode  {batchCheckA}");
            Console.WriteLine($"                {batchCheckB}");
            worst = Math.Max(worst, Math.Max(batchCheckA.RelativeL2, batchCheckB.RelativeL2));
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

    /// <summary>Runs the C# head on the reference hidden states of validation/dump_runtime_reference.py and compares outputs and decoded answers.</summary>
    private static int ValidateHead(Options options)
    {
        var model     = options.Require("model");
        var reference = new Reference(options.Require("reference"));
        var typed     = reference.Manifest.GetProperty("typed");
        var head      = new Clairic.Head.ClairicHead(model);
        var hidden    = reference.Read("typed_hidden");
        var start     = typed.GetProperty("input_start").GetInt32();
        var length    = typed.GetProperty("input_length").GetInt32();
        var fields    = typed.GetProperty("fields").EnumerateArray()
           .Select(f => new Clairic.Head.HeadField(f.GetProperty("kind").GetString()!, f.GetProperty("query").GetInt32(), f.GetProperty("items").EnumerateArray().Select(i => i.GetInt32()).ToArray()))
           .ToList();
        var tolerance = double.Parse(options.Get("tolerance", "1e-3"), System.Globalization.CultureInfo.InvariantCulture);

        var watch  = Stopwatch.StartNew();
        var output = head.Forward(hidden, start, start + length, fields);
        Console.WriteLine($"head forward: {fields.Count} fields, {length} input tokens, {watch.ElapsedMilliseconds} ms");
        double worst = 0;
        foreach (var (name, (values, _)) in output.Tensors.OrderBy(t => t.Key))
        {
            if (!reference.Has("head_" + name))
            {
                Console.WriteLine($"  {name,-22} (no reference)");
                continue;
            }

            var expected = reference.Read("head_" + name);
            var finite   = Enumerable.Range(0, values.Length).Where(i => float.IsFinite(expected[i]) || float.IsFinite(values[i])).ToArray();
            var check    = Comparison.Of(finite.Select(i => values[i]).ToArray(), finite.Select(i => expected[i]).ToArray());
            var infinite = Enumerable.Range(0, values.Length).Count(i => float.IsInfinity(expected[i]) != float.IsInfinity(values[i]));
            worst = Math.Max(worst, check.RelativeL2 + infinite);
            Console.WriteLine($"  {name,-22} {check}{(infinite > 0 ? $"  {infinite} infinity mismatches" : "")}");
        }

        var specs    = typed.GetProperty("specs");
        var decodeFields = typed.GetProperty("fields").EnumerateArray()
           .Select(f => new Clairic.Head.DecodeField(f.GetProperty("name").GetString()!, f.GetProperty("kind").GetString()!, (System.Text.Json.Nodes.JsonObject)System.Text.Json.Nodes.JsonNode.Parse(specs.GetProperty(f.GetProperty("name").GetString()!).GetRawText())!))
           .ToList();
        var offsets  = typed.GetProperty("offsets").EnumerateArray().Select(o => (o[0].GetInt32(), o[1].GetInt32())).ToList();
        var decoded  = Clairic.Head.HeadDecoder.Decode(output, decodeFields, typed.GetProperty("text").GetString()!, offsets, hasImages: false);
        var expectedDecoded = reference.Manifest.GetProperty("decoded");
        var mismatches = 0;
        foreach (var (name, prediction) in decoded)
        {
            var want = expectedDecoded.GetProperty(name);
            foreach (var property in want.EnumerateObject())
            {
                var mine = prediction[property.Name];
                var same = CompareJson(mine, property.Value, 2e-3);
                if (!same) mismatches++;
                if (!same || property.Name is "value" or "confidence" or "p_null")
                {
                    var shown = property.Value.ValueKind == System.Text.Json.JsonValueKind.Array ? "[...]" : property.Value.GetRawText();
                    var mineShown = mine is System.Text.Json.Nodes.JsonArray ? "[...]" : mine?.ToJsonString() ?? "null";
                    Console.WriteLine($"  {(same ? "ok  " : "DIFF")} {name}.{property.Name}: C# {mineShown} / ref {shown}");
                }
            }
        }

        var passed = worst <= tolerance && mismatches == 0;
        Console.WriteLine($"{(passed ? "PASS" : "FAIL")}: worst relative L2 error {worst:E2}, {mismatches} decoded mismatches");
        return passed ? 0 : 1;
    }

    private static bool CompareJson(System.Text.Json.Nodes.JsonNode? mine, System.Text.Json.JsonElement expected, double tolerance)
    {
        switch (expected.ValueKind)
        {
            case System.Text.Json.JsonValueKind.Null: return mine is null;
            case System.Text.Json.JsonValueKind.Number:
                if (mine is not System.Text.Json.Nodes.JsonValue value) return false;
                var a = value.GetValue<object>() switch { long l => l, int i => i, double d => d, float f => f, decimal m => (double)m, var o => double.Parse(o.ToString()!, System.Globalization.CultureInfo.InvariantCulture) };
                var b = expected.GetDouble();
                var isInt = expected.GetRawText().All(c => char.IsDigit(c) || c == '-');
                if (isInt != (value.GetValue<object>() is long or int)) return false;
                return Math.Abs(a - b) <= tolerance * Math.Max(1, Math.Abs(b));
            case System.Text.Json.JsonValueKind.Array:
                if (mine is not System.Text.Json.Nodes.JsonArray array || array.Count != expected.GetArrayLength()) return false;
                return expected.EnumerateArray().Select((e, i) => CompareJson(array[i], e, tolerance)).All(x => x);
            default: return mine?.ToJsonString() == expected.GetRawText();
        }
    }

    /// <summary>Encodes the reference request with the C# runtime and compares every prompt with the Python runtime's.</summary>
    private static int ValidatePrompts(Options options)
    {
        var model     = options.Require("model");
        var reference = new Reference(options.Require("reference"));
        using var runtime = new Clairic.Runtime.ClairicRuntime(model, FormatOption(options));
        var request   = (System.Text.Json.Nodes.JsonObject)System.Text.Json.Nodes.JsonNode.Parse(reference.Manifest.GetProperty("request").GetRawText())!;
        var plan      = runtime.Encode(request);
        var failures  = 0;
        var expected  = reference.Manifest.GetProperty("ar_tasks").EnumerateArray().Select(t => (t[0].GetString()!, t[1].EnumerateArray().Select(i => i.GetInt32()).ToArray())).ToList();
        Console.WriteLine($"AR prompts: C# {plan.Prompts.Count}, reference {expected.Count}");
        foreach (var (name, ids) in expected)
        {
            if (!plan.Prompts.TryGetValue(name, out var mine))
            {
                Console.WriteLine($"  MISSING {name}");
                failures++;
                continue;
            }

            if (!mine.SequenceEqual(ids))
            {
                var at = Enumerable.Range(0, Math.Min(mine.Length, ids.Length)).FirstOrDefault(i => mine[i] != ids[i], Math.Min(mine.Length, ids.Length));
                Console.WriteLine($"  DIFF {name}: lengths {mine.Length}/{ids.Length}, first difference at {at}: C# '{runtime.Tokenizer.Decode(mine.Skip(at).Take(12))}' / ref '{runtime.Tokenizer.Decode(ids.Skip(at).Take(12))}'");
                failures++;
            }
        }

        foreach (var name in plan.Prompts.Keys.Except(expected.Select(e => e.Item1))) { Console.WriteLine($"  EXTRA {name}"); failures++; }
        Console.WriteLine($"  {expected.Count - failures} of {expected.Count} AR prompts identical");

        if (reference.Manifest.TryGetProperty("typed", out var typed))
        {
            var ids  = typed.GetProperty("ids").EnumerateArray().Select(i => i.GetInt32()).ToArray();
            var mine = plan.Typed?.Ids ?? [];
            var same = mine.SequenceEqual(ids);
            var fieldsSame = plan.Typed is not null && typed.GetProperty("fields").EnumerateArray().Select(f => (f.GetProperty("name").GetString(), f.GetProperty("kind").GetString(), f.GetProperty("query").GetInt32()))
                .SequenceEqual(plan.Typed.Fields.Select(f => ((string?)f.Name, (string?)f.Kind, f.Query)));
            var slotsSame = plan.Typed is not null && typed.GetProperty("fields").EnumerateArray().Select(f => string.Join(',', f.GetProperty("answer_slots").EnumerateArray().Select(i => i.GetInt32())))
                .SequenceEqual(plan.Typed.Fields.Select(f => string.Join(',', f.AnswerSlots)));
            Console.WriteLine($"typed record: ids {(same ? "identical" : "DIFFER")} ({mine.Length}/{ids.Length} tokens), field layout {(fieldsSame ? "identical" : "DIFFERS")}, answer slots {(slotsSame ? "identical" : "DIFFER")}");
            if (!same || !fieldsSame || !slotsSame) failures++;
        }

        Console.WriteLine(failures == 0 ? "PASS" : "FAIL");
        return failures == 0 ? 0 : 1;
    }

    /// <summary>Answers a request JSON file (or stdin) and prints the response.</summary>
    private static int Predict(Options options)
    {
        var model = options.Require("model");
        var input = options.Positional.FirstOrDefault() ?? options.TryGet("request");
        var json  = input is null or "-" ? Console.In.ReadToEnd() : File.ReadAllText(input);
        using var runtime = new Clairic.Runtime.ClairicRuntime(model, FormatOption(options));
        if (!options.Has("quiet")) runtime.Log = message => Console.Error.WriteLine($"[{DateTime.Now:HH:mm:ss}] {message}");
        runtime.Generator.MaxBatch = options.GetInt("batch", runtime.Generator.MaxBatch);
        var response = runtime.Predict((System.Text.Json.Nodes.JsonObject)System.Text.Json.Nodes.JsonNode.Parse(json)!);
        var text = Clairic.Runtime.PyJson.Dumps(response);
        Console.WriteLine(options.Has("compact") ? text : System.Text.Json.Nodes.JsonNode.Parse(text)!.ToJsonString(new System.Text.Json.JsonSerializerOptions { WriteIndented = true, Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping }));
        return 0;
    }

    /// <summary>Compares the C# grammar masks with xgrammar's (validation/dump_grammar_reference.py), token by token.</summary>
    private static int ValidateGrammar(Options options)
    {
        var model     = options.Require("model");
        var tokenizer = Clairic.Text.QwenTokenizer.FromFile(Path.Combine(model, "tokenizer.json"));
        var eos       = tokenizer.TokenToId("<|im_end|>");
        var trie      = new Clairic.Generation.TokenTrie(tokenizer, eos);
        using var document = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(options.Require("cases")));
        var failures = 0;
        var steps    = 0;
        foreach (var testCase in document.RootElement.EnumerateArray())
        {
            var kind = testCase.GetProperty("kind").GetString();
            var grammar = kind switch
            {
                "substring" => Clairic.Generation.Grammars.Substring(
                    testCase.GetProperty("source").GetString()!,
                    testCase.GetProperty("nullable").GetBoolean(),
                    testCase.GetProperty("normalized").ValueKind == System.Text.Json.JsonValueKind.String ? testCase.GetProperty("normalized").GetString() : null),
                "literals" => Clairic.Generation.Grammars.Literals(testCase.GetProperty("literals").EnumerateArray().Select(l => l.GetString()!)),
                _ => Clairic.Generation.Grammars.JsonSchema(System.Text.Json.Nodes.JsonNode.Parse(testCase.GetProperty("schema").GetRawText())!),
            };

            foreach (var walk in testCase.GetProperty("walks").EnumerateArray())
            {
                var state  = grammar.Initial;
                var tokens = walk.GetProperty("tokens").EnumerateArray().Select(t => t.GetInt32()).ToArray();
                var masks  = walk.GetProperty("masks").EnumerateArray().Select(m => Convert.FromBase64String(m.GetString()!)).ToArray();
                for (int step = 0; step < tokens.Length; step++)
                {
                    var allowed = new HashSet<int>();
                    var next    = new Dictionary<int, int>();
                    trie.Walk(grammar, state, (token, to) => { allowed.Add(token); next[token] = to; });
                    if (grammar.IsAccepting(state)) allowed.Add(eos);
                    var expected = new HashSet<int>();
                    for (int id = 0; id < masks[step].Length * 8; id++) if ((masks[step][id >> 3] & (1 << (id & 7))) != 0) expected.Add(id);
                    var missing = expected.Except(allowed).ToList();
                    var extra   = allowed.Except(expected).ToList();
                    steps++;
                    if (missing.Count > 0 || extra.Count > 0)
                    {
                        failures++;
                        string Show(IEnumerable<int> ids) => string.Join(" ", ids.Take(8).Select(i => System.Text.Json.JsonSerializer.Serialize(tokenizer.IdToToken(i) ?? $"#{i}")));
                        Console.WriteLine($"  {kind} '{walk.GetProperty("path").GetString()}' step {step}: {allowed.Count} vs {expected.Count} allowed; xgrammar only: {missing.Count} [{Show(missing)}]; C# only: {extra.Count} [{Show(extra)}]");
                    }

                    if (tokens[step] == eos) break;
                    state = next.TryGetValue(tokens[step], out var to) ? to : Clairic.Generation.ByteAutomaton.Dead;
                }
            }
        }

        Console.WriteLine($"{(failures == 0 ? "PASS" : "FAIL")}: {steps - failures} of {steps} token masks identical to xgrammar");
        return failures == 0 ? 0 : 1;
    }

    /// <summary>
    /// Runs the whole typed pipeline in C# from the reference request (images included: decode, resize, vision tower,
    /// feature scatter, 3-D rotary positions, backbone, head, decoding) and compares hidden states and answers.
    /// </summary>
    private static int ValidateTyped(Options options)
    {
        var model     = options.Require("model");
        var reference = new Reference(options.Require("reference"));
        using var runtime = new Clairic.Runtime.ClairicRuntime(model, FormatOption(options));
        var request   = (System.Text.Json.Nodes.JsonObject)System.Text.Json.Nodes.JsonNode.Parse(reference.Manifest.GetProperty("request").GetRawText())!;
        var plan      = runtime.Encode(request);
        if (options.TryGet("pixels") is { } pixelsFile)
        {
            // Substitute the reference processor's pixels (dump_vision_reference.py's pixel_values.f32) for ours.
            var bytes  = File.ReadAllBytes(pixelsFile);
            var pixels = new float[bytes.Length / 4];
            Buffer.BlockCopy(bytes, 0, pixels, 0, bytes.Length);
            var mine = plan.Media[0];
            Console.WriteLine($"pixels vs reference: {Comparison.Of(mine.Pixels, pixels)}");
            plan.Media[0] = new ImagePatches { Pixels = pixels, GridT = mine.GridT, GridH = mine.GridH, GridW = mine.GridW, PatchSize = mine.PatchSize };
        }

        if (options.TryGet("dump-inputs") is { } inputsFile)
        {
            var (embeddings, positions, delta) = runtime.Model.Prepare(new MultimodalPrompt { Ids = plan.Typed!.Ids, Images = plan.Media });
            var bytes = new byte[embeddings.Length * 4];
            Buffer.BlockCopy(embeddings, 0, bytes, 0, bytes.Length);
            File.WriteAllBytes(inputsFile, bytes);
            File.WriteAllText(inputsFile + ".positions.json", System.Text.Json.JsonSerializer.Serialize(new { t = positions.T, h = positions.H, w = positions.W, delta }));
        }

        if (options.TryGet("embeddings") is { } embeddingsFile)
        {
            // Run the backbone on given embeddings (e.g. Transformers' post-scatter inputs) with the C# positions.
            var (_, positions, _) = runtime.Model.Prepare(new MultimodalPrompt { Ids = plan.Typed!.Ids, Images = plan.Media });
            var bytes = File.ReadAllBytes(embeddingsFile);
            var given = new float[bytes.Length / 4];
            Buffer.BlockCopy(bytes, 0, given, 0, bytes.Length);
            var hiddenStates = runtime.Model.Text.Forward(given, plan.Typed.Ids.Length, positions, runtime.Model.Text.CreateCache());
            Console.WriteLine($"final hidden from given embeddings: {Comparison.Of(hiddenStates, reference.Read("typed_hidden"))}");
            return 0;
        }

        var watch     = Stopwatch.StartNew();
        var decoded   = runtime.ReadTyped(plan, out var states);
        Console.WriteLine($"typed forward: {plan.Typed!.Ids.Length} tokens, {plan.Media.Count} image(s), {watch.Elapsed.TotalSeconds:F1} s");
        if (options.TryGet("dump") is { } dumpFile)
        {
            var bytes = new byte[states.Length * 4];
            Buffer.BlockCopy(states, 0, bytes, 0, bytes.Length);
            File.WriteAllBytes(dumpFile, bytes);
        }

        var check = Comparison.Of(states, reference.Read("typed_hidden"));
        Console.WriteLine($"final hidden    {check}");
        var mismatches = 0;
        foreach (var (name, prediction) in decoded)
        {
            foreach (var property in reference.Manifest.GetProperty("decoded").GetProperty(name).EnumerateObject())
            {
                var same = CompareJson(prediction[property.Name], property.Value, 2e-2);
                if (!same) mismatches++;
                if (!same || property.Name is "value" or "confidence" or "p_null")
                {
                    Console.WriteLine($"  {(same ? "ok  " : "DIFF")} {name}.{property.Name}: C# {prediction[property.Name]?.ToJsonString() ?? "null"} / ref {property.Value.GetRawText()}");
                }
            }
        }

        var tolerance = double.Parse(options.Get("tolerance", "1e-2"), System.Globalization.CultureInfo.InvariantCulture);
        var passed = check.RelativeL2 <= tolerance && mismatches == 0;
        Console.WriteLine($"{(passed ? "PASS" : "FAIL")}: hidden rel-L2 {check.RelativeL2:E2}, {mismatches} decoded mismatches");
        return passed ? 0 : 1;
    }

    /// <summary>Matrix-product throughput for each weight format at the backbone's MLP shape.</summary>
    private static int Bench(Options options)
    {
        int n = options.GetInt("n", 12288), k = options.GetInt("k", 4096);
        var random = new Random(1);
        var w = new float[(long)n * k];
        for (long i = 0; i < w.Length; i++) w[i] = (float)(random.NextDouble() - 0.5);
        var matrices = new List<WeightMatrix> { new F32Matrix(w, n, k) };
        var bf16 = w.Select(BFloat16.FromSingle).ToArray();
        var handle = System.Runtime.InteropServices.GCHandle.Alloc(bf16, System.Runtime.InteropServices.GCHandleType.Pinned);
        unsafe { matrices.Add(new BF16Matrix((ushort*)handle.AddrOfPinnedObject(), n, k)); }
        matrices.Add(new QuantizedMatrix(WeightFormat.Q8_0, QuantizedMatrix.Quantize(WeightFormat.Q8_0, w, n, k), n, k));
        matrices.Add(new QuantizedMatrix(WeightFormat.Q4_0, QuantizedMatrix.Quantize(WeightFormat.Q4_0, w, n, k), n, k));
        foreach (var m in new[] { 1, 4, 64, 256 })
        {
            var x = new float[m * k];
            for (int i = 0; i < x.Length; i++) x[i] = (float)(random.NextDouble() - 0.5);
            var y = new float[m * n];
            foreach (var matrix in matrices)
            {
                matrix.MatMul(x, m, y);
                var watch = Stopwatch.StartNew();
                var runs  = 0;
                while (watch.ElapsedMilliseconds < 1000) { matrix.MatMul(x, m, y); runs++; }
                var seconds = watch.Elapsed.TotalSeconds / runs;
                Console.WriteLine($"m={m,4} {matrix.Format,-5} {seconds * 1000,8:F2} ms  {2.0 * m * n * k / seconds / 1e9,7:F1} GFLOP/s  {matrix.ByteSize / seconds / 1e9,6:F1} GB/s weights");
            }
        }

        handle.Free();
        return 0;
    }
}
