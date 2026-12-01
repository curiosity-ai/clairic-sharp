using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Nodes;
using Clairic.Generation;
using Clairic.Head;
using Clairic.Imaging;
using Clairic.Models;
using Clairic.Numerics;
using Clairic.Text;

namespace Clairic.Runtime;

/// <summary>
/// Clairic Flash in C#: answers a System One: Extract request (a state, optional images, typed fields) with typed
/// values and scores, as the released <c>clairic_runtime</c> does. Scalar fields are generated under grammars
/// (grounded in the source where the reference grounds them); dates, times, computed numbers, durations, estimates
/// and forecasts are read by the typed head.
/// </summary>
public sealed class ClairicRuntime : IDisposable
{
    public const string ModelId         = "clairic-flash";
    public const int    ContextWindow   = 65_536;
    public const int    MaxOutputTokens = 256;
    public const int    MaxLength       = 65_273;
    public const int    MaxImages       = 4;
    private const int   ListWave        = 4;

    private readonly TokenTrie _trie;

    public ClairicRuntime(string directory, WeightFormat? format = null)
    {
        Model     = new Qwen35Model(directory, format);
        Tokenizer = QwenTokenizer.FromFile(Path.Combine(directory, "tokenizer.json"));
        Head      = new ClairicHead(directory);
        Eos       = Tokenizer.TokenToId(ArPrompts.Eos);
        NullToken = Tokenizer.TokenToId("null");
        _trie     = new TokenTrie(Tokenizer, Eos);
        Generator = new Generator(Model, _trie, Eos);
        if (Tokenizer.Encode("null") is not [var single] || single != NullToken) throw new InvalidDataException("null must be one token for confidence scoring");
    }

    public Qwen35Model    Model     { get; }
    public QwenTokenizer  Tokenizer { get; }
    public ClairicHead    Head      { get; }
    public Generator      Generator { get; }
    public int            Eos       { get; }
    public int            NullToken { get; }

    /// <summary>Progress messages.</summary>
    public Action<string>? Log
    {
        get => Generator.Log;
        set => Generator.Log = value;
    }

    internal sealed class Task
    {
        public required string Name;
        public required int[]  Ids;
        public required ByteAutomaton Grammar;
        public IReadOnlyList<ImagePatches> Images = [];
        public SourceGrounding? Evidence;
    }

    /// <summary>Everything a request turns into before inference: the prompts, their grammars and the typed record.</summary>
    public sealed class Plan
    {
        public required string                    State;
        public required FieldMap                  Fields;
        public required ExtractionRecord          Record;
        public required List<ImagePatches>        Media;
        public required int[]                     StateIds;
        public required List<string>              Names;
        internal Dictionary<string, Task> Tasks = [];
        public required SourceGrounding?          Source;
        public required EncodedRecord?            Typed;
        public required bool                      IncludeQuantiles;
        public required bool                      ReturnState;

        public IReadOnlyDictionary<string, int[]> Prompts => Tasks.ToDictionary(t => t.Key, t => t.Value.Ids);
    }

    /// <summary>Validates and encodes a request (no inference).</summary>
    public Plan Encode(JsonObject request)
    {
        var (state, fields, images, referenceDate, includeQuantiles, returnState) = ParseRequest(request);
        var hasMedia = images.Count > 0;

        // Field rewrites that run before expansion.
        var routed    = RequestExpansion.ExplicitTemporalFields(fields);
        var automatic = new FieldMap(fields.Where(f => !ReferenceEquals(routed[f.Name], f.Spec)).Select(f => (f.Name, f.Spec)));
        if (hasMedia)
        {
            routed = new FieldMap(routed.Select(f => FieldSchema.Str(f.Spec, "type") == "text" && !FieldSchema.Bool(f.Spec, "knowledge")
                ? (f.Name, CopyWith(f.Spec, "instructions", FieldSchema.Instructions(f.Spec) + ArPrompts.ImageCopyInstruction))
                : f));
        }

        var record = RequestExpansion.Expand(state, routed, referenceDate, hasMedia);
        // The reference keeps pixel values as bfloat16 in its media payload, so the vision tower sees them rounded.
        var media  = images.Select(i => Model.Processor.Process(i)).Select(RoundPixels).ToList();
        var mergeUnit = Model.Config.Vision.SpatialMergeSize * Model.Config.Vision.SpatialMergeSize;

        // Autoregressive prompts.
        var names  = ArPrompts.Names(record);
        var tasks  = new Dictionary<string, Task>(StringComparer.Ordinal);
        var source = names.Count > 0 && !hasMedia ? new SourceGrounding(state, normalizeWhitespace: true) : null;
        var stateIds = Tokenizer.Encode(state, splitSpecialTokens: true);
        const string header = "<|im_start|>user\n";
        const string footer = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        var footerIds = Tokenizer.Encode(footer);
        foreach (var name in names)
        {
            var spec = record.Fields[name];
            int[] ids;
            if (hasMedia)
            {
                var prefix = header + string.Concat(media.Select(m => "<|vision_start|>" + string.Concat(Enumerable.Repeat("<|image_pad|>", m.MergedTokens(Model.Config.Vision.SpatialMergeSize))) + "<|vision_end|>"));
                var tail   = ArPrompts.Instruction(record, name).TrimEnd() + (state.Length > 0 ? "\n\nDocument:\n" : footer);
                ids = [.. Tokenizer.Encode(prefix), .. Tokenizer.Encode(tail), .. (state.Length > 0 ? [.. stateIds, .. footerIds] : Array.Empty<int>())];
            }
            else
            {
                ids = [.. Tokenizer.Encode(header + ArPrompts.Instruction(record, name) + "\n\nDocument:\n"), .. stateIds, .. footerIds];
            }

            if (ids.Length > MaxLength) throw new ArgumentException("AR input exceeds the model context; no input was truncated");
            var grounded = source is not null && SourceGrounding.Applies(spec, hasMedia);
            tasks[name] = new Task
            {
                Name     = name,
                Ids      = ids,
                Images   = media,
                Evidence = grounded ? source : null,
                Grammar  = (grounded ? source!.Constraint(spec) : null) ?? Grammars.JsonSchema(ArPrompts.Schema(spec)),
            };
        }

        // Typed readout: the original fields (automatic temporal reads included as their typed kinds).
        var typedRecord = automatic.Count == 0 ? record : RequestExpansion.Expand(state, new FieldMap(fields.Select(f => automatic.Contains(f.Name) ? (f.Name, automatic[f.Name]) : f)), referenceDate, hasMedia);
        var typedFields = ArPrompts.TypedFields(typedRecord);
        EncodedRecord? item = null;
        if (typedFields is not null)
        {
            var mediaIds = hasMedia ? Tokenizer.Encode(string.Concat(media.Select(m => "<|vision_start|>" + string.Concat(Enumerable.Repeat("<|image_pad|>", m.MergedTokens(Model.Config.Vision.SpatialMergeSize))) + "<|vision_end|>")) + "\n") : [];
            item = TypedRecordEncoder.Encode(Tokenizer, typedFields, state, referenceDate, MaxLength, mediaIds);
            if (item is null || item.Text != state) throw new ArgumentException("Typed fields and input must fit one complete context");
        }

        return new Plan
        {
            State = state, Fields = fields, Record = record, Media = media, StateIds = stateIds, Names = names, Tasks = tasks,
            Source = source, Typed = item, IncludeQuantiles = includeQuantiles, ReturnState = returnState,
        };
    }

    /// <summary>Answers a request given as JSON (the README's request format); returns the response JSON.</summary>
    public JsonObject Predict(JsonObject request, CancellationToken cancellation = default)
    {
        var watch = Stopwatch.StartNew();
        var plan  = Encode(request);
        var (state, fields, record, media, stateIds, names, tasks, source, item) = (plan.State, plan.Fields, plan.Record, plan.Media, plan.StateIds, plan.Names, plan.Tasks, plan.Source, plan.Typed);
        var (includeQuantiles, returnState, hasMedia) = (plan.IncludeQuantiles, plan.ReturnState, media.Count > 0);

        // Generation: scalar fields at once, list items in waves until a list's first null.
        var predictions = new Dictionary<string, JsonObject>(StringComparer.Ordinal);
        var lists       = record.Annotations.Where(a => a.Value.QueryFields is not null).ToDictionary(a => a.Key, a => a.Value.QueryFields!.Where(tasks.ContainsKey).ToList());
        var itemNames   = lists.Values.SelectMany(q => q).ToHashSet();
        var pending     = names.Where(n => !itemNames.Contains(n)).ToList();
        var cursor      = lists.ToDictionary(l => l.Key, _ => 0);
        var unexecuted  = 0;
        while (true)
        {
            foreach (var (parent, queries) in lists)
            {
                if (cursor[parent] < 0) continue;
                pending.AddRange(queries.Skip(cursor[parent]).Take(ListWave));
            }

            if (pending.Count == 0) break;
            Log?.Invoke($"generating {pending.Count} field(s): {string.Join(", ", pending.Take(6))}{(pending.Count > 6 ? ", ..." : "")}");
            foreach (var (name, prediction) in Run(pending.Select(n => tasks[n]).ToList(), record, source, hasMedia, cancellation)) predictions[name] = prediction;
            pending.Clear();
            foreach (var (parent, queries) in lists)
            {
                if (cursor[parent] < 0) continue;
                var wave = queries.Skip(cursor[parent]).Take(ListWave).ToList();
                cursor[parent] += wave.Count;
                if (wave.Any(n => predictions[n]["value"] is null) || cursor[parent] >= queries.Count) cursor[parent] = -1;
            }
        }

        foreach (var (parent, queries) in lists) unexecuted += queries.Count(q => !predictions.ContainsKey(q));

        // Null recovery: retry null answers with a recovery (or computation) instruction.
        var retryInputTokens = 0;
        var recovery = names.Where(n => predictions.TryGetValue(n, out var p)
                && ((p["valid"]!.GetValue<bool>() && p["value"] is null) || p["failure_reason"]?.GetValue<string>() == "not_in_source")
                && !FieldSchema.Bool(record.Fields[n], "knowledge") && !record.PrintedTemporal.ContainsKey(n) && !record.PrintedNumbers.ContainsKey(n)
                && (FieldSchema.Type(record.Fields[n]) == "number" || (FieldSchema.Type(record.Fields[n]) == "text" && state.Length > 0))
                && record.Parent(n) is null)
            .ToList();
        if (recovery.Count > 0)
        {
            var original = Tokenizer.Encode(ArPrompts.ExtractionInstruction);
            var retries  = new List<Task>();
            foreach (var name in recovery)
            {
                var task    = tasks[name];
                var matches = Enumerable.Range(0, task.Ids.Length - original.Length + 1).Where(i => task.Ids.AsSpan(i, original.Length).SequenceEqual(original)).ToList();
                if (matches.Count != 1) continue;
                var replacement = Tokenizer.Encode(task.Evidence is not null ? ArPrompts.ComputationInstruction : ArPrompts.RecoveryInstruction);
                int[] prompt = [.. task.Ids[..matches[0]], .. replacement, .. task.Ids[(matches[0] + original.Length)..]];
                if (prompt.Length <= MaxLength) retries.Add(new Task { Name = name, Ids = prompt, Grammar = task.Grammar, Images = task.Images, Evidence = task.Evidence });
            }

            if (retries.Count > 0)
            {
                Log?.Invoke($"recovering {retries.Count} null field(s)");
                var alternatives = Run(retries, record, source, hasMedia, cancellation);
                foreach (var retry in retries)
                {
                    var alternative = alternatives[retry.Name];
                    var previous    = predictions[retry.Name];
                    var tokens      = previous["tokens"]!.GetValue<int>() + alternative["tokens"]!.GetValue<int>();
                    var accepted = alternative["valid"]!.GetValue<bool>() && alternative["value"] is not null
                        && (alternative["grounding_method"]?.GetValue<string>() is "literal_source" or "whitespace_normalized_source"
                            || FieldSchema.Type(record.Fields[retry.Name]) == "number"
                            || (alternative["span"] is not null && (alternative["confidence"]?.GetValue<double>() ?? 0) > (alternative["p_null"]?.GetValue<double>() ?? 1)));
                    if (accepted)
                    {
                        alternative["null_recovered"] = true;
                        predictions[retry.Name] = alternative;
                    }

                    predictions[retry.Name]["tokens"] = tokens;
                    predictions[retry.Name]["retry_input_tokens"] = retry.Ids.Length;
                    retryInputTokens += retry.Ids.Length;
                }
            }
        }

        // Typed readout.
        if (item is not null)
        {
            Log?.Invoke($"typed readout of {item.Fields.Count} field(s), {item.Ids.Length} tokens");
            foreach (var (name, prediction) in ReadTyped(item, media)) predictions.TryAdd(name, prediction);
        }

        NormalizePrinted(record, predictions, hasMedia);
        var merged = AssembleLists(record, predictions);
        var truncated = names.Where(n => record.Parent(n) is null).Any(n => !predictions[n]["valid"]!.GetValue<bool>());
        foreach (var (parent, annotation) in record.Annotations.Where(a => a.Value.QueryFields is not null))
        {
            var queries = annotation.QueryFields!;
            var used = new List<JsonObject>();
            foreach (var child in queries)
            {
                if (!predictions.TryGetValue(child, out var p)) break;
                used.Add(p);
                if (p["value"] is null) break;
            }

            if (used.Count == 0) continue;
            var valid    = used.All(c => c["valid"]?.GetValue<bool>() ?? true);
            var complete = valid && used[^1]["value"] is null && (used[^1]["complete"]?.GetValue<bool>() ?? true);
            var answer   = merged[parent];
            answer["valid"]         = valid;
            answer["complete"]      = complete;
            answer["p_null"]        = used[0]["p_null"]?.DeepClone();
            answer["p_null_method"] = "first_item_null_probability";
            answer["p_nulls"]       = new JsonArray(used.Where(c => c["value"] is not null).Select(c => c["p_null"]?.DeepClone()).ToArray());
            if (used.All(c => c["decoder"]?.GetValue<string>() == ArPrompts.Version))
            {
                answer["confidence"] = 0.0;
                if (used.All(c => c.ContainsKey("log_probability")))
                {
                    var logProbability = used.Sum(c => c["log_probability"]!.GetValue<double>());
                    answer["confidence"]        = complete ? Math.Exp(Math.Min(0.0, logProbability)) : 0.0;
                    answer["log_probability"]   = logProbability;
                    answer["confidence_method"] = "ar_sequence_probability";
                }

                answer["spans"] = new JsonArray(used.Where(c => c["value"] is not null).Select(c => c["span"]?.DeepClone()).ToArray());
            }

            truncated |= !complete;
        }

        foreach (var (name, steps) in record.Forecasts)
        {
            var stepPredictions = steps.Select(s => merged[s]).ToList();
            var forecast = new JsonObject();
            foreach (var key in new[] { "value", "median", "p10", "p90" }) forecast[key] = new JsonArray(stepPredictions.Select(p => p[key]?.DeepClone()).ToArray());
            forecast["steps"] = new JsonArray(stepPredictions.Select(p => (JsonNode?)p.DeepClone()).ToArray());
            merged[name] = forecast;
        }

        var answers = new JsonObject();
        foreach (var (name, spec) in fields)
        {
            var answer = new JsonObject { ["type"] = FieldSchema.Type(spec) };
            foreach (var (key, value) in merged[name]) answer[key] = value?.DeepClone();
            answers[name] = includeQuantiles ? answer : WithoutQuantiles(answer);
        }

        var executed      = names.Where(predictions.ContainsKey).ToList();
        var stateTokens   = stateIds.Length;
        var imageTokens   = media.Sum(m => m.MergedTokens(Model.Config.Vision.SpatialMergeSize));
        var inputTokens   = executed.Sum(n => tasks[n].Ids.Length) + (item?.Ids.Length ?? 0) + retryInputTokens;
        var work          = executed.Count + (item is null ? 0 : 1);
        var outputTokens  = executed.Sum(n => predictions[n]["tokens"]!.GetValue<int>());
        var passes        = executed.Select(n => predictions[n]["tokens"]!.GetValue<int>()).Append(1).Max();
        var response = new JsonObject
        {
            ["model"]     = ModelId,
            ["answers"]   = answers,
            ["truncated"] = truncated,
            ["usage"]     = new JsonObject
            {
                ["state_tokens"]  = stateTokens,
                ["image_tokens"]  = imageTokens,
                ["schema_tokens"] = Math.Max(0, inputTokens - (stateTokens + imageTokens) * work),
                ["input_tokens"]  = inputTokens,
                ["output_tokens"] = outputTokens,
                ["passes"]        = passes,
            },
        };
        if (returnState) response["state_text"] = state;
        _ = unexecuted;
        Log?.Invoke($"done in {watch.Elapsed.TotalSeconds:F1} s");
        return response;
    }

    private static ImagePatches RoundPixels(ImagePatches patches)
    {
        var pixels = patches.Pixels;
        for (int i = 0; i < pixels.Length; i++) pixels[i] = BFloat16.Round(pixels[i]);
        return patches;
    }

    private static JsonObject CopyWith(JsonObject spec, string key, string value)
    {
        var copy = (JsonObject)spec.DeepClone();
        copy[key] = value;
        return copy;
    }

    private static JsonObject WithoutQuantiles(JsonObject answer)
    {
        var copy = new JsonObject();
        foreach (var (key, value) in answer)
        {
            if (key == "quantiles") continue;
            copy[key] = key == "steps" && value is JsonArray steps
                ? new JsonArray(steps.Select(s => (JsonNode?)WithoutQuantiles((JsonObject)s!)).ToArray())
                : value?.DeepClone();
        }

        return copy;
    }

    private Dictionary<string, JsonObject> Run(List<Task> tasks, ExtractionRecord record, SourceGrounding? source, bool hasMedia, CancellationToken cancellation)
    {
        var generation = Generator.Generate(tasks.Select(t => new GenerationTask
        {
            Name         = t.Name,
            Ids          = t.Ids,
            Grammar      = t.Grammar,
            Images       = t.Images,
            MaxNewTokens = MaxOutputTokens,
            ScoreTokens  = [NullToken],
        }).ToList(), cancellation);

        var results = new Dictionary<string, JsonObject>(StringComparer.Ordinal);
        for (int i = 0; i < tasks.Count; i++)
        {
            var spec       = record.Fields[tasks[i].Name];
            var provenance = !hasMedia && !FieldSchema.Bool(spec, "knowledge") ? source : null;
            results[tasks[i].Name] = ScalarResult.From(generation[i], spec, Tokenizer, Eos, NullToken, record.Input, tasks[i].Evidence, provenance);
        }

        return results;
    }

    /// <summary>The typed head over one forward pass of the typed prompt.</summary>
    private Dictionary<string, JsonObject> ReadTyped(EncodedRecord item, IReadOnlyList<ImagePatches> images) => ReadTyped(item, images, out _);

    /// <summary>The typed readout of a plan, with the backbone's final hidden states (for validation).</summary>
    public Dictionary<string, JsonObject> ReadTyped(Plan plan, out float[] states)
    {
        if (plan.Typed is null) throw new InvalidOperationException("The request has no typed fields");
        return ReadTyped(plan.Typed, plan.Media, out states);
    }

    private Dictionary<string, JsonObject> ReadTyped(EncodedRecord item, IReadOnlyList<ImagePatches> images, out float[] states)
    {
        var prompt = new MultimodalPrompt { Ids = item.Ids, Images = images };
        var (embeddings, positions, _) = Model.Prepare(prompt);
        var cache  = Model.Text.CreateCache();
        var hidden = Model.Text.Config.HiddenSize;
        states = new float[(long)item.Ids.Length * hidden];
        for (int start = 0; start < item.Ids.Length; start += 1024)
        {
            var count  = Math.Min(1024, item.Ids.Length - start);
            var output = Model.Text.Forward(embeddings[(start * hidden)..((start + count) * hidden)], count, positions.Slice(start, count), cache);
            output.CopyTo(states.AsSpan((long)start * hidden));
        }

        var fields  = item.Fields.Select(f => new HeadField(f.Kind, f.Query, f.Items)).ToList();
        var output2 = Head.Forward(states, item.InputStart, item.InputStart + item.Offsets.Count, fields);
        var decode  = item.Fields.Select(f => new DecodeField(f.Name, f.Kind, item.Specs[f.Name])).ToList();
        return HeadDecoder.Decode(output2, decode, item.Text, item.Offsets, images.Count > 0);
    }

    /// <summary><c>printed_temporal.normalize_predictions</c> and the scalar half of <c>printed_numbers.normalize_predictions</c>.</summary>
    private static void NormalizePrinted(ExtractionRecord record, Dictionary<string, JsonObject> predictions, bool hasMedia)
    {
        foreach (var (name, kind) in record.PrintedTemporal)
        {
            if (!predictions.TryGetValue(name, out var answer) || !(answer["valid"]?.GetValue<bool>() ?? false)) continue;
            var printed = answer["value"];
            answer["printed_value"] = printed?.DeepClone();
            if (printed is not null && !hasMedia && (printed.GetValueKind() != JsonValueKind.String || !record.Input.Contains(printed.GetValue<string>(), StringComparison.Ordinal)))
            {
                answer["value"] = null;
                answer["valid"] = false;
                answer["confidence"] = 0.0;
                answer["span"] = null;
                answer["failure_reason"] = "not_in_source";
                continue;
            }

            try
            {
                answer["value"] = printed is null ? null : PrintedValues.Temporal(printed.GetValue<string>(), kind);
                answer["normalization_method"] = "printed_temporal_v1";
            }
            catch (FormatException)
            {
                answer["value"] = null;
                answer["valid"] = false;
                answer["confidence"] = 0.0;
                answer["failure_reason"] = "invalid_printed_temporal";
            }
        }

        foreach (var (name, spec) in record.PrintedNumbers)
        {
            if (!predictions.TryGetValue(name, out var answer) || !(answer["valid"]?.GetValue<bool>() ?? false)) continue;
            var raw = answer["value"];
            try
            {
                if (raw is not null && !hasMedia && (raw.GetValueKind() != JsonValueKind.String || !record.Input.Contains(raw.GetValue<string>(), StringComparison.Ordinal))) throw new FormatException("not_in_source");
                answer["value"] = raw is null ? null : PrintedValues.Number(raw.GetValue<string>(), spec);
                answer["printed_value"] = raw?.DeepClone();
                answer["normalization_method"] = "printed_number_v1";
            }
            catch (Exception error) when (error is FormatException or OverflowException or InvalidOperationException)
            {
                answer["value"] = null;
                answer["valid"] = false;
                answer["confidence"] = 0.0;
                answer["span"] = null;
                answer["failure_reason"] = error.Message == "not_in_source" ? "not_in_source" : "invalid_printed_number";
            }
        }
    }

    /// <summary><c>schema.assemble_list_predictions</c>: a list is its items up to the first null.</summary>
    private static Dictionary<string, JsonObject> AssembleLists(ExtractionRecord record, Dictionary<string, JsonObject> predictions)
    {
        var merged = predictions.ToDictionary(p => p.Key, p => p.Value, StringComparer.Ordinal);
        foreach (var (parent, spec) in record.Fields)
        {
            if (FieldSchema.Type(spec) != "list" || !record.Annotations.TryGetValue(parent, out var annotation) || annotation.QueryFields is null) continue;
            var values = new JsonArray();
            var confidences = new List<double?>();
            var probabilities = new List<double?>();
            foreach (var name in annotation.QueryFields)
            {
                if (!predictions.TryGetValue(name, out var item)) break;
                if (item["value"] is null)
                {
                    probabilities.Add(item["p_null"]?.GetValue<double>());
                    break;
                }

                values.Add(item["value"]!.DeepClone());
                confidences.Add(item["confidence"]?.GetValue<double>());
                probabilities.Add(item.ContainsKey("p_null") && item.ContainsKey("confidence") ? (1.0 - item["p_null"]!.GetValue<double>()) * item["confidence"]!.GetValue<double>() : null);
            }

            var assembled = new JsonObject { ["value"] = values };
            if (confidences.All(c => c is not null)) assembled["confidences"] = new JsonArray(confidences.Select(c => (JsonNode?)JsonValue.Create(c!.Value)).ToArray());
            if (probabilities.Count > 0 && probabilities.All(p => p is not null)) assembled["confidence"] = probabilities.Aggregate(1.0, (a, p) => a * p!.Value);
            merged[parent] = assembled;
        }

        return merged;
    }

    private (string State, FieldMap Fields, List<RasterImage> Images, string? ReferenceDate, bool IncludeQuantiles, bool ReturnState) ParseRequest(JsonObject request)
    {
        var allowed = new[] { "model", "state", "images", "documents", "fields", "reference_date", "options" };
        var extra   = request.Select(p => p.Key).Except(allowed).ToList();
        if (extra.Count > 0) throw new ArgumentException($"Unknown request keys: {string.Join(", ", extra)}");
        if (request["model"] is JsonValue model && model.GetValue<string>() is var id && id is not (ModelId or "@cf/cloudflare/" + ModelId or "clairic-v2" or "@cf/cloudflare/clairic-v2"))
        {
            throw new ArgumentException($"Unsupported model '{id}'. Use '{ModelId}'.");
        }

        var state = request["state"] switch
        {
            null => "",
            JsonValue v when v.GetValueKind() == JsonValueKind.String => v.GetValue<string>(),
            var other => PyJson.Dumps(other),
        };
        if (request["documents"] is JsonArray { Count: > 0 }) throw new NotSupportedException("PDF documents are not supported by the C# runtime; render the pages and send them as images");
        if (request["fields"] is not JsonObject fieldsNode || fieldsNode.Count == 0) throw new ArgumentException("fields must declare at least one field");
        var fields = new FieldMap(fieldsNode.Select(p => (p.Key, p.Value as JsonObject ?? throw new ArgumentException($"field {p.Key} must be an object"))));

        var images = new List<RasterImage>();
        if (request["images"] is JsonArray imageNodes)
        {
            if (imageNodes.Count > MaxImages) throw new ArgumentException($"At most {MaxImages} images are accepted");
            var total = 0L;
            foreach (var node in imageNodes)
            {
                var (bytes, rotation) = EmbeddedImage.Decode(node);
                total += bytes.Length;
                if (total > EmbeddedImage.MaxTotalBytes) throw new ArgumentException("Embedded images exceed 8 MiB combined");
                var image = RasterImage.Decode(bytes);
                image = rotation is { } explicitRotation
                    ? (explicitRotation != 0 ? image.Rotate(explicitRotation) : image)
                    : DocumentOrientation.Orient(image);
                images.Add(Qwen35ImageProcessor.FocusDocument(image));
            }
        }

        if (state.Trim().Length == 0 && images.Count == 0) throw new ArgumentException("state must be non-empty when no images are sent");
        var options = request["options"] as JsonObject;
        return (
            state,
            fields,
            images,
            request["reference_date"]?.GetValue<string>(),
            options?["include_quantiles"]?.GetValue<bool>() ?? false,
            options?["return_state_text"]?.GetValue<bool>() ?? false);
    }

    public void Dispose() => Model.Dispose();
}

/// <summary>Embedded images as the request carries them: a data URI, or <c>{content_type, base64, rotation?}</c>.</summary>
public static class EmbeddedImage
{
    public const int MaxBytes      = 4 * 1024 * 1024;
    public const int MaxTotalBytes = 8 * 1024 * 1024;

    /// <summary>The image bytes and, when the request states one, the clockwise rotation to apply (else null: detect it).</summary>
    public static (byte[] Bytes, int? Rotation) Decode(JsonNode? node)
    {
        string data;
        int? rotation = null;
        if (node is JsonValue value && value.GetValueKind() == JsonValueKind.String)
        {
            var text  = value.GetValue<string>();
            var comma = text.IndexOf(',');
            if (!text.StartsWith("data:image/", StringComparison.OrdinalIgnoreCase) || comma < 0 || !text[..comma].EndsWith(";base64", StringComparison.OrdinalIgnoreCase)) throw new ArgumentException("Images must be base64 data URIs (data:image/png;base64,...)");
            data = text[(comma + 1)..];
        }
        else if (node is JsonObject obj)
        {
            data = obj["base64"]?.GetValue<string>() ?? throw new ArgumentException("An image object needs base64");
            if (obj["rotation"] is JsonValue r)
            {
                if (r.GetValueKind() != JsonValueKind.Number || !r.TryGetValue<int>(out var degrees) || degrees is not (0 or 90 or 180 or 270)) throw new ArgumentException("rotation must be 0, 90, 180 or 270 clockwise degrees");
                rotation = degrees;
            }
        }
        else
        {
            throw new ArgumentException("Unsupported image value");
        }

        var bytes = Convert.FromBase64String(data);
        if (bytes.Length > MaxBytes) throw new ArgumentException("An embedded image exceeds 4 MiB");
        return (bytes, rotation);
    }
}
