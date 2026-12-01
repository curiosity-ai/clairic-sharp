using Clairic.Models;
using Clairic.Numerics;

namespace Clairic.Generation;

/// <summary>One prompt to complete under a grammar.</summary>
public sealed class GenerationTask
{
    public required string                      Name         { get; init; }
    public required int[]                       Ids          { get; init; }
    public required ByteAutomaton               Grammar      { get; init; }
    public int                                  MaxNewTokens { get; init; } = 256;
    public IReadOnlyList<ImagePatches>          Images       { get; init; } = [];
    /// <summary>Tokens whose first-step log-probabilities (under the mask) are reported, e.g. <c>null</c>.</summary>
    public IReadOnlyList<int>                   ScoreTokens  { get; init; } = [];
}

/// <summary>What a <see cref="GenerationTask"/> produced.</summary>
public sealed class GenerationResult
{
    public required string                       Name           { get; init; }
    /// <summary>Generated ids, including the stop token when generation stopped on it.</summary>
    public required List<int>                    OutputIds      { get; init; }
    /// <summary>The masked log-probability of every generated token.</summary>
    public required List<double>                 TokenLogProbs  { get; init; }
    public required IReadOnlyDictionary<int, double> FirstScores { get; init; }
    public required bool                         Stopped        { get; init; }
    public required int                          InputTokens    { get; init; }
}

/// <summary>
/// Greedy, grammar-constrained generation for a batch of prompts — the work the reference does with
/// <c>model.generate(logits_processor=[xgrammar])</c>. Prompts that share a prefix (all of a request's fields share the
/// chat header, and the images) prefill it once; decoding then advances every active sequence in one batched step.
/// </summary>
public sealed class Generator
{
    private const int PrefillChunk = 1024;
    private const int MinSharedPrefix = 32;

    private readonly Qwen35Model        _model;
    private readonly ConstrainedDecoder _decoder;
    private readonly int                _stopToken;

    public Generator(Qwen35Model model, TokenTrie trie, int stopToken, int maxBatch = 8)
    {
        _model     = model;
        _stopToken = stopToken;
        _decoder   = new ConstrainedDecoder(trie, stopToken);
        MaxBatch   = maxBatch;
    }

    /// <summary>Sequences decoded together (each holds its own cache, ~70 MB plus 64 KB per token).</summary>
    public int MaxBatch { get; set; }

    /// <summary>Progress messages (prefill, decode steps).</summary>
    public Action<string>? Log { get; set; }

    public IReadOnlyList<GenerationResult> Generate(IReadOnlyList<GenerationTask> tasks, CancellationToken cancellation = default)
    {
        var results  = new GenerationResult[tasks.Count];
        var features = new Dictionary<IReadOnlyList<ImagePatches>, List<float[]>>(ReferenceEqualityComparer.Instance);
        var groups   = tasks.Select((task, index) => (task, index)).GroupBy(p => p.task.Images, ReferenceEqualityComparer.Instance);
        foreach (var group in groups)
        {
            var members = group.ToList();
            var images  = members[0].task.Images;
            if (images.Count > 0 && !features.ContainsKey(images))
            {
                Log?.Invoke($"encoding {images.Count} image(s)");
                features[images] = images.Select(image => _model.Vision.Encode(image)).ToList();
            }

            for (int first = 0; first < members.Count; first += MaxBatch)
            {
                cancellation.ThrowIfCancellationRequested();
                var batch = members.Skip(first).Take(MaxBatch).ToList();
                var output = Run(batch.Select(m => m.task).ToList(), images.Count > 0 ? features[images] : null, cancellation);
                for (int i = 0; i < batch.Count; i++) results[batch[i].index] = output[i];
            }
        }

        return results;
    }

    private sealed class Sequence
    {
        public required GenerationTask  Task;
        public required TextModelCache  Cache;
        public required int             RopeDelta;
        public int                      State;
        public float[]                  Logits = [];
        public List<int>                Output = [];
        public List<double>             LogProbs = [];
        public IReadOnlyDictionary<int, double> FirstScores = new Dictionary<int, double>();
        public bool                     Done;
        public bool                     Stopped;
    }

    private GenerationResult[] Run(List<GenerationTask> tasks, List<float[]>? imageFeatures, CancellationToken cancellation)
    {
        var text   = _model.Text;
        var hidden = text.Config.HiddenSize;

        var prepared = tasks.Select(task => _model.Prepare(new MultimodalPrompt { Ids = task.Ids, Images = task.Images }, imageFeatures)).ToList();
        var shared   = tasks.Count > 1 ? CommonPrefix(tasks.Select(t => t.Ids).ToList()) : 0;
        shared = Math.Min(shared, tasks.Min(t => t.Ids.Length) - 1);
        TextModelCache? prefixCache = null;
        if (shared >= MinSharedPrefix)
        {
            prefixCache = text.CreateCache();
            Prefill(prepared[0].Embeddings, prepared[0].Positions, 0, shared, prefixCache);
            Log?.Invoke($"prefilled {shared} shared tokens");
        }
        else
        {
            shared = 0;
        }

        var sequences = new List<Sequence>();
        for (int i = 0; i < tasks.Count; i++)
        {
            cancellation.ThrowIfCancellationRequested();
            var cache = prefixCache?.Clone() ?? text.CreateCache();
            var last  = Prefill(prepared[i].Embeddings, prepared[i].Positions, shared, tasks[i].Ids.Length, cache);
            sequences.Add(new Sequence
            {
                Task      = tasks[i],
                Cache     = cache,
                RopeDelta = prepared[i].RopeDelta,
                State     = tasks[i].Grammar.Initial,
                Logits    = text.Logits(last, 1),
            });
        }

        Log?.Invoke($"prefilled {tasks.Count} prompt(s), {tasks.Sum(t => t.Ids.Length - shared)} tokens");
        for (int step = 0; ; step++)
        {
            cancellation.ThrowIfCancellationRequested();
            var active = sequences.Where(s => !s.Done).ToList();
            if (active.Count == 0) break;

            foreach (var sequence in active)
            {
                var result = _decoder.Step(sequence.Task.Grammar, sequence.State, sequence.Logits, step == 0 ? sequence.Task.ScoreTokens : null);
                if (step == 0) sequence.FirstScores = result.Scored;
                sequence.Output.Add(result.Token);
                sequence.LogProbs.Add(result.LogProbability);
                sequence.State = result.NextState;
                if (result.Stopped)
                {
                    sequence.Done    = true;
                    sequence.Stopped = true;
                }
                else if (sequence.Output.Count >= sequence.Task.MaxNewTokens)
                {
                    sequence.Done = true;
                }
            }

            var continuing = active.Where(s => !s.Done).ToList();
            if (continuing.Count == 0) break;
            var embeddings = text.Embed(continuing.Select(s => s.Output[^1]).ToArray());
            var positions  = new PositionIds(
                continuing.Select(s => s.Cache.Length + s.RopeDelta).ToArray(),
                continuing.Select(s => s.Cache.Length + s.RopeDelta).ToArray(),
                continuing.Select(s => s.Cache.Length + s.RopeDelta).ToArray());
            var states = text.ForwardBatch(embeddings, positions, continuing.Select(s => s.Cache).ToList());
            var logits = text.Logits(states, continuing.Count);
            var vocab  = text.LmHead.Rows;
            for (int i = 0; i < continuing.Count; i++) continuing[i].Logits = logits.AsSpan((long)i * vocab, vocab).ToArray();
        }

        return sequences.Select(s => new GenerationResult
        {
            Name          = s.Task.Name,
            OutputIds     = s.Output,
            TokenLogProbs = s.LogProbs,
            FirstScores   = s.FirstScores,
            Stopped       = s.Stopped,
            InputTokens   = s.Task.Ids.Length,
        }).ToArray();
    }

    /// <summary>Runs tokens [from, to) of a prepared prompt into <paramref name="cache"/>; returns the last token's final hidden state.</summary>
    private float[] Prefill(float[] embeddings, PositionIds positions, int from, int to, TextModelCache cache)
    {
        var hidden = _model.Text.Config.HiddenSize;
        float[] last = [];
        for (int start = from; start < to; start += PrefillChunk)
        {
            var count  = Math.Min(PrefillChunk, to - start);
            var output = _model.Text.Forward(embeddings[(start * hidden)..((start + count) * hidden)], count, positions.Slice(start, count), cache);
            last = output[((count - 1) * hidden)..(count * hidden)];
        }

        return last;
    }

    private static int CommonPrefix(List<int[]> sequences)
    {
        var length = sequences.Min(s => s.Length);
        for (int i = 0; i < length; i++)
        {
            var token = sequences[0][i];
            if (sequences.Any(s => s[i] != token)) return i;
        }

        return length;
    }
}
