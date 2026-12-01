using System.Text.Json.Nodes;
using Clairic.Head;
using Clairic.Text;

namespace Clairic.Runtime;

/// <summary>One field of an encoded typed record.</summary>
public sealed class EncodedField
{
    public required string Name        { get; init; }
    public required string Kind        { get; init; }
    public required int    Query       { get; init; }
    public int[]           Items       { get; init; } = [];
    public int[]           AnswerSlots { get; set; } = [];
}

/// <summary>The typed-readout prompt and where the head reads (<c>model.EncodedRecord</c>).</summary>
public sealed class EncodedRecord
{
    public required int[]                         Ids        { get; init; }
    public required int                           InputStart { get; init; }
    public required List<(int Start, int End)>    Offsets    { get; init; }
    public required List<EncodedField>            Fields     { get; init; }
    public required string                        Text       { get; init; }
    public required FieldMap                      Specs      { get; init; }
}

/// <summary>
/// Builds the single prompt the typed head reads (<c>model.encode_record</c>, evidence construction, template 0,
/// answer slots on): the field list in the system turn, the input in the user turn, then one query block per field
/// ending in <c>\nAnswer:</c>, item cues for number and date lists, and answer-slot blocks.
/// </summary>
public static class TypedRecordEncoder
{
    public const string AssistantSuffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n";
    public const string UserPrefix      = "<|im_end|>\n<|im_start|>user\n";
    public const string AnswerCue       = "\nAnswer:";
    public const int    MinInputTokens  = 16;
    public const string SlotText        = "_";

    private static readonly Dictionary<string, int> SlotCounts = new() { ["text"] = 80, ["text_list"] = 64, ["number"] = 32 };

    public static string HeadKind(JsonObject spec)
    {
        var kind = FieldSchema.Type(spec);
        if (kind == "duration") return "number";
        if (kind == "list") return $"{FieldSchema.Str(spec, "items")}_list";
        return kind;
    }

    /// <param name="media">The tokens of the images (vision placeholders already expanded), or empty.</param>
    public static EncodedRecord? Encode(QwenTokenizer tokenizer, FieldMap fields, string input, string? referenceDate, int maxLength, int[] media, int mediaExpansion = 0)
    {
        int[] Tokens(string text) => tokenizer.Encode(text);
        var ids = new List<int>(Tokens("<|im_start|>system\n" + FieldSchema.EvidenceSystemPreamble + "\nFields:\n"));
        foreach (var (name, spec) in fields) ids.AddRange(Tokens("- " + FieldSchema.FieldLine(name, spec, preserveInstructions: true) + "\n"));
        ids.AddRange(Tokens(referenceDate is null ? "" : $"Reference date: {referenceDate}\n"));
        ids.AddRange(Tokens(UserPrefix));
        ids.AddRange(media);
        var inputStart = ids.Count;
        var suffix     = Tokens(AssistantSuffix);

        var blocks = new List<(List<int> Ids, int Query, List<int> Items)>();
        foreach (var (name, spec) in fields)
        {
            var block = new List<int>(Tokens("\n" + FieldSchema.FieldLine(name, spec, preserveInstructions: true)));
            block.AddRange(Tokens(AnswerCue));
            var query = block.Count - 1;
            var items = new List<int>();
            if (HeadKind(spec) is "number_list" or "date_list")
            {
                for (int index = 1; index <= HeadConstants.ListSlots; index++)
                {
                    block.AddRange(Tokens($"\n{index}."));
                    items.Add(block.Count - 1);
                }
            }

            blocks.Add((block, query, items));
        }

        var slotToken  = Tokens(SlotText) is [var single] ? single : throw new InvalidDataException("answer slots need '_' to be one token");
        var slotBlocks = new Dictionary<int, List<int>>();
        for (int index = 0; index < fields.Count; index++)
        {
            var (name, spec) = fields[index];
            if (!SlotCounts.TryGetValue(HeadKind(spec), out var count)) continue;
            var block = new List<int>(Tokens("\n" + name + ":"));
            block.AddRange(Enumerable.Repeat(slotToken, count));
            slotBlocks[index] = block;
        }

        var budget = maxLength - ids.Count - mediaExpansion - suffix.Length - blocks.Sum(b => b.Ids.Count) - slotBlocks.Values.Sum(b => b.Count);
        if (budget < MinInputTokens) return null;

        var text = input;
        List<TokenSpan> tokens;
        if (media.Length > 0 && text.Trim().Length == 0)
        {
            text   = "";
            tokens = [new TokenSpan(Tokens("\n")[0], 0, 0)];
        }
        else
        {
            tokens = tokenizer.EncodeWithOffsets(text, splitSpecialTokens: true);
        }

        if (tokens.Count > budget)
        {
            var keep = CleanCut(text, tokens, budget);
            text   = text[..tokens[keep - 1].End];
            tokens = tokenizer.EncodeWithOffsets(text, splitSpecialTokens: true);
            if (tokens.Count > budget)
            {
                tokens = tokens.Take(budget).ToList();
                text   = text[..tokens[^1].End];
            }
        }

        if (tokens.Count == 0) return null;
        ids.AddRange(tokens.Select(t => t.Id));
        ids.AddRange(suffix);

        var encoded = new List<EncodedField>();
        var queries = new int[fields.Count];
        var itemPositions = new List<int>[fields.Count];
        for (int index = 0; index < fields.Count; index++)
        {
            var (block, query, items) = blocks[index];
            var start = ids.Count;
            ids.AddRange(block);
            queries[index]       = start + query;
            itemPositions[index] = items.Select(i => start + i).ToList();
        }

        var answers = new Dictionary<int, int[]>();
        for (int index = 0; index < fields.Count; index++)
        {
            if (!slotBlocks.TryGetValue(index, out var block)) continue;
            ids.AddRange(block);
            var count = SlotCounts[HeadKind(fields[index].Spec)];
            answers[index] = Enumerable.Range(ids.Count - count, count).ToArray();
        }

        for (int index = 0; index < fields.Count; index++)
        {
            encoded.Add(new EncodedField
            {
                Name        = fields[index].Name,
                Kind        = HeadKind(fields[index].Spec),
                Query       = queries[index],
                Items       = itemPositions[index].ToArray(),
                AnswerSlots = answers.TryGetValue(index, out var slots) ? slots : [],
            });
        }

        return new EncodedRecord
        {
            Ids        = ids.ToArray(),
            InputStart = inputStart,
            Offsets    = tokens.Select(t => (t.Start, t.End)).ToList(),
            Fields     = encoded,
            Text       = text,
            Specs      = fields,
        };
    }

    /// <summary><c>model.clean_cut</c>: how many input tokens to keep so the cut falls at a word boundary.</summary>
    private static int CleanCut(string text, List<TokenSpan> offsets, int budget, int lookback = 32)
    {
        var lowest = Math.Max(0, budget - lookback);
        for (int keep = budget; keep > lowest; keep--)
        {
            var end = offsets[keep - 1].End;
            if (end >= text.Length || (end > 0 && char.IsWhiteSpace(text[end]) && !char.IsWhiteSpace(text[end - 1]))) return keep;
        }

        for (int keep = budget; keep > lowest; keep--)
        {
            var end = offsets[keep - 1].End;
            if (end > 0 && (char.IsWhiteSpace(text[end]) || char.IsWhiteSpace(text[end - 1]))) return keep;
        }

        return budget;
    }
}
