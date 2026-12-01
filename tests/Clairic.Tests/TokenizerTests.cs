using System.Text.Json;
using Clairic.Text;

namespace Clairic.Tests;

[TestClass]
public sealed class TokenizerTests
{
    private static QwenTokenizer? _tokenizer;

    private static QwenTokenizer Tokenizer => _tokenizer ??= QwenTokenizer.FromFile(Path.Combine(TestModel.Require(), "tokenizer.json"));

    [TestMethod]
    public void MatchesHuggingFaceIdsOffsetsAndDecoding()
    {
        using var document = JsonDocument.Parse(File.ReadAllText(TestModel.Fixture("tokenizer.json")));
        var failures = new List<string>();
        foreach (var record in document.RootElement.EnumerateArray())
        {
            var text     = record.GetProperty("text").GetString()!;
            var split    = record.GetProperty("split").GetBoolean();
            var expected = record.GetProperty("ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
            var offsets  = record.GetProperty("offsets").EnumerateArray().Select(e => (e[0].GetInt32(), e[1].GetInt32())).ToArray();
            var actual   = Tokenizer.EncodeWithOffsets(text, split);

            if (!actual.Select(t => t.Id).SequenceEqual(expected))
            {
                failures.Add($"ids  {JsonSerializer.Serialize(text)} split={split}: [{string.Join(",", actual.Select(t => t.Id))}] vs [{string.Join(",", expected)}]");
                continue;
            }

            if (!actual.Select(t => (t.Start, t.End)).SequenceEqual(offsets))
            {
                failures.Add($"offs {JsonSerializer.Serialize(text)} split={split}: [{string.Join(",", actual.Select(t => $"{t.Start}-{t.End}"))}] vs [{string.Join(",", offsets.Select(o => $"{o.Item1}-{o.Item2}"))}]");
            }

            var decoded = Tokenizer.Decode(expected);
            if (decoded != record.GetProperty("decoded").GetString()) failures.Add($"decode {JsonSerializer.Serialize(text)}");
        }

        Assert.IsEmpty(failures, string.Join("\n", failures));
    }

    [TestMethod]
    public void SpecialTokensResolve()
    {
        Assert.AreEqual(248046, Tokenizer.TokenToId("<|im_end|>"));
        Assert.AreEqual(248056, Tokenizer.TokenToId("<|image_pad|>"));
    }
}
