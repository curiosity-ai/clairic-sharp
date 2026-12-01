using System.Text;
using System.Text.Json.Nodes;
using Clairic.Generation;

namespace Clairic.Tests;

[TestClass]
public sealed class GrammarTests
{
    private static bool Accepts(ByteAutomaton grammar, string text) => grammar.Accepts(Encoding.UTF8.GetBytes(text));

    [TestMethod]
    public void SubstringGrammarAcceptsQuotedSubstringsOnly()
    {
        var grammar = Grammars.Substring("Total: $1,080.00\n\"Paid\" ✓", nullable: true);
        Assert.IsTrue(Accepts(grammar, "null"));
        Assert.IsTrue(Accepts(grammar, "\"Total\""));
        Assert.IsTrue(Accepts(grammar, "\"$1,080.00\\n\\\"Paid\""));
        Assert.IsTrue(Accepts(grammar, "\"✓\""));
        Assert.IsFalse(Accepts(grammar, "\"\""), "empty strings are not substrings the grammar offers");
        Assert.IsFalse(Accepts(grammar, "\"Totals\""));
        Assert.IsFalse(Accepts(grammar, "\"$1,080.00\n\""), "a raw newline must be escaped");
        Assert.IsFalse(Accepts(Grammars.Substring("abc", nullable: false), "null"));
    }

    [TestMethod]
    public void JsonSchemaGrammarFollowsTheSchema()
    {
        var number = Grammars.JsonSchema(JsonNode.Parse("""{"type":["number","null"]}""")!);
        foreach (var ok in new[] { "0", "-12.50", "1e3", "3.25E-2", "null" }) Assert.IsTrue(Accepts(number, ok), ok);
        foreach (var bad in new[] { "01", "1.", ".5", "+1", "\"1\"", "NaN" }) Assert.IsFalse(Accepts(number, bad), bad);

        var row = Grammars.JsonSchema(JsonNode.Parse("""{"type":["object","null"],"properties":{"a":{"type":["string","null"]},"b":{"type":"integer"}},"required":["a","b"],"additionalProperties":false}""")!);
        Assert.IsTrue(Accepts(row, "{\"a\": \"x\", \"b\": 2}"));
        Assert.IsTrue(Accepts(row, "{\n  \"a\": null,\r\n  \"b\": -3\n}"));
        Assert.IsFalse(Accepts(row, "{\"b\": 2, \"a\": \"x\"}"), "properties come in schema order");
        Assert.IsFalse(Accepts(row, "{\"a\": \"x\"}"));

        var choice = Grammars.JsonSchema(JsonNode.Parse("""{"enum":["USD","EUR",null]}""")!);
        Assert.IsTrue(Accepts(choice, "\"EUR\""));
        Assert.IsTrue(Accepts(choice, "null"));
        Assert.IsFalse(Accepts(choice, "\"GBP\""));
    }

    [TestMethod]
    public void JsonStringsAcceptUnicodeAndEscapesButNotControls()
    {
        var text = Grammars.JsonSchema(JsonNode.Parse("""{"type":"string","maxLength":4}""")!);
        Assert.IsTrue(Accepts(text, "\"é😀\\u00e9\\n\""));
        Assert.IsFalse(Accepts(text, "\"abcde\""));
        Assert.IsFalse(Accepts(text, "\"a\tb\""));
    }
}
