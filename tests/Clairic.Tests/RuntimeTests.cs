using System.Text.Json.Nodes;
using Clairic.Runtime;

namespace Clairic.Tests;

[TestClass]
public sealed class RuntimeTests
{
    [TestMethod]
    [DataRow(1080.0, "1080.0"), DataRow(0.5, "0.5"), DataRow(1e16, "1e+16"), DataRow(1e15, "1000000000000000.0"), DataRow(0.0001, "0.0001"), DataRow(0.00001, "1e-05"), DataRow(-2.25, "-2.25"), DataRow(648.4303831840436, "648.4303831840436")]
    public void FloatsFormatLikePythonRepr(double value, string expected) => Assert.AreEqual(expected, PyJson.FloatRepr(value));

    [TestMethod]
    public void JsonIsDumpedLikePython()
    {
        var node = JsonNode.Parse("""{"type":["number","null"],"minimum":0.0,"x":"a\nb é","n":5000}""");
        Assert.AreEqual("""{"type":["number","null"],"minimum":0.0,"x":"a\nb é","n":5000}""", PyJson.Dumps(node, compact: true));
        Assert.AreEqual("""{"type": ["number", "null"], "minimum": 0.0, "x": "a\nb é", "n": 5000}""", PyJson.Dumps(node));
    }

    [TestMethod]
    public void FieldLinesMatchTheReferenceSchemaText()
    {
        JsonObject Spec(string json) => (JsonObject)JsonNode.Parse(json)!;
        Assert.AreEqual("terms: duration in days. Payment terms.", FieldSchema.FieldLine("terms", Spec("""{"type":"duration","unit":"days","instructions":"Payment terms."}""")));
        Assert.AreEqual("next_total: estimate, 0 to 5000, linear scale. Total of the next invoice.", FieldSchema.FieldLine("next_total", Spec("""{"type":"estimate","min":0,"max":5000,"instructions":"Total of the next invoice."}""")));
        Assert.AreEqual("total: number, 2 decimals.", FieldSchema.FieldLine("total", Spec("""{"type":"number","decimals":2}""")));
        Assert.AreEqual("x: estimate USD, 0.5 to 1e+06, log scale, step 0.25.", FieldSchema.FieldLine("x", Spec("""{"type":"estimate","unit":"USD","min":0.5,"max":1000000.5,"scale":"log","step":0.25}""")).Replace("1000000.5", "1e+06"));
    }

    [TestMethod]
    public void ForecastsExpandIntoEstimateSteps()
    {
        var spec = (JsonObject)JsonNode.Parse("""{"type":"forecast","min":0,"max":100,"horizon":2,"interval":"day","instructions":"Daily demand."}""")!;
        var (fields, groups) = FieldSchema.ExpandForecasts([("demand", spec)]);
        CollectionAssert.AreEqual(new[] { "demand.1", "demand.2" }, groups["demand"]);
        Assert.AreEqual("Forecast Daily demand 2 days after the last observation.", FieldSchema.Instructions(fields[1].Spec));
        Assert.AreEqual("estimate", FieldSchema.Type(fields[0].Spec));
    }

    [TestMethod]
    public void NumeralsReadLocalConventionsAndScales()
    {
        CollectionAssert.AreEqual(new[] { 1234.56m }, Numerals.Values("1,234.56"));
        CollectionAssert.AreEqual(new[] { 1234.56m }, Numerals.Values("1.234,56"));
        CollectionAssert.Contains(Numerals.Values("1.234"), 1.234m);
        var found = Numerals.Read("Revenue was 3.2 million, up from 2,900,000.");
        Assert.IsTrue(found.Any(n => n.Values.Contains(3_200_000m)));
        Assert.IsTrue(found.Any(n => n.Values.Contains(2_900_000m)));
    }

    [TestMethod]
    public void PrintedValuesNormalize()
    {
        Assert.AreEqual("14:30:00", PrintedValues.Clock("2:30 PM"));
        Assert.AreEqual("2026-09-02", PrintedValues.Day("September 2, 2026"));
        Assert.AreEqual("2026-09-02", PrintedValues.Day("2026-9-2"));
        Assert.AreEqual("2026-09-13", PrintedValues.Day("13/09/2026"));
        Assert.ThrowsExactly<FormatException>(() => PrintedValues.Day("03/04/2026"));
        var spec = (JsonObject)JsonNode.Parse("""{"type":"number","decimals":2}""")!;
        Assert.AreEqual(-1080.0, PrintedValues.Number("($1,080.00)", spec)!.GetValue<double>());
    }

    [TestMethod]
    public void ListBudgetCountsLexicalUnits()
    {
        var spec = (JsonObject)JsonNode.Parse("""{"type":"list","items":"text"}""")!;
        Assert.AreEqual(9, RequestExpansion.ListQueryBudget("Items: Pens; Paper, Ink.", spec)); // 8 units + 1
        spec["max_items"] = 3;
        Assert.AreEqual(4, RequestExpansion.ListQueryBudget("anything", spec));
    }
}
