using System.Text.Json;
using Clairic.Imaging;

namespace Clairic.Tests;

[TestClass]
public sealed class OrientationTests
{
    /// <summary>Pages rendered by validation/orientation_fixture.py with the reference's (OpenCV) rotation and votes.</summary>
    [TestMethod]
    [DataRow("mono"), DataRow("sans")]
    public void MatchesTheReferenceRotationAndVotes(string set)
    {
        var folder = TestModel.Fixture(Path.Combine("orientation", set));
        using var cases = JsonDocument.Parse(File.ReadAllText(Path.Combine(folder, "cases.json")));
        foreach (var testCase in cases.RootElement.EnumerateArray())
        {
            var image    = RasterImage.Decode(File.ReadAllBytes(Path.Combine(folder, testCase.GetProperty("file").GetString()!)));
            var rotation = DocumentOrientation.DetectRotation(image, out var votes);
            var expected = testCase.GetProperty("votes").EnumerateArray().Select(v => v.GetInt32()).ToArray();
            CollectionAssert.AreEqual(expected, votes, testCase.GetProperty("file").GetString());
            Assert.AreEqual(testCase.GetProperty("rotation").GetInt32(), rotation, testCase.GetProperty("file").GetString());
        }
    }

    [TestMethod]
    public void RotationRestoresAnUprightPage()
    {
        var folder  = TestModel.Fixture(Path.Combine("orientation", "mono"));
        var upright = RasterImage.Decode(File.ReadAllBytes(Path.Combine(folder, "page_0.png")));
        var turned  = DocumentOrientation.Orient(RasterImage.Decode(File.ReadAllBytes(Path.Combine(folder, "page_90.png"))));
        Assert.AreEqual(upright.Width, turned.Width);
        CollectionAssert.AreEqual(upright.Rgb, turned.Rgb);
    }
}
