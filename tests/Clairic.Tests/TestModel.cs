namespace Clairic.Tests;

/// <summary>Locates the downloaded model (CLAIRIC_MODEL or ~/models/clairic-flash); tests that need it are inconclusive without it.</summary>
internal static class TestModel
{
    public static string? Directory
    {
        get
        {
            var path = Environment.GetEnvironmentVariable("CLAIRIC_MODEL")
                    ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "clairic-flash");
            return File.Exists(Path.Combine(path, "tokenizer.json")) ? path : null;
        }
    }

    public static string Require()
    {
        var directory = Directory;
        if (directory is null) Assert.Inconclusive("The model is not downloaded (set CLAIRIC_MODEL)");
        return directory!;
    }

    public static string Fixture(string name) => Path.Combine(AppContext.BaseDirectory, "Fixtures", name);
}
