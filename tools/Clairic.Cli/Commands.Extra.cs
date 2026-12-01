namespace Clairic.Cli;

internal static partial class Commands
{
    private static partial int Extra(string command, Options options)
    {
        Console.Error.WriteLine($"Unknown command '{command}'\n\n{Usage}");
        return 1;
    }
}
