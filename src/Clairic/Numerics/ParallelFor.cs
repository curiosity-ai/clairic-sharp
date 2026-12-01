namespace Clairic.Numerics;

/// <summary>A small fork-join helper: runs a body for every index in [0, count) across the thread pool.</summary>
public static class ParallelFor
{
    private static int _threads = Environment.ProcessorCount;

    /// <summary>Worker threads used by every kernel. Defaults to the processor count.</summary>
    public static int Threads
    {
        get => _threads;
        set => _threads = Math.Max(1, value);
    }

    public static void Run(int count, Action<int> body)
    {
        if (count <= 0) return;
        if (count == 1 || _threads == 1)
        {
            for (int i = 0; i < count; i++) body(i);
            return;
        }

        Parallel.For(0, count, new ParallelOptions { MaxDegreeOfParallelism = _threads }, body);
    }
}
