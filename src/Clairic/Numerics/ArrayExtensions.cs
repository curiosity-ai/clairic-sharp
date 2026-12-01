namespace Clairic.Numerics;

internal static class ArrayExtensions
{
    public static Span<T> AsSpan<T>(this T[] array, long start, int length) => new(array, checked((int)start), length);

    public static Span<T> AsSpan<T>(this T[] array, long start) => new(array, checked((int)start), array.Length - checked((int)start));
}
