using Clairic.Imaging;

namespace Clairic.Models;

/// <summary>Patches of one image as the vision tower consumes them.</summary>
public sealed class ImagePatches
{
    public required float[] Pixels    { get; init; }
    public required int     GridT     { get; init; }
    public required int     GridH     { get; init; }
    public required int     GridW     { get; init; }
    public required int     PatchSize { get; init; }

    public int Patches => GridT * GridH * GridW;

    /// <summary>LLM tokens the image becomes after 2×2 spatial merging.</summary>
    public int MergedTokens(int mergeSize) => Patches / (mergeSize * mergeSize);
}

/// <summary>
/// The Qwen2-VL image processor as configured for Clairic (<c>preprocessor_config.json</c>, with the runtime's
/// 1.6 MP budget): smart-resize to multiples of 32 within [min, max] pixels, bicubic antialiased resize, scale to
/// [−1, 1], and flatten into <c>[patches, 3·2·16·16]</c> rows ordered by 2×2 merge blocks.
/// </summary>
public sealed class Qwen35ImageProcessor
{
    public const int DefaultMaxPixels = 1_600_000;

    public int     PatchSize         { get; init; } = 16;
    public int     TemporalPatchSize { get; init; } = 2;
    public int     MergeSize         { get; init; } = 2;
    public int     MinPixels         { get; init; } = 65536;
    public int     MaxPixels         { get; init; } = DefaultMaxPixels;
    public float[] Mean              { get; init; } = [0.5f, 0.5f, 0.5f];
    public float[] Std               { get; init; } = [0.5f, 0.5f, 0.5f];

    public static (int Height, int Width) SmartResize(int height, int width, int factor, int minPixels, int maxPixels)
    {
        if ((double)Math.Max(height, width) / Math.Min(height, width) > 200) throw new ArgumentException("Absolute aspect ratio must be smaller than 200");
        var hBar = (int)Math.Round(height / (double)factor, MidpointRounding.ToEven) * factor;
        var wBar = (int)Math.Round(width / (double)factor, MidpointRounding.ToEven) * factor;
        if ((long)hBar * wBar > maxPixels)
        {
            var beta = Math.Sqrt((double)height * width / maxPixels);
            hBar = Math.Max(factor, (int)Math.Floor(height / beta / factor) * factor);
            wBar = Math.Max(factor, (int)Math.Floor(width / beta / factor) * factor);
        }
        else if ((long)hBar * wBar < minPixels)
        {
            var beta = Math.Sqrt((double)minPixels / ((double)height * width));
            hBar = (int)Math.Ceiling(height * beta / factor) * factor;
            wBar = (int)Math.Ceiling(width * beta / factor) * factor;
        }

        return (hBar, wBar);
    }

    public ImagePatches Process(RasterImage image)
    {
        var factor        = PatchSize * MergeSize;
        var (h, w)        = SmartResize(image.Height, image.Width, factor, MinPixels, MaxPixels);
        var resized       = Resample.Bicubic(image, w, h, Resample.Precision.Torchvision);
        var gridH         = h / PatchSize;
        var gridW         = w / PatchSize;
        var p             = PatchSize;
        var m             = MergeSize;
        var tp            = TemporalPatchSize;
        var rowWidth      = 3 * tp * p * p;
        var pixels        = new float[gridH * gridW * rowWidth];
        var rgb           = resized.Rgb;

        // Fused rescale + normalize, as the processor does: (x − mean·255) / (std·255).
        var scale = new float[3];
        var shift = new float[3];
        for (int c = 0; c < 3; c++)
        {
            scale[c] = Std[c] * (1f / (1f / 255f));
            shift[c] = Mean[c] * (1f / (1f / 255f));
        }

        // Patch order: [gh/m, gw/m, m, m] ; inside a row: [channel, temporal, py, px].
        int patch = 0;
        for (int bh = 0; bh < gridH / m; bh++)
        for (int bw = 0; bw < gridW / m; bw++)
        for (int mh = 0; mh < m; mh++)
        for (int mw = 0; mw < m; mw++, patch++)
        {
            var y0  = (bh * m + mh) * p;
            var x0  = (bw * m + mw) * p;
            var row = pixels.AsSpan(patch * rowWidth, rowWidth);
            for (int c = 0; c < 3; c++)
            {
                for (int py = 0; py < p; py++)
                {
                    for (int px = 0; px < p; px++)
                    {
                        var value = (rgb[((y0 + py) * w + x0 + px) * 3 + c] - shift[c]) / scale[c];
                        for (int t = 0; t < tp; t++) row[((c * tp + t) * p + py) * p + px] = value;
                    }
                }
            }
        }

        return new ImagePatches { Pixels = pixels, GridT = 1, GridH = gridH, GridW = gridW, PatchSize = rowWidth };
    }

    /// <summary>
    /// The runtime's <c>image_focus.focus_document</c>: crops a sparse page to its non-white content (plus a 24 px
    /// margin) and enlarges it, by at most <paramref name="maxScale"/>, toward <paramref name="maxPixels"/>.
    /// Pages whose content covers more than half the image are returned unchanged.
    /// </summary>
    public static RasterImage FocusDocument(RasterImage image, int maxPixels = DefaultMaxPixels, double maxScale = 2.0)
    {
        if (image.NonWhiteBounds() is not { } bounds) return image;
        var left   = Math.Max(0, bounds.Left - 24);
        var top    = Math.Max(0, bounds.Top - 24);
        var right  = Math.Min(image.Width, bounds.Right + 24);
        var bottom = Math.Min(image.Height, bounds.Bottom + 24);
        var width  = right - left;
        var height = bottom - top;
        if ((double)width * height > image.Width * (double)image.Height / 2) return image;
        var scale = Math.Min(maxScale, Math.Sqrt(maxPixels / ((double)width * height)));
        if (scale <= 1) return image;
        var cropped = image.Crop(left, top, right, bottom);
        return Resample.Bicubic(cropped, Math.Max(1, (int)(width * scale)), Math.Max(1, (int)(height * scale)));
    }
}
