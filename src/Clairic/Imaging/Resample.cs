namespace Clairic.Imaging;

/// <summary>
/// Pillow's 8-bit separable resampling (<c>ImagingResample</c>, Resample.c): a filter window that widens with the
/// downscale factor (antialiasing), coefficients normalized then fixed to 22-bit integers, a horizontal pass then a
/// vertical pass, each rounded and clipped to 8 bits. torchvision's uint8 antialiased bicubic resize (what the Qwen
/// image processor calls) is a port of the same algorithm.
/// </summary>
public static class Resample
{
    private const int PrecisionBits = 32 - 8 - 2;

    /// <summary>The bicubic kernel with a = −0.5, support 2.</summary>
    private static double Bicubic(double x)
    {
        const double a = -0.5;
        if (x < 0) x = -x;
        if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
        if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
        return 0;
    }

    public static RasterImage Bicubic(RasterImage image, int width, int height)
    {
        if (width == image.Width && height == image.Height) return image;
        var horizontal = width == image.Width ? image : Pass(image, width, horizontal: true);
        return height == image.Height ? horizontal : Pass(horizontal, height, horizontal: false);
    }

    private static (int[] Bounds, int[] Coefficients, int Size) Coefficients(int inSize, int outSize)
    {
        var scale       = (double)inSize / outSize;
        var filterScale = Math.Max(scale, 1.0);
        var support     = 2.0 * filterScale;
        var size        = (int)Math.Ceiling(support) * 2 + 1;
        var bounds      = new int[outSize * 2];
        var result      = new int[outSize * size];
        var weights     = new double[size];
        for (int xx = 0; xx < outSize; xx++)
        {
            var center = (xx + 0.5) * scale;
            var ss     = 1.0 / filterScale;
            var xmin   = Math.Max((int)(center - support + 0.5), 0);
            var xmax   = Math.Min((int)(center + support + 0.5), inSize) - xmin;
            double ww  = 0;
            for (int x = 0; x < xmax; x++)
            {
                var w = Bicubic((x + xmin - center + 0.5) * ss);
                weights[x] = w;
                ww += w;
            }

            for (int x = 0; x < xmax; x++)
            {
                var k = ww != 0 ? weights[x] / ww : 0;
                result[xx * size + x] = k < 0
                    ? (int)Math.Truncate(-0.5 + k * (1 << PrecisionBits))
                    : (int)Math.Truncate(0.5 + k * (1 << PrecisionBits));
            }

            bounds[xx * 2]     = xmin;
            bounds[xx * 2 + 1] = xmax;
        }

        return (bounds, result, size);
    }

    private static RasterImage Pass(RasterImage image, int outSize, bool horizontal)
    {
        var inSize = horizontal ? image.Width : image.Height;
        var (bounds, coefficients, size) = Coefficients(inSize, outSize);
        var width  = horizontal ? outSize : image.Width;
        var height = horizontal ? image.Height : outSize;
        var input  = image.Rgb;
        var output = new byte[width * height * 3];
        var inW    = image.Width;

        Parallel.For(0, height, y =>
        {
            for (int x = 0; x < width; x++)
            {
                var o     = horizontal ? x : y;
                var min   = bounds[o * 2];
                var count = bounds[o * 2 + 1];
                int r = 1 << (PrecisionBits - 1), g = r, b = r;
                for (int k = 0; k < count; k++)
                {
                    var c = coefficients[o * size + k];
                    var i = horizontal ? (y * inW + min + k) * 3 : ((min + k) * inW + x) * 3;
                    r += input[i] * c;
                    g += input[i + 1] * c;
                    b += input[i + 2] * c;
                }

                var t = (y * width + x) * 3;
                output[t]     = Clip(r);
                output[t + 1] = Clip(g);
                output[t + 2] = Clip(b);
            }
        });

        return new RasterImage(width, height, output);
    }

    private static byte Clip(int value)
    {
        value >>= PrecisionBits;
        return (byte)Math.Clamp(value, 0, 255);
    }
}
