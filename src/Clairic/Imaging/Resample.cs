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

    /// <summary>Which fixed-point scheme quantizes the filter weights.</summary>
    public enum Precision
    {
        /// <summary>Pillow: 22 fractional bits in 32-bit integers.</summary>
        Pillow,
        /// <summary>
        /// torchvision's uint8 antialias kernel (aten UpSampleKernelAVXAntialias): 16-bit weights whose fractional bits
        /// are the most that keep the pass's largest weight below 2^15.
        /// </summary>
        Torchvision,
    }

    public static RasterImage Bicubic(RasterImage image, int width, int height, Precision precision = Precision.Pillow)
    {
        if (width == image.Width && height == image.Height) return image;
        var horizontal = width == image.Width ? image : Pass(image, width, horizontal: true, precision);
        return height == image.Height ? horizontal : Pass(horizontal, height, horizontal: false, precision);
    }

    private static (int[] Bounds, int[] Coefficients, int Size, int Bits) Coefficients(int inSize, int outSize, Precision precision)
    {
        var scale       = (double)inSize / outSize;
        var filterScale = Math.Max(scale, 1.0);
        var support     = 2.0 * filterScale;
        var size        = (int)Math.Ceiling(support) * 2 + 1;
        var bounds      = new int[outSize * 2];
        var result      = new int[outSize * size];
        var weights     = new double[size];
        var normalized  = new double[outSize * size];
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

            for (int x = 0; x < xmax; x++) normalized[xx * size + x] = ww != 0 ? weights[x] / ww : 0;
            bounds[xx * 2]     = xmin;
            bounds[xx * 2 + 1] = xmax;
        }

        var bits = PrecisionBits;
        if (precision == Precision.Torchvision)
        {
            var max = normalized.Max();
            for (bits = 0; bits < 22; bits++)
            {
                if ((int)(0.5 + max * (1 << (bits + 1))) >= 1 << 15) break;
            }
        }

        for (int i = 0; i < normalized.Length; i++)
        {
            var k = normalized[i];
            result[i] = k < 0 ? (int)Math.Truncate(-0.5 + k * (1 << bits)) : (int)Math.Truncate(0.5 + k * (1 << bits));
        }

        return (bounds, result, size, bits);
    }

    private static RasterImage Pass(RasterImage image, int outSize, bool horizontal, Precision precision)
    {
        var inSize = horizontal ? image.Width : image.Height;
        var (bounds, coefficients, size, bits) = Coefficients(inSize, outSize, precision);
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
                int r = bits > 0 ? 1 << (bits - 1) : 0, g = r, b = r;
                for (int k = 0; k < count; k++)
                {
                    var c = coefficients[o * size + k];
                    var i = horizontal ? (y * inW + min + k) * 3 : ((min + k) * inW + x) * 3;
                    r += input[i] * c;
                    g += input[i + 1] * c;
                    b += input[i + 2] * c;
                }

                var t = (y * width + x) * 3;
                output[t]     = Clip(r, bits);
                output[t + 1] = Clip(g, bits);
                output[t + 2] = Clip(b, bits);
            }
        });

        return new RasterImage(width, height, output);
    }

    private static byte Clip(int value, int bits)
    {
        value >>= bits;
        return (byte)Math.Clamp(value, 0, 255);
    }
}
