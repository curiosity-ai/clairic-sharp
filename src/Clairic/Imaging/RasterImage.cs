namespace Clairic.Imaging;

/// <summary>An 8-bit RGB image, row-major, top row first (what PIL calls mode "RGB").</summary>
public sealed class RasterImage
{
    public RasterImage(int width, int height, byte[] rgb)
    {
        if (rgb.Length != width * height * 3) throw new ArgumentException("Expected width × height × 3 bytes", nameof(rgb));
        Width  = width;
        Height = height;
        Rgb    = rgb;
    }

    public int    Width  { get; }
    public int    Height { get; }
    public byte[] Rgb    { get; }

    /// <summary>
    /// Decodes PNG or JPEG bytes the way the reference runtime prepares an image: EXIF orientation applied, then any
    /// transparency composited onto white (PIL <c>Image.paste(rgba, mask=alpha)</c> over a white canvas).
    /// </summary>
    public static RasterImage Decode(ReadOnlySpan<byte> data)
    {
        if (PngDecoder.IsPng(data))
        {
            var rgba = PngDecoder.Decode(data, out var width, out var height);
            var rgb  = new byte[width * height * 3];
            for (int i = 0, j = 0; i < rgba.Length; i += 4, j += 3)
            {
                int alpha = rgba[i + 3];
                if (alpha == 255)
                {
                    rgb[j]     = rgba[i];
                    rgb[j + 1] = rgba[i + 1];
                    rgb[j + 2] = rgba[i + 2];
                }
                else
                {
                    rgb[j]     = Blend(rgba[i], alpha);
                    rgb[j + 1] = Blend(rgba[i + 1], alpha);
                    rgb[j + 2] = Blend(rgba[i + 2], alpha);
                }
            }

            return new RasterImage(width, height, rgb);
        }

        if (JpegDecoder.IsJpeg(data))
        {
            var rgb   = JpegDecoder.Decode(data, out var width, out var height);
            var image = new RasterImage(width, height, rgb);
            return image.Orient(ExifOrientation(data));
        }

        throw new InvalidDataException("Unsupported image format: PNG and JPEG are supported");
    }

    /// <summary>PIL's paste blend of <paramref name="value"/> over white with mask <paramref name="alpha"/> (DIV255 rounding).</summary>
    private static byte Blend(int value, int alpha)
    {
        var tmp = value * alpha + 255 * (255 - alpha) + 128;
        return (byte)((tmp + (tmp >> 8)) >> 8);
    }

    /// <summary>The EXIF orientation tag (1–8) of a JPEG, 1 when absent.</summary>
    public static int ExifOrientation(ReadOnlySpan<byte> jpeg)
    {
        int p = 2;
        while (p + 4 <= jpeg.Length && jpeg[p] == 0xFF)
        {
            var marker = jpeg[p + 1];
            var length = (jpeg[p + 2] << 8) | jpeg[p + 3];
            if (marker == 0xDA) break;
            if (marker == 0xE1 && p + 4 + length - 2 <= jpeg.Length)
            {
                var segment = jpeg.Slice(p + 4, length - 2);
                if (segment.Length > 14 && segment[..6].SequenceEqual("Exif\0\0"u8)) return ReadOrientation(segment[6..]);
            }

            p += 2 + length;
        }

        return 1;
    }

    private static int ReadOrientation(ReadOnlySpan<byte> segment)
    {
        var tiff   = segment.ToArray();
        var little = tiff[0] == 'I';
        int U16(int o) => little ? tiff[o] | (tiff[o + 1] << 8) : (tiff[o] << 8) | tiff[o + 1];
        int U32(int o) => little ? tiff[o] | (tiff[o + 1] << 8) | (tiff[o + 2] << 16) | (tiff[o + 3] << 24) : (tiff[o] << 24) | (tiff[o + 1] << 16) | (tiff[o + 2] << 8) | tiff[o + 3];
        var ifd = U32(4);
        if (ifd < 0 || ifd + 2 > tiff.Length) return 1;
        var count = U16(ifd);
        for (int i = 0; i < count; i++)
        {
            var entry = ifd + 2 + i * 12;
            if (entry + 12 > tiff.Length) break;
            if (U16(entry) == 0x0112)
            {
                var value = U16(entry + 8);
                return value is >= 1 and <= 8 ? value : 1;
            }
        }

        return 1;
    }

    /// <summary>Applies an EXIF orientation (PIL <c>ImageOps.exif_transpose</c>).</summary>
    public RasterImage Orient(int orientation) => orientation switch
    {
        2 => FlipHorizontal(),
        3 => Rotate(180),
        4 => FlipHorizontal().Rotate(180),
        5 => Rotate(90).FlipHorizontal(),
        6 => Rotate(90),
        7 => Rotate(270).FlipHorizontal(),
        8 => Rotate(270),
        _ => this,
    };

    public RasterImage FlipHorizontal()
    {
        var result = new byte[Rgb.Length];
        for (int y = 0; y < Height; y++)
        {
            for (int x = 0; x < Width; x++)
            {
                var source = (y * Width + x) * 3;
                var target = (y * Width + (Width - 1 - x)) * 3;
                result[target] = Rgb[source];
                result[target + 1] = Rgb[source + 1];
                result[target + 2] = Rgb[source + 2];
            }
        }

        return new RasterImage(Width, Height, result);
    }

    /// <summary>Rotates clockwise by 90, 180 or 270 degrees (PIL <c>rotate(-degrees, expand=True)</c>).</summary>
    public RasterImage Rotate(int clockwiseDegrees)
    {
        var turns = ((clockwiseDegrees % 360) + 360) % 360 / 90;
        if (turns == 0) return this;
        var (w, h) = turns % 2 == 1 ? (Height, Width) : (Width, Height);
        var result = new byte[Rgb.Length];
        for (int y = 0; y < Height; y++)
        {
            for (int x = 0; x < Width; x++)
            {
                var (tx, ty) = turns switch
                {
                    1 => (Height - 1 - y, x),
                    2 => (Width - 1 - x, Height - 1 - y),
                    _ => (y, Width - 1 - x),
                };
                var source = (y * Width + x) * 3;
                var target = (ty * w + tx) * 3;
                result[target] = Rgb[source];
                result[target + 1] = Rgb[source + 1];
                result[target + 2] = Rgb[source + 2];
            }
        }

        return new RasterImage(w, h, result);
    }

    public RasterImage Crop(int left, int top, int right, int bottom)
    {
        var w      = right - left;
        var h      = bottom - top;
        var result = new byte[w * h * 3];
        for (int y = 0; y < h; y++) Rgb.AsSpan(((top + y) * Width + left) * 3, w * 3).CopyTo(result.AsSpan(y * w * 3));
        return new RasterImage(w, h, result);
    }

    /// <summary>Bounding box (left, top, right, bottom) of pixels that are not pure white, or null for a blank page.</summary>
    public (int Left, int Top, int Right, int Bottom)? NonWhiteBounds()
    {
        int left = Width, top = Height, right = -1, bottom = -1;
        for (int y = 0; y < Height; y++)
        {
            for (int x = 0; x < Width; x++)
            {
                var i = (y * Width + x) * 3;
                if (Rgb[i] == 255 && Rgb[i + 1] == 255 && Rgb[i + 2] == 255) continue;
                left   = Math.Min(left, x);
                right  = Math.Max(right, x);
                top    = Math.Min(top, y);
                bottom = Math.Max(bottom, y);
            }
        }

        return right < 0 ? null : (left, top, right + 1, bottom + 1);
    }
}
