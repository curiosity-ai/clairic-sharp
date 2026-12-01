namespace Clairic.Imaging;

/// <summary>
/// Conservative page orientation from detached dots beside Latin letter stems (clairic_runtime/orientation.py):
/// the dot of an "i" or "j" sits above its stem on an upright page, below it on an upside-down one, and beside it on a
/// page turned a quarter. Pages without enough consistent evidence keep their orientation. Only glyph geometry is
/// examined; no text is read.
/// </summary>
public static class DocumentOrientation
{
    private readonly record struct Component(int X, int Y, int Width, int Height, int Area);

    /// <summary>Applies the detected rotation (PIL <c>image.rotate(-rotation, expand=True)</c>).</summary>
    public static RasterImage Orient(RasterImage image)
    {
        var rotation = DetectRotation(image, out _);
        return rotation == 0 ? image : image.Rotate(rotation);
    }

    /// <summary>The clockwise rotation (0, 90, 180 or 270) that makes the page upright, and the four direction votes.</summary>
    public static int DetectRotation(RasterImage image, out int[] votes)
    {
        votes = new int[4];
        var page = Thumbnail(image, 1600);
        var gray = Grayscale(page);
        var threshold = Otsu(gray);
        var ink = new bool[gray.Length];
        for (int i = 0; i < gray.Length; i++) ink[i] = gray[i] <= threshold;
        var stats = ConnectedComponents(ink, page.Width, page.Height);
        if (stats.Count == 0 || stats.Count > 12_000) return 0;

        var stems = stats.Where(s =>
        {
            int shortSide = Math.Min(s.Width, s.Height), longSide = Math.Max(s.Width, s.Height);
            return longSide >= 9 && longSide <= 60 && longSide >= 2.5 * shortSide && s.Area >= 8;
        }).ToList();
        var dots = stats.Where(s => s.Width <= 12 && s.Height <= 12 && s.Area >= 2 && s.Area <= 100).ToList();
        if (stems.Count == 0 || dots.Count == 0 || stems.Count > 1200 || dots.Count > 2400) return 0;

        foreach (var stem in stems)
        {
            var vertical = stem.Height > stem.Width;
            var center   = vertical ? stem.X + stem.Width / 2.0 : stem.Y + stem.Height / 2.0;
            var start    = vertical ? stem.Y : stem.X;
            var length   = vertical ? stem.Height : stem.Width;
            var thin     = vertical ? stem.Width : stem.Height;
            bool before = false, after = false;
            foreach (var dot in dots)
            {
                var across = vertical ? dot.X + dot.Width / 2.0 : dot.Y + dot.Height / 2.0;
                var left   = vertical ? dot.Y : dot.X;
                var size   = vertical ? dot.Height : dot.Width;
                var aligned = Math.Abs(across - center) <= Math.Max(1.5, thin * 0.6) && size <= length * 0.4
                    && (vertical ? dot.Width <= Math.Max(3, thin * 2) : dot.Height <= Math.Max(3, thin * 2))
                    && dot.Area < stem.Area * 0.7;
                if (!aligned) continue;
                before |= left + size <= start && start - left - size <= length * 0.45;
                after  |= left >= start + length && left - start - length <= length * 0.45;
            }

            if (vertical)
            {
                votes[0] += before ? 1 : 0;
                votes[2] += after ? 1 : 0;
            }
            else
            {
                votes[1] += before ? 1 : 0;
                votes[3] += after ? 1 : 0;
            }
        }

        var letters = stats.Where(s =>
        {
            int shortSide = Math.Min(s.Width, s.Height), longSide = Math.Max(s.Width, s.Height);
            return s.Area >= 10 && shortSide >= 3 && longSide <= 60 && longSide <= 4 * shortSide;
        }).ToList();
        if (letters.Count < 80) return 0;
        var aspects = letters.Select(s => (double)s.Width / s.Height).OrderBy(a => a).ToList();
        var aspect  = aspects.Count % 2 == 1 ? aspects[aspects.Count / 2] : (aspects[aspects.Count / 2 - 1] + aspects[aspects.Count / 2]) / 2;
        (int, int) directions;
        if (aspect < 0.8) directions = (0, 2);
        else if (aspect > 1.25) directions = (1, 3);
        else return 0;

        // Text-line direction excludes accidental dot/stem pairs in the other axis.
        var winner = votes[directions.Item1] >= votes[directions.Item2] ? directions.Item1 : directions.Item2;
        var runner = votes[winner == directions.Item1 ? directions.Item2 : directions.Item1];
        if (votes[winner] < 12 || votes[winner] < 3 * Math.Max(1, runner) || votes[winner] < 0.7 * (votes[winner] + runner)) return 0;
        return winner * 90;
    }

    /// <summary>PIL <c>thumbnail((size, size))</c>: shrink to fit, keeping the aspect ratio; never enlarges.</summary>
    private static RasterImage Thumbnail(RasterImage image, int size)
    {
        if (image.Width <= size && image.Height <= size) return image;
        double x = image.Width, y = image.Height;
        int width, height;
        if (x / y >= 1)
        {
            width  = size;
            height = Math.Max(1, (int)Math.Round(y * size / x, MidpointRounding.ToEven));
        }
        else
        {
            height = size;
            width  = Math.Max(1, (int)Math.Round(x * size / y, MidpointRounding.ToEven));
        }

        return Resample.Bicubic(image, width, height);
    }

    /// <summary>PIL's <c>convert("L")</c>: L = (R·19595 + G·38470 + B·7471 + 2¹⁵) ≫ 16.</summary>
    private static byte[] Grayscale(RasterImage image)
    {
        var gray = new byte[image.Width * image.Height];
        var rgb  = image.Rgb;
        for (int i = 0; i < gray.Length; i++) gray[i] = (byte)((rgb[3 * i] * 19595 + rgb[3 * i + 1] * 38470 + rgb[3 * i + 2] * 7471 + 0x8000) >> 16);
        return gray;
    }

    /// <summary>OpenCV's Otsu threshold (<c>getThreshVal_Otsu_8u</c>), with its exact accumulation order.</summary>
    private static int Otsu(byte[] gray)
    {
        var histogram = new double[256];
        foreach (var value in gray) histogram[value]++;
        var scale = 1.0 / gray.Length;
        double mu = 0;
        for (int i = 0; i < 256; i++) mu += i * histogram[i];
        mu *= scale;

        const double epsilon = 1.1920928955078125e-7;  // FLT_EPSILON
        double mu1 = 0, q1 = 0, maxSigma = 0;
        var threshold = 0;
        for (int i = 0; i < 256; i++)
        {
            var p = histogram[i] * scale;
            mu1 *= q1;
            q1  += p;
            var q2 = 1.0 - q1;
            if (Math.Min(q1, q2) < epsilon || Math.Max(q1, q2) > 1.0 - epsilon) continue;
            mu1 = (mu1 + i * p) / q1;
            var mu2   = (mu - q1 * mu1) / q2;
            var sigma = q1 * q2 * (mu1 - mu2) * (mu1 - mu2);
            if (sigma > maxSigma)
            {
                maxSigma  = sigma;
                threshold = i;
            }
        }

        return threshold;
    }

    /// <summary>8-connected components of the ink pixels, with bounding boxes and areas.</summary>
    private static List<Component> ConnectedComponents(bool[] ink, int width, int height)
    {
        var labels = new int[ink.Length];
        var result = new List<Component>();
        var stack  = new Stack<int>();
        for (int start = 0; start < ink.Length; start++)
        {
            if (!ink[start] || labels[start] != 0) continue;
            var label = result.Count + 1;
            int minX = int.MaxValue, minY = int.MaxValue, maxX = -1, maxY = -1, area = 0;
            labels[start] = label;
            stack.Push(start);
            while (stack.Count > 0)
            {
                var index = stack.Pop();
                int x = index % width, y = index / width;
                area++;
                minX = Math.Min(minX, x); maxX = Math.Max(maxX, x);
                minY = Math.Min(minY, y); maxY = Math.Max(maxY, y);
                for (int dy = -1; dy <= 1; dy++)
                {
                    var ny = y + dy;
                    if (ny < 0 || ny >= height) continue;
                    for (int dx = -1; dx <= 1; dx++)
                    {
                        var nx = x + dx;
                        if (nx < 0 || nx >= width) continue;
                        var neighbour = ny * width + nx;
                        if (!ink[neighbour] || labels[neighbour] != 0) continue;
                        labels[neighbour] = label;
                        stack.Push(neighbour);
                    }
                }
            }

            result.Add(new Component(minX, minY, maxX - minX + 1, maxY - minY + 1, area));
        }

        return result;
    }
}
