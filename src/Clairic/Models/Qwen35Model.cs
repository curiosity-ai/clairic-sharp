using Clairic.IO;
using Clairic.Numerics;

namespace Clairic.Models;

/// <summary>A tokenized prompt with its images: what one forward pass of the multimodal model consumes.</summary>
public sealed class MultimodalPrompt
{
    public required int[]                       Ids    { get; init; }
    public IReadOnlyList<ImagePatches>          Images { get; init; } = [];
}

/// <summary>
/// The multimodal model (<c>Qwen3_5ForConditionalGeneration</c>): the text backbone, the vision tower (loaded on first
/// use) and the glue between them — image features scattered over the <c>&lt;|image_pad|&gt;</c> tokens and 3-D rotary
/// positions for image tokens (<c>get_rope_index</c>).
/// </summary>
public sealed class Qwen35Model : IDisposable
{
    private readonly WeightStore        _weights;
    private          Qwen35VisionModel? _vision;
    private readonly Lock               _visionLock = new();
    private readonly System.Runtime.CompilerServices.ConditionalWeakTable<ImagePatches, float[]> _features = new();

    public Qwen35Model(string directory, WeightFormat? format = null)
    {
        Directory = directory;
        Config    = Qwen35Config.Load(directory);
        _weights  = WeightStore.Open(directory, format);
        Text      = new Qwen35TextModel(Config.Text, _weights);
        Processor = new Qwen35ImageProcessor
        {
            PatchSize         = Config.Vision.PatchSize,
            TemporalPatchSize = Config.Vision.TemporalPatchSize,
            MergeSize         = Config.Vision.SpatialMergeSize,
        };
    }

    public string               Directory { get; }
    public Qwen35Config         Config    { get; }
    public Qwen35TextModel      Text      { get; }
    public Qwen35ImageProcessor Processor { get; }
    public string               WeightsDescription => _weights.Description;

    public Qwen35VisionModel Vision
    {
        get
        {
            lock (_visionLock) return _vision ??= new Qwen35VisionModel(Config.Vision, _weights);
        }
    }

    /// <summary>An image's LLM tokens from the vision tower, computed once per <see cref="ImagePatches"/> instance.</summary>
    public float[] ImageFeatures(ImagePatches image) => _features.GetValue(image, patches => Vision.Encode(patches));

    /// <summary>Embeddings and rotary positions of a prompt, with image features in place of the image tokens.</summary>
    public (float[] Embeddings, PositionIds Positions, int RopeDelta) Prepare(MultimodalPrompt prompt, IReadOnlyList<float[]>? imageFeatures = null)
    {
        var embeddings = Text.Embed(prompt.Ids);
        if (prompt.Images.Count == 0) return (embeddings, PositionIds.Sequential(0, prompt.Ids.Length), 0);

        var features = imageFeatures ?? prompt.Images.Select(ImageFeatures).ToList();
        var hidden   = Config.Text.HiddenSize;
        int image = 0, row = 0;
        for (int i = 0; i < prompt.Ids.Length; i++)
        {
            if (prompt.Ids[i] != Config.ImageTokenId) continue;
            if (image >= features.Count) throw new ArgumentException("More image tokens than image features");
            features[image].AsSpan((long)row * hidden, hidden).CopyTo(embeddings.AsSpan((long)i * hidden, hidden));
            if (++row * hidden >= features[image].Length)
            {
                image++;
                row = 0;
            }
        }

        if (image != features.Count || row != 0) throw new ArgumentException("Image tokens and image features do not match");
        var (positions, delta) = RopeIndex(prompt.Ids, prompt.Images);
        return (embeddings, positions, delta);
    }

    /// <summary>
    /// <c>get_rope_index</c>: text runs count up from the running position; an image's tokens take (t, h, w) =
    /// (start, start + row, start + column) over its merged grid, after which the position advances by max(h, w).
    /// </summary>
    public (PositionIds Positions, int RopeDelta) RopeIndex(int[] ids, IReadOnlyList<ImagePatches> images)
    {
        var merge = Config.Vision.SpatialMergeSize;
        var t = new int[ids.Length];
        var h = new int[ids.Length];
        var w = new int[ids.Length];
        int current = 0, image = 0, i = 0, max = -1;
        while (i < ids.Length)
        {
            if (ids[i] != Config.ImageTokenId)
            {
                t[i] = h[i] = w[i] = current++;
                max = Math.Max(max, t[i]);
                i++;
                continue;
            }

            var grid   = images[image++];
            var gridH  = grid.GridH / merge;
            var gridW  = grid.GridW / merge;
            var start  = current;
            for (int frame = 0; frame < grid.GridT; frame++)
            {
                for (int r = 0; r < gridH; r++)
                {
                    for (int c = 0; c < gridW; c++, i++)
                    {
                        if (i >= ids.Length || ids[i] != Config.ImageTokenId) throw new ArgumentException("Image token count does not match the image grid");
                        t[i] = start + frame;
                        h[i] = start + r;
                        w[i] = start + c;
                        max  = Math.Max(max, Math.Max(t[i], Math.Max(h[i], w[i])));
                    }
                }
            }

            current += Math.Max(grid.GridH, grid.GridW) / merge;
        }

        return (new PositionIds(t, h, w), max + 1 - ids.Length);
    }

    public void Dispose() => _weights.Dispose();
}
