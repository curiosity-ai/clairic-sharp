using System.Text.Json;

namespace Clairic.Models;

/// <summary>The parts of a Qwen3.5 <c>config.json</c> the C# model uses.</summary>
public sealed class Qwen35TextConfig
{
    public int      HiddenSize            { get; init; } = 4096;
    public int      IntermediateSize      { get; init; } = 12288;
    public int      NumLayers             { get; init; } = 32;
    public int      NumAttentionHeads     { get; init; } = 16;
    public int      NumKeyValueHeads      { get; init; } = 4;
    public int      HeadDim               { get; init; } = 256;
    public int      LinearKeyHeads        { get; init; } = 16;
    public int      LinearValueHeads      { get; init; } = 32;
    public int      LinearKeyHeadDim      { get; init; } = 128;
    public int      LinearValueHeadDim    { get; init; } = 128;
    public int      ConvKernel            { get; init; } = 4;
    public float    RmsNormEps            { get; init; } = 1e-6f;
    public double   RopeTheta             { get; init; } = 10_000_000;
    public double   PartialRotaryFactor   { get; init; } = 0.25;
    public int[]    MropeSection          { get; init; } = [11, 11, 10];
    public bool     MropeInterleaved      { get; init; } = true;
    public int      VocabSize             { get; init; } = 248320;
    public int      EosTokenId            { get; init; } = 248046;
    public string[] LayerTypes            { get; init; } = [];

    public int RotaryDim => (int)(HeadDim * PartialRotaryFactor);

    public bool IsFullAttention(int layer) => LayerTypes[layer] == "full_attention";
}

public sealed class Qwen35VisionConfig
{
    public int Depth                 { get; init; } = 27;
    public int HiddenSize            { get; init; } = 1152;
    public int IntermediateSize      { get; init; } = 4304;
    public int NumHeads              { get; init; } = 16;
    public int PatchSize             { get; init; } = 16;
    public int TemporalPatchSize     { get; init; } = 2;
    public int SpatialMergeSize      { get; init; } = 2;
    public int InChannels            { get; init; } = 3;
    public int OutHiddenSize         { get; init; } = 4096;
    public int NumPositionEmbeddings { get; init; } = 2304;
    public double RopeTheta          { get; init; } = 10_000;
}

public sealed class Qwen35Config
{
    public required Qwen35TextConfig   Text   { get; init; }
    public required Qwen35VisionConfig Vision { get; init; }
    public int ImageTokenId       { get; init; } = 248056;
    public int VideoTokenId       { get; init; } = 248057;
    public int VisionStartTokenId { get; init; } = 248053;
    public int VisionEndTokenId   { get; init; } = 248054;

    public static Qwen35Config Load(string directory)
    {
        using var document = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(directory, "config.json")));
        var root   = document.RootElement;
        var text   = root.GetProperty("text_config");
        var rope   = text.GetProperty("rope_parameters");
        var vision = root.GetProperty("vision_config");

        if (text.GetProperty("model_type").GetString() != "qwen3_5_text") throw new InvalidDataException("Expected a Qwen3.5 text config");
        if (rope.GetProperty("rope_type").GetString() != "default") throw new NotSupportedException("Only default rope is supported");
        if (text.TryGetProperty("attn_output_gate", out var gate) && !gate.GetBoolean()) throw new NotSupportedException("Expected gated attention output");

        return new Qwen35Config
        {
            Text = new Qwen35TextConfig
            {
                HiddenSize          = text.GetProperty("hidden_size").GetInt32(),
                IntermediateSize    = text.GetProperty("intermediate_size").GetInt32(),
                NumLayers           = text.GetProperty("num_hidden_layers").GetInt32(),
                NumAttentionHeads   = text.GetProperty("num_attention_heads").GetInt32(),
                NumKeyValueHeads    = text.GetProperty("num_key_value_heads").GetInt32(),
                HeadDim             = text.GetProperty("head_dim").GetInt32(),
                LinearKeyHeads      = text.GetProperty("linear_num_key_heads").GetInt32(),
                LinearValueHeads    = text.GetProperty("linear_num_value_heads").GetInt32(),
                LinearKeyHeadDim    = text.GetProperty("linear_key_head_dim").GetInt32(),
                LinearValueHeadDim  = text.GetProperty("linear_value_head_dim").GetInt32(),
                ConvKernel          = text.GetProperty("linear_conv_kernel_dim").GetInt32(),
                RmsNormEps          = text.GetProperty("rms_norm_eps").GetSingle(),
                RopeTheta           = rope.GetProperty("rope_theta").GetDouble(),
                PartialRotaryFactor = rope.TryGetProperty("partial_rotary_factor", out var p) ? p.GetDouble() : 1.0,
                MropeSection        = rope.GetProperty("mrope_section").EnumerateArray().Select(e => e.GetInt32()).ToArray(),
                MropeInterleaved    = rope.TryGetProperty("mrope_interleaved", out var i) && i.GetBoolean(),
                VocabSize           = text.GetProperty("vocab_size").GetInt32(),
                EosTokenId          = text.GetProperty("eos_token_id").GetInt32(),
                LayerTypes          = text.GetProperty("layer_types").EnumerateArray().Select(e => e.GetString()!).ToArray(),
            },
            Vision = new Qwen35VisionConfig
            {
                Depth                 = vision.GetProperty("depth").GetInt32(),
                HiddenSize            = vision.GetProperty("hidden_size").GetInt32(),
                IntermediateSize      = vision.GetProperty("intermediate_size").GetInt32(),
                NumHeads              = vision.GetProperty("num_heads").GetInt32(),
                PatchSize             = vision.GetProperty("patch_size").GetInt32(),
                TemporalPatchSize     = vision.GetProperty("temporal_patch_size").GetInt32(),
                SpatialMergeSize      = vision.GetProperty("spatial_merge_size").GetInt32(),
                InChannels            = vision.GetProperty("in_channels").GetInt32(),
                OutHiddenSize         = vision.GetProperty("out_hidden_size").GetInt32(),
                NumPositionEmbeddings = vision.GetProperty("num_position_embeddings").GetInt32(),
            },
            ImageTokenId       = root.GetProperty("image_token_id").GetInt32(),
            VideoTokenId       = root.GetProperty("video_token_id").GetInt32(),
            VisionStartTokenId = root.GetProperty("vision_start_token_id").GetInt32(),
            VisionEndTokenId   = root.GetProperty("vision_end_token_id").GetInt32(),
        };
    }
}
