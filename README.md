# clairic-sharp

A pure C# (.NET 11) implementation of Cloudflare's
[Clairic Flash](https://huggingface.co/Cloudflare/clairic-flash): a 9B multimodal model (a Qwen3.5-9B finetune plus a
typed readout head) that turns a state, optional images and a schema of typed fields into structured answers with
confidence scores.

No Python, no native libraries, no GPU: the tokenizer, the hybrid Gated-DeltaNet/attention backbone, the vision
tower, the Clair head, grammar-constrained decoding and the request runtime are all managed code with SIMD kernels.
Every stage is validated against the reference implementation, layer by layer (see [Validation](#validation)).

```
clairic-cli download --dir ~/models/clairic-flash          # 19 GB, resumable, SHA-256 verified
clairic-cli quantize --model ~/models/clairic-flash --format q8_0   # optional: 9.5 GB (q4_0: 7.2 GB)
clairic-cli predict  --model ~/models/clairic-flash --format q8_0 samples/invoice.json
```

```jsonc
// samples/invoice.json
{
  "state": "Invoice from Northwind Supply. Issued 2026-09-02. Items: Pens; Paper. Total: $1080.00.",
  "fields": {
    "vendor": {"type": "text", "instructions": "The invoice vendor."},
    "total":  {"type": "number", "decimals": 2},
    "issued": {"type": "date"},
    "items":  {"type": "list", "items": "text", "instructions": "The purchased item names, in order."}
  }
}
```

```jsonc
// answers (abridged)
"vendor": {"type": "text",   "value": "Northwind Supply", "span": [13, 29], "confidence": 0.998, "p_null": 3.1e-05, ...},
"total":  {"type": "number", "value": 1080.0, "span": [77, 85], "confidence": 0.996, ...},
"issued": {"type": "date",   "value": "2026-09-02", "confidence": 0.960, "p_null": 0.0078},
"items":  {"type": "list",   "value": ["Pens", "Paper"], "spans": [[57, 61], [63, 68]], "complete": true, ...}
```

## Using the library

```csharp
using System.Text.Json.Nodes;
using Clairic.IO;
using Clairic.Numerics;
using Clairic.Runtime;

using (var downloader = new ModelDownloader())
    await downloader.DownloadAsync("/models/clairic-flash");                       // Cloudflare/clairic-flash

WeightQuantizer.Quantize("/models/clairic-flash", "/models/clairic-flash/model.q8_0.safetensors", WeightFormat.Q8_0);

using var clairic = new ClairicRuntime("/models/clairic-flash", WeightFormat.Q8_0);
var response = clairic.Predict(JsonNode.Parse(File.ReadAllText("request.json"))!.AsObject());
Console.WriteLine(PyJson.Dumps(response));
```

The request and response formats are the reference's (`systemone` in the model card): `state`, `images` (base64
data URIs or `{content_type, base64, rotation}`), `fields`, `reference_date`, `options.include_quantiles`,
`options.return_state_text`; the response carries `answers`, `truncated` and `usage`. Field types: `text`,
`number`, `date`, `time`, `datetime`, `duration`, `boolean`, `enum`, `object`, `list`, `compute`, `estimate`,
`forecast`.

The lower layers are usable on their own: `Qwen35Model` (text backbone + vision tower + multimodal glue),
`QwenTokenizer`, `ClairicHead` / `HeadDecoder`, `Generator` (batched grammar-constrained greedy decoding) and
`Grammars` (byte-level automata for JSON schemas, substrings of a source, literal sets).

## How it works

| Piece | Code | Notes |
|---|---|---|
| Downloader | `IO/ModelDownloader.cs` | Lists the pinned commit's files, resumes `.partial` downloads with range requests, retries, verifies the hub's SHA-256 for every LFS file. `HF_TOKEN` / `HF_ENDPOINT` honoured. |
| Weights | `IO/SafeTensors.cs`, `IO/WeightStore.cs` | Memory-mapped safetensors read in place; bf16 checkpoint or a Clairic quantized file. |
| Quantization | `Numerics/QuantizedMatrix.cs`, `IO/WeightStore.cs` (`WeightQuantizer`) | ggml-layout `Q8_0` (34 B / 32 weights) and `Q4_0` (18 B / 32 weights, least-squares block scales). `q8_0` quantizes every 2-D backbone, vision and LM-head weight; `q4_0` puts the MLP projections (~60% of the parameters) in 4 bits and keeps the rest in 8 (`--uniform` for all 4-bit). Norms, biases, conv kernels, the position table and the head stay in full precision. Stored as a regular safetensors file (`U8` tensors + per-tensor format metadata). |
| Kernels | `Numerics/Gemm.cs`, `WeightMatrix.cs`, `Kernels.cs` | fp32 compute throughout. Prompt-sized products dequantize 16-row weight tiles and run a 4×4 AVX-512/AVX2 FMA micro-kernel; single tokens dot directly against bf16/Q8/Q4 rows. |
| Tokenizer | `Text/QwenTokenizer.cs` | Byte-level BPE from `tokenizer.json`; the Qwen pre-tokenizer pattern implemented over code points; NFC with offset alignment; added tokens (`split_special_tokens` supported); UTF-16 offsets. |
| Text backbone | `Models/Qwen35TextModel.cs` | 24 Gated DeltaNet layers (causal depthwise conv, gated delta rule run recurrently with per-head state) and 8 gated attention layers (q/k RMSNorm, partial interleaved M-RoPE, GQA, sigmoid output gate). KV and recurrent caches; chunked prefill; batched decoding across sequences. |
| Vision | `Models/Qwen35VisionModel.cs`, `Qwen35ImageProcessor.cs`, `Imaging/` | PNG/JPEG decoding (stb-derived, EXIF orientation), transparency composited onto white as PIL does, page-orientation detection from dotted-letter geometry (`DocumentOrientation`, the reference's Otsu + connected-component vote), sparse-page focusing, smart-resize to the 1.6 MP budget with torchvision's fixed-point antialiased bicubic (bit-exact), pixels rounded to bf16 as the reference's media payload stores them, 27 ViT blocks with 2-D RoPE, 2×2 patch merger. Image features are computed once per request. |
| Multimodal | `Models/Qwen35Model.cs` | Image features scattered over `<|image_pad|>` tokens; `get_rope_index` 3-D positions. |
| Clair head | `Head/ClairicHead.cs`, `Head/HeadDecoder.cs` | The lexical readout: two-layer routing decoder, null/span/copy pointers, sign-exponent-digit numbers with digit groups, years/months/days, times, estimate bins with the lexical mixture and quantiles, number/date lists. |
| Constrained decoding | `Generation/` | Grammars compile to byte NFAs, determinized lazily; a vocabulary trie walk yields each step's exact token mask, so confidences and `p_null` are the masked distribution's, as with the reference's xgrammar. |
| Runtime | `Runtime/` | Request validation and expansion, AR prompts (`ar.py`), source grounding (`grounding.py`: substring grammars, literal number sets, spans), the typed-record prompt (`encode_record`), scoring (`scalar_result`), null recovery, printed date/number normalization, list and forecast assembly, usage accounting. |

## Validation

[`validation/`](validation/README.md) holds the reference dumpers and the `clairic-cli validate-*` commands that
compare against them. Results on this repository's references (fp32 compute, bf16 weights unless stated):

| Check | Result |
|---|---|
| Tokenizer vs `tokenizers` (46 cases × ids, offsets, decode) | identical |
| Text backbone, each of 32 layers fed the reference input | rel-L2 1.8e-7 – 3.3e-7 per layer |
| Text backbone chained, final norm / last-token logits | rel-L2 1.1e-6 / 1.5e-6, same argmax |
| Cached decode, batched decode vs one prefill | ≤ 1.2e-6 |
| Image preprocessing (pixel values vs Transformers' processor) | identical (≤ 1.2e-7), same grid |
| Vision tower, each of 27 blocks isolated / chained / merged tokens | ≤ 4.2e-7 / 3.5e-6 / 1.0e-5 |
| Clair head outputs on reference hidden states (13 tensors) | rel-L2 ≤ 8.9e-7; decoded answers identical |
| AR prompts and typed prompt (text request, 54 + 1; image request, 2 + 1) | token-identical to `clairic_runtime` |
| Image request end to end: PNG bytes → vision → feature scatter → 3-D RoPE → backbone → head → answer | final hidden rel-L2 3.8e-5; date, confidence (0.88203 vs 0.88203) and p_null identical |
| Grammar masks vs xgrammar (106 steps over substring, literal and JSON-schema grammars) | identical |
| Page-orientation votes and rotation vs the reference (OpenCV), 8 rendered pages | identical |
| Q8_0 weights: final norm / last-token logits vs the fp32 reference | rel-L2 1.2e-2 / 2.2e-2, cosine 0.9999, same argmax |
| Q4_0 weights (mixed): final norm / last-token logits | rel-L2 1.5e-1 / 2.1e-1 (uniform 4-bit: 2.1e-1 / 3.2e-1) |
| Sample invoice, Q8_0 vs Q4_0 answers | identical values; confidences within 0.005 |

## Performance

On 4 cores of a Xeon (AVX-512): matrix products run at 175–197 GFLOPS for prompt-sized inputs (about 70% of
the cores' FMA peak, ~10 prompt tokens/s for the 9B backbone) and at memory bandwidth for single tokens. The sample
invoice request (4 generated fields + list items, 1 typed field, 1,244 prompt tokens) takes about 95 s on Q8_0; the
receipt image request about 2 minutes. Cost follows the reference's prompt layout: a list of dates, for example,
becomes one typed field per possible item, so `samples/all-types.json` builds a 7,296-token typed prompt and takes
17 minutes on this machine. bf16 weights (19 GB) need that much free RAM for the page cache; with less,
use Q8_0 (9.5 GB) or Q4_0 (7.2 GB). `clairic-cli bench` measures the kernels.

## What is not ported

The reference runtime layers many targeted heuristics over the core pipeline. Ported: everything a request goes
through by default — validation, forecast and list expansion, date-role guidance, explicit temporal reads, source-only
number reads, the financial-scope list guidance, grounding, null recovery, typed readout, assembly. Not ported (the
C# runtime answers these requests with the core pipeline instead):

- PDF documents (`documents`): render pages to images and send them as `images`.
- Image-specific supplementary views: identifier spelling and focus views, party-name views, table/ragged/financial
  row binding, purchase-order detail views, PDF number focus.
- Text supplements: table-row source binding (`table_rows`), source-date supplements, receipt-total completion,
  row-omission repair, payment-row printed numbers.
- WebP images (PNG and JPEG are decoded).
- The 27B sibling (`Clairic27BModel`).

Lists are generated item by item in waves of four, stopping at a list's first null; the reference generates the first
32 items in parallel. Answers are the same (assembly ends at the first null); `usage` counts only executed work.

## Building

```bash
dotnet build Clairic.slnx -c Release
./tests/Clairic.Tests/bin/Release/net11.0/Clairic.Tests     # unit tests; model tests need CLAIRIC_MODEL
```

## License

The C# code in this repository is a port of the Apache-2.0 licensed Clairic runtime and the Hugging Face
Transformers Qwen3.5 implementation; the PNG/JPEG decoders are ports of stb_image (public domain / MIT). The model
weights are released by Cloudflare under Apache-2.0.
