# Validation against the reference

Every stage of the C# port is checked against the reference implementation it replaces: Hugging Face Transformers
for the network, the snapshot's own `clairic_runtime` package for prompts and the typed head, and xgrammar for
constrained decoding. The Python scripts here write reference tensors; the `clairic-cli validate-*` commands
recompute the same thing in C# and compare.

The full model does not fit in RAM in fp32 (36 GB), so the backbone references are built one decoder layer at a
time: each `Qwen3_5DecoderLayer` is instantiated on its own, loaded with only its own weights (bf16 widened to fp32),
run, and freed. The math is Transformers' own (`modeling_qwen3_5.py`, sdpa attention, the chunked gated delta rule).

## Setup

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install "transformers>=5.10" safetensors numpy pillow jinja2 xgrammar pydantic jsonschema opencv-python-headless pypdfium2
clairic-cli download --dir ~/models/clairic-flash --all   # --all also fetches clairic_runtime/ (needed by two scripts)
```

## Checks

| Stage | Reference script | C# check | What is compared |
|---|---|---|---|
| Tokenizer | `tokenizer_fixture.py` | `TokenizerTests` (tests project) | ids, UTF-16 offsets and decoding of 46 strings (NFC, CJK, emoji, astral letters, special tokens) |
| Text backbone | `dump_text_reference.py` | `validate-text` | embeddings; each of the 32 layers fed the reference input (isolated); the whole stack from the embeddings (chained); final norm; last-token logits; cached decode; batched decode |
| Vision tower | `dump_vision_reference.py` | `validate-vision` | the processor's pixel values; patch embedding; interpolated position embeddings; each of the 27 blocks isolated and chained; the merged image tokens |
| Clair head | `dump_runtime_reference.py` | `validate-head` | every output tensor of `ClairicHead.forward_states` on the reference hidden states, then the decoded answers (`decode_record`) |
| Prompts | `dump_runtime_reference.py` | `validate-prompts` | every autoregressive prompt and the typed-readout prompt, token for token, plus the typed field layout and answer slots |
| Grammars | `dump_grammar_reference.py` | `validate-grammar` | xgrammar's allowed-token mask at every step of token paths through substring, literal and JSON-schema grammars |

```bash
M=~/models/clairic-flash
python -I validation/dump_text_reference.py   $M validation/out/text
python -I validation/dump_vision_reference.py $M validation/out/vision
python -I validation/dump_runtime_reference.py $M $M validation/out/runtime
python -I validation/dump_grammar_reference.py $M $M validation/out/grammar.json

clairic-cli validate-text    --model $M --reference validation/out/text    [--format q8_0|q4_0]
clairic-cli validate-vision  --model $M --reference validation/out/vision  [--format q8_0|q4_0]
clairic-cli validate-head    --model $M --reference validation/out/runtime
clairic-cli validate-prompts --model $M --reference validation/out/runtime
clairic-cli validate-grammar --model $M --cases validation/out/grammar.json
```

Each command prints one line per stage (max |Δ|, relative L2 error, cosine) and exits non-zero on failure.
