"""End-to-end reference for the request pipeline: prompts, typed-record layout, backbone states and head outputs.

Runs the released Python runtime's own encoder (`ClairicFlashModel._encode_request`, from the snapshot's
clairic_runtime package) on a request, then the backbone (layer by layer, fp32, as dump_text_reference.py) on the
typed record, then `ClairicHead.forward_states` and `decode_record`.

Writes <out>/manifest.json with:
  request              the request as sent
  ar_tasks             [[field, token ids], ...]  every autoregressive prompt, in order
  typed                {ids, input_start, input_length, offsets, fields:[{name, kind, query, items, answer_slots}], text}
  decoded              decode_record(...) of the typed head output (JSON-safe)
and float32 tensors: typed_hidden [T, 4096] and head_<name> for every head output.

Usage: python -I dump_runtime_reference.py <model_dir> <runtime_dir> <out_dir> [--request file.json] [--no-backbone]
"""
import argparse
import json
import os
import sys

import torch

torch.set_grad_enabled(False)


DEFAULT_REQUEST = {
    "state": "Invoice from Northwind Supply. Issued 2026-09-02 at 14:30. Items: Pens; Paper. "
             "Subtotal: $1000.00. Tax: $80.00. Total: $1080.00. Payment due within 30 days.",
    "fields": {
        "vendor": {"type": "text", "instructions": "The invoice vendor."},
        "total": {"type": "number", "decimals": 2},
        "issued": {"type": "date"},
        "issued_time": {"type": "time"},
        "paid": {"type": "boolean", "instructions": "Whether the invoice is marked paid."},
        "currency": {"type": "enum", "enum": ["USD", "EUR", "GBP"]},
        "items": {"type": "list", "items": "text", "instructions": "The purchased item names, in order."},
        "tax_rate": {"type": "compute", "instructions": "Tax as a percentage of the subtotal."},
        "terms": {"type": "duration", "unit": "days", "instructions": "Payment terms."},
        "next_total": {"type": "estimate", "min": 0, "max": 5000, "instructions": "Total of the next invoice."},
    },
}


def jsonable(value):
    if isinstance(value, torch.Tensor):
        return value.tolist()
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, float) and value != value:
        return None
    return value


def backbone(model, weights, ids, media=None):
    """Final-norm hidden states of the text backbone, built one layer at a time (as dump_text_reference.py).

    With media, the image features of Transformers' vision tower replace the image tokens' embeddings and the rotary
    positions come from Qwen3_5Model.get_rope_index, as Qwen3_5Model.forward does."""
    import types
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5Model, Qwen3_5RMSNorm, Qwen3_5TextRotaryEmbedding, Qwen3_5VisionModel

    full = AutoConfig.from_pretrained(model)
    config = full.text_config
    config._attn_implementation = "sdpa"
    input_ids = torch.tensor(ids)
    hidden = weights.get("model.language_model.embed_tokens.weight")[input_ids].unsqueeze(0)
    positions = torch.arange(len(ids)).view(1, 1, -1).expand(3, 1, -1)
    if media:
        vision_config = full.vision_config
        vision_config._attn_implementation = "sdpa"
        vision = Qwen3_5VisionModel(vision_config).float().eval()
        vision.load_state_dict({key: weights.get("model.visual." + key) for key in vision.state_dict()}, strict=True)
        grid = media["image_grid_thw"]
        features = vision(media["pixel_values"].float(), grid_thw=grid).pooler_output
        mask = input_ids == full.image_token_id
        hidden[0, mask] = features
        fake = types.SimpleNamespace(config=full)
        fake.get_vision_position_ids = lambda *a, **k: Qwen3_5Model.get_vision_position_ids(fake, *a, **k)
        positions, _ = Qwen3_5Model.get_rope_index(fake, input_ids[None], mm_token_type_ids=mask.long()[None], image_grid_thw=grid)
        del vision
    rotary = Qwen3_5TextRotaryEmbedding(config)
    position_embeddings = rotary(hidden, positions)
    for index in range(config.num_hidden_layers):
        layer = Qwen3_5DecoderLayer(config, index).float().eval()
        weights.load_module(layer, f"model.language_model.layers.{index}.")
        hidden = layer(hidden, position_embeddings=position_embeddings, attention_mask=None)
        hidden = hidden[0] if isinstance(hidden, tuple) else hidden
        print(f"layer {index}", file=sys.stderr)
    norm = weights.load_module(Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps), "model.language_model.norm.")
    return norm(hidden)[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("runtime", help="folder containing the clairic_runtime package")
    parser.add_argument("out")
    parser.add_argument("--request", default=None)
    parser.add_argument("--no-backbone", action="store_true")
    parser.add_argument("--reuse-hidden", action="store_true", help="read typed_hidden.f32 from a previous run")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sys.path.insert(0, args.runtime)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    from transformers import AutoTokenizer
    from clairic_runtime import model as cm
    from clairic_runtime.api import PredictRequest
    from clairic_runtime.backend import ClairicFlashModel
    from clairic_runtime.media_cache import ImageCache
    from clairic_runtime.readout import load_head
    from clairic_runtime.settings import RuntimeSettings

    request = json.load(open(args.request)) if args.request else DEFAULT_REQUEST
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    runtime = object.__new__(ClairicFlashModel)
    processor = None
    if request.get("images"):
        from transformers import AutoProcessor
        processor = AutoProcessor.from_pretrained(args.model)
        processor.tokenizer = tokenizer
        cm.configure_image_processor(processor, 1600000)
        if getattr(processor, "image_token_id", None) is None:
            processor.image_token_id = tokenizer.convert_tokens_to_ids(processor.image_token)
    runtime.tokenizer, runtime.processor = tokenizer, processor
    runtime.settings = RuntimeSettings(model_path=args.model, version="1", model_id="clairic-flash", max_length=65273, max_concurrency=1)
    runtime._image_cache = ImageCache()
    record, forecasts, tasks, item, eos = runtime._encode_request(PredictRequest.model_validate(request))

    manifest = {
        "request": request,
        "ar_tasks": [[name, list(ids)] for name, ids, _ in tasks],
        "ar_schemas": {name: record["_ar_constraints"][name] for name, _, _ in tasks},
        "forecasts": forecasts,
        "tensors": {},
    }
    if record.get("_original_images"):
        from PIL import Image
        manifest["image_sizes"] = [list(image.size) for image in record["_original_images"]]
    if item is not None:
        manifest["typed"] = {
            "ids": list(item.input_ids),
            "input_start": item.input_start,
            "input_length": len(item.offsets),
            "offsets": [list(o) for o in item.offsets],
            "text": item.text,
            "fields": [{"name": f.name, "kind": f.kind, "query": f.query, "items": f.items, "answer_slots": f.answer_slots} for f in item.fields],
            "specs": {f.name: item.record["fields"][f.name] for f in item.fields},
        }

    if item is not None and not args.no_backbone:
        from dump_text_reference import Weights, save
        weights = Weights(args.model)
        hidden_path = os.path.join(args.out, "typed_hidden.f32")
        if args.reuse_hidden and os.path.exists(hidden_path):
            import numpy as np
            states = torch.from_numpy(np.fromfile(hidden_path, dtype="<f4").reshape(len(item.input_ids), -1).copy())
            manifest["tensors"]["typed_hidden"] = list(states.shape)
        else:
            states = backbone(args.model, weights, list(item.input_ids), item.media)
            save(args.out, manifest, "typed_hidden", states)

        head = load_head(__import__("pathlib").Path(args.model))
        start, length, kinds, queries, items = cm.parse_prediction_layout(cm.prediction_layout(item), len(item.input_ids))
        views = cm.prediction_views(kinds, queries, items)
        output = head.forward_states(states, start, start + length, views)
        for name, value in output.items():
            if isinstance(value, torch.Tensor):
                save(args.out, manifest, "head_" + name, value)
        from clairic_runtime.readout import read_record
        output = read_record(head, states, item, weights.get("lm_head.weight"))
        for name in ("slot_ids", "slot_log_probs"):
            if name in output:
                save(args.out, manifest, "head_" + name, output[name].float())
        values = cm.expand_output(cm.compact_output(output).cpu(), item, bins=head.bins.out_features,
                                  estimate_lexical=head.estimate_lexical, span_trim=head.span_trim,
                                  number_groups=head.number_groups, number_pointer=head.number_pointer)
        manifest["decoded"] = jsonable(cm.decode_record(values, item, tokenizer))

    json.dump(manifest, open(os.path.join(args.out, "manifest.json"), "w"), indent=1, ensure_ascii=False)
    print(len(tasks), "AR tasks;", "typed fields:", [f.name for f in item.fields] if item else None, file=sys.stderr)


if __name__ == "__main__":
    main()
