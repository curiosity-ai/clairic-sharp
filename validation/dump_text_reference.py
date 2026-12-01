"""Layer-by-layer reference activations of the Qwen3.5 text backbone, computed with Hugging Face Transformers.

The full model does not fit in memory in fp32, so each decoder layer is built on its own
(`Qwen3_5DecoderLayer`), loaded with just its own weights (bf16 widened to fp32), run, and freed.
The math is Transformers' own: the same modules `Qwen3_5ForConditionalGeneration` is made of.

Writes <out>/manifest.json and one raw little-endian float32 file per tensor:
  embeddings.f32           [T, hidden]   token embeddings (the input of layer 0)
  layer_{i}.f32            [T, hidden]   output of decoder layer i
  final_norm.f32           [T, hidden]   after the final RMSNorm (what the clair head reads)
  logits_last.f32          [vocab]       LM-head logits of the last token

Usage: python -I dump_text_reference.py <model_dir> <out_dir> [--text "..."] [--ids 1,2,3]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5RMSNorm,
    Qwen3_5TextRotaryEmbedding,
)

torch.set_grad_enabled(False)


class Weights:
    def __init__(self, directory):
        index = json.load(open(os.path.join(directory, "model.safetensors.index.json")))["weight_map"]
        self.directory, self.index, self.handles = directory, index, {}

    def get(self, name):
        shard = self.index[name]
        if shard not in self.handles:
            self.handles[shard] = safe_open(os.path.join(self.directory, shard), "pt")
        return self.handles[shard].get_tensor(name).float()

    def load_module(self, module, prefix):
        state = {key: self.get(prefix + key) for key in module.state_dict()}
        module.load_state_dict(state, strict=True)
        return module


def save(out, manifest, name, tensor):
    array = tensor.detach().float().contiguous().numpy()
    array.astype("<f4").tofile(os.path.join(out, name + ".f32"))
    manifest["tensors"][name] = list(array.shape)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("out")
    parser.add_argument("--text", default="<|im_start|>user\nInvoice from Northwind Supply. Issued 2026-09-02. Total: $1080.00.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    parser.add_argument("--ids", default=None)
    parser.add_argument("--layers", type=int, default=None, help="stop after this many layers")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    config = AutoConfig.from_pretrained(args.model).text_config
    config._attn_implementation = "sdpa"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    ids = [int(x) for x in args.ids.split(",")] if args.ids else tokenizer(args.text, add_special_tokens=False).input_ids
    weights = Weights(args.model)
    manifest = {"ids": ids, "tensors": {}, "layer_types": config.layer_types}

    embed = weights.get("model.language_model.embed_tokens.weight")
    hidden = embed[torch.tensor(ids)].unsqueeze(0)
    del embed
    save(args.out, manifest, "embeddings", hidden[0])

    rotary = Qwen3_5TextRotaryEmbedding(config)
    positions = torch.arange(len(ids)).view(1, 1, -1).expand(3, 1, -1)
    position_embeddings = rotary(hidden, positions)

    count = args.layers or config.num_hidden_layers
    for index in range(count):
        layer = Qwen3_5DecoderLayer(config, index).float().eval()
        weights.load_module(layer, f"model.language_model.layers.{index}.")
        hidden = layer(hidden, position_embeddings=position_embeddings, attention_mask=None)
        if isinstance(hidden, tuple):
            hidden = hidden[0]
        save(args.out, manifest, f"layer_{index}", hidden[0])
        print(f"layer {index} ({config.layer_types[index]}): max |h| = {hidden.abs().max():.3f}", file=sys.stderr)
        del layer

    if count == config.num_hidden_layers:
        norm = weights.load_module(Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps), "model.language_model.norm.")
        final = norm(hidden)
        save(args.out, manifest, "final_norm", final[0])
        head = weights.get("lm_head.weight")
        save(args.out, manifest, "logits_last", head @ final[0, -1])

    json.dump(manifest, open(os.path.join(args.out, "manifest.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
