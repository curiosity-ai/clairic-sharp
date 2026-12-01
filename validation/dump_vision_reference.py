"""Reference activations of the Qwen3.5 vision tower and image processor, from Hugging Face Transformers.

Writes <out>/manifest.json and raw float32 files:
  pixel_values.f32   [patches, 1536]  processor output (Qwen2VLImageProcessor, 1.6 MP budget as the runtime sets)
  patch_embed.f32    [patches, 1152]
  pos_embed.f32      [patches, 1152]  after adding the interpolated position table
  block_{i}.f32      [patches, 1152]
  merged.f32         [tokens, 4096]   the image tokens the LLM receives
and <out>/image.png, the image the processor read.

Usage: python -I dump_vision_reference.py <model_dir> <out_dir> [--image file] [--blocks N]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from safetensors import safe_open
from transformers import AutoConfig, AutoProcessor
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

torch.set_grad_enabled(False)


def receipt(path):
    """A small synthetic receipt (deterministic) when no image is given."""
    image = Image.new("RGB", (420, 560), "white")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    lines = ["NORTHWIND SUPPLY", "12 Harbor Road", "Date: 2026-09-02", "", "Pens        2 x 4.50   9.00",
             "Paper       1 x 1071.00", "", "TOTAL           $1080.00", "Thank you!"]
    for index, line in enumerate(lines):
        draw.text((24, 24 + index * 34), line, fill=(20, 20, 20), font=font)
    draw.rectangle((16, 16, 404, 340), outline=(120, 40, 40), width=2)
    image.save(path)


def save(out, manifest, name, tensor):
    array = tensor.detach().float().contiguous().numpy()
    array.astype("<f4").tofile(os.path.join(out, name + ".f32"))
    manifest["tensors"][name] = list(array.shape)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("out")
    parser.add_argument("--image", default=None)
    parser.add_argument("--blocks", type=int, default=None)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    image_path = os.path.join(args.out, "image.png")
    if args.image:
        Image.open(args.image).convert("RGB").save(image_path)
    else:
        receipt(image_path)
    image = Image.open(image_path).convert("RGB")

    processor = AutoProcessor.from_pretrained(args.model)
    size = processor.image_processor.size
    size["longest_edge"] = 1600000  # clairic_runtime configure_image_processor(processor, 1600000)
    encoded = processor.image_processor(images=[image], return_tensors="pt")
    pixels, grid = encoded["pixel_values"].float(), encoded["image_grid_thw"]

    config = AutoConfig.from_pretrained(args.model).vision_config
    config._attn_implementation = "sdpa"
    model = Qwen3_5VisionModel(config).float().eval()
    index = json.load(open(os.path.join(args.model, "model.safetensors.index.json")))["weight_map"]
    handles, state = {}, {}
    for key in model.state_dict():
        name = "model.visual." + key
        shard = index[name]
        handles.setdefault(shard, safe_open(os.path.join(args.model, shard), "pt"))
        state[key] = handles[shard].get_tensor(name).float()
    model.load_state_dict(state, strict=True)

    manifest = {"grid_thw": grid[0].tolist(), "tensors": {}}
    save(args.out, manifest, "pixel_values", pixels)

    captured = {}
    model.patch_embed.register_forward_hook(lambda m, i, o: captured.__setitem__("patch_embed", o))
    for number, block in enumerate(model.blocks):
        block.register_forward_hook(lambda m, i, o, n=number: captured.__setitem__(f"block_{n}", o))
    # The position-embedded input is the first block's input.
    model.blocks[0].register_forward_pre_hook(lambda m, i: captured.__setitem__("pos_embed", i[0]))

    output = model(pixels, grid_thw=grid)
    for name in ["patch_embed", "pos_embed"] + [f"block_{n}" for n in range(len(model.blocks))]:
        if name.startswith("block_") and args.blocks is not None and int(name[6:]) >= args.blocks:
            continue
        save(args.out, manifest, name, captured[name])
    save(args.out, manifest, "merged", output.pooler_output)
    json.dump(manifest, open(os.path.join(args.out, "manifest.json"), "w"), indent=1)
    print("grid", grid.tolist(), "merged", tuple(output.pooler_output.shape), file=sys.stderr)


if __name__ == "__main__":
    main()
