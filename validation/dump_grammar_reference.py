"""Token masks from xgrammar (the reference's constrained-decoding library) for the grammars the runtime uses.

For each case, walks a token path and records, at every step, the set of tokens xgrammar allows (as a base64
bitset over the model vocabulary). The C# side rebuilds the same grammar and must allow exactly the same tokens.

Usage: python -I dump_grammar_reference.py <model_dir> <runtime_dir> <out.json>
"""
import base64
import json
import sys

import numpy as np
import torch
import xgrammar as xgr
from transformers import AutoTokenizer

VOCAB = 248320


def main():
    model, runtime, out = sys.argv[1:4]
    sys.path.insert(0, runtime)
    from clairic_runtime import grounding

    tokenizer = AutoTokenizer.from_pretrained(model)
    info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=VOCAB)
    compiler = xgr.GrammarCompiler(info)
    source = ("Invoice from Northwind Supply. Issued 2026-09-02 at 14:30.\nItems: Pens; \"Paper\" A4.  "
              "Subtotal: $1,000.00. Tax: $80.00. Total: $1080.00 — café ✓ 😀. Due within 30 days.")
    collapsed = grounding.collapse_whitespace(source)[0]
    numbers = grounding.Source(source).constraint({"type": "number", "source_only": True})["ebnf"]

    cases = [
        {"kind": "substring", "source": source, "nullable": True, "normalized": collapsed,
         "grammar": grounding.text_grammar(source, nullable=True, normalized_source=collapsed),
         "paths": ['"Northwind Supply"', '"Paper\\" A4. Subtotal"', 'null', '"café ✓ 😀"']},
        {"kind": "substring", "source": source, "nullable": False, "normalized": None,
         "grammar": grounding.text_grammar(source, nullable=False), "paths": ['"\\"Paper\\""']},
        {"kind": "literals", "literals": [line.strip().strip('"') for line in numbers.split("::=", 1)[1].split("|")],
         "grammar": numbers, "paths": ["1080", "null", "30", "1000"]},
    ]
    schemas = [
        ({"type": ["number", "null"]}, ["1080.5", "null", "-0.25e3"]),
        ({"type": ["integer", "null"]}, ["42", "null"]),
        ({"type": ["boolean", "null"]}, ["true", "null"]),
        ({"type": ["string", "null"]}, ['"Northwind \\"Supply\\" é"', "null"]),
        ({"enum": ["USD", "EUR", "GBP", None]}, ['"EUR"', "null"]),
        ({"type": ["object", "null"], "properties": {"name": {"type": ["string", "null"]}, "amount": {"type": ["number", "null"]}},
          "required": ["name", "amount"], "additionalProperties": False}, ['{"name": "Pens", "amount": 9.5}', 'null']),
    ]
    for schema, paths in schemas:
        cases.append({"kind": "json_schema", "schema": schema, "paths": paths})

    for case in cases:
        compiled = (compiler.compile_json_schema(json.dumps(case["schema"]), any_whitespace=True)
                    if case["kind"] == "json_schema" else compiler.compile_grammar(case["grammar"]))
        case.pop("grammar", None)
        case["walks"] = []
        for path in case["paths"]:
            matcher = xgr.GrammarMatcher(compiled)
            ids = tokenizer(path, add_special_tokens=False).input_ids + [tokenizer.convert_tokens_to_ids("<|im_end|>")]
            masks = []
            for token in ids:
                bitmask = xgr.allocate_token_bitmask(1, VOCAB)
                matcher.fill_next_token_bitmask(bitmask)
                allowed = xgr.apply_token_bitmask_inplace  # noqa: F841 (documents the API the runtime uses)
                bits = np.unpackbits(bitmask.numpy().view(np.uint8), bitorder="little")[:VOCAB]
                masks.append(base64.b64encode(np.packbits(bits, bitorder="little").tobytes()).decode())
                if not bits[token]:
                    raise SystemExit(f"path {path!r} token {token} not allowed by xgrammar")
                if not matcher.accept_token(token):
                    raise SystemExit(f"path {path!r} rejected at {token}")
            case["walks"].append({"path": path, "tokens": ids, "masks": masks})
        print(case["kind"], [len(w["tokens"]) for w in case["walks"]], file=sys.stderr)
    json.dump(cases, open(out, "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
