"""Writes tokenizer reference cases (ids and UTF-16 offsets) from the Hugging Face fast tokenizer."""
import json, sys
from transformers import AutoTokenizer

model, out = sys.argv[1], sys.argv[2]
tok = AutoTokenizer.from_pretrained(model)
cases = [
    "Hello, world!", "Invoice from Northwind Supply. Issued 2026-09-02. Items: Pens; Paper. Total: $1080.00.",
    "  leading spaces\n\n\ttabs\r\nwindows  ", "I'm you're we've they'll he'd IT'S DON'T", "12345 1,234.56 €99,00",
    "naïve café résumé coöperate", "é combining Å̊", "日本語のテキストと中文", "emoji 😀👍🏽 family 👨‍👩‍👧",
    "𝓗𝓮𝓵𝓵𝓸 math letters 𐐷", "<|im_start|>system\nYou are<|im_end|>\n<think>\n\n</think>\n", "line1\n\n\nline2   \n end",
    "a  b   c    d", "{\"key\": [1, 2.5, null, true], \"x\": \"y\\n\"}", "العربية ١٢٣ हिन्दी", " nbsp narrow thin",
    "", " ", "\n", "x" * 50, "Price:$12.00 EUR", "Größe Straße ÄÖÜ", "TOTAL DUE\t\t$1,080.00\r\n",
]
records = []
for split in (False, True):
    for text in cases:
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True, split_special_tokens=split)
        def u16(i):
            return len(text[:i].encode('utf-16-le')) // 2
        records.append({"text": text, "split": split, "ids": enc.input_ids,
                        "offsets": [[u16(a), u16(b)] for a, b in enc.offset_mapping],
                        "decoded": tok.decode(enc.input_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)})
json.dump(records, open(out, "w"), ensure_ascii=False, indent=0)
print(len(records), "cases")
