"""Pages in four orientations with the reference's detected rotation and votes (clairic_runtime/orientation.py)."""
import json, sys
from PIL import Image, ImageDraw, ImageFont

runtime, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, runtime)
from clairic_runtime.orientation import document_rotation

text = ("This invoice lists printing jobs, binding services, digital imaging and shipping. "
        "Items in this list: jigsaw kits, ink jets, inline joints, initial invoices, minimum billing, "
        "julienne knives, missing pins, fitting jigs, live editing, joint injections and similar items. ") * 3
image = Image.new("RGB", (900, 1200), "white")
draw = ImageDraw.Draw(image)
font = ImageFont.truetype(sys.argv[3] if len(sys.argv) > 3 else "DejaVuSansCondensed.ttf", 22)
words, line, y = text.split(), "", 40
for word in words:
    if draw.textlength(line + " " + word, font=font) > 820:
        draw.text((40, y), line, fill="black", font=font); line, y = word, y + 34
    else:
        line = (line + " " + word).strip()
draw.text((40, y), line, fill="black", font=font)
cases = []
for turn in (0, 90, 180, 270):
    page = image.rotate(turn, expand=True)  # counter-clockwise: the page needs `turn` degrees clockwise back
    name = f"page_{turn}.png"
    page.save(f"{out}/{name}")
    rotation, votes = document_rotation(page)
    cases.append({"file": name, "rotation": rotation, "votes": votes})
json.dump(cases, open(f"{out}/cases.json", "w"), indent=1)
print(cases)
