"""Contact sheet of all 159 coin templates using PIL (matplotlib savefig crashes in this conda env)."""
import ast, pathlib, re, sys
from PIL import Image, ImageDraw, ImageFont
ROOT = pathlib.Path(__file__).resolve().parents[2]
src = (ROOT / "measurements/gogunbuntu_analysis/20261004/scripts/__Packages/ItemData.as").read_text(encoding="utf-8")
T = [ast.literal_eval(m) for m in re.findall(r"this\.item\.push\((\[.*\])\);", src)]
OUT = ROOT / "docs/video/figures"; OUT.mkdir(parents=True, exist_ok=True)
S = 5  # px per coin cell
cols = 6
cw, ch = 42 * S + 10, 11 * S + 26
rows = (len(T) + cols - 1) // cols
img = Image.new("RGB", (cols * cw, rows * ch), "#101522")
d = ImageDraw.Draw(img)
BC = {1: "#ff5a5a", 2: "#3fbf6f", 3: "#58a6ff", 4: "#ffffff"}
for i, t in enumerate(T):
    ox, oy = (i % cols) * cw + 5, (i // cols) * ch + 14
    gold = sum(1 for b in t[1:] for z in b if z < 100); silver = sum(1 for b in t[1:] for z in b if z >= 100)
    d.text((ox, oy - 13), f"#{i} g{gold} s{silver}", fill="#8da0c0")
    for bi, block in enumerate(t[1:]):
        for z in block:
            code = z - 100 if z >= 100 else z
            x, y = ox + (bi * 4 + code % 4) * S, oy + (code // 4) * S
            d.rectangle([x, y, x + S - 2, y + S - 2], fill="#ffd34d" if z < 100 else "#9aa6bd")
    for bi, bt in enumerate(t[0]):
        d.rectangle([ox + bi * 4 * S, oy + 10 * S, ox + (bi + 1) * 4 * S - 2, oy + 10 * S + 2], fill=BC.get(bt, "#666"))
img.save(OUT / "struggling_coin_templates.png")
print(img.size)
