"""Render every coin template of Struggling from the original ItemData.as and summarize the map tables.

Coin code z: z>=100 silver (z-=100), otherwise gold. column=z%4, row=floor(z/4).
Writes a contact sheet so that hidden shapes can be spotted by eye.
"""
import ast
import collections
import pathlib
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "measurements/gogunbuntu_analysis/20261004/scripts/__Packages"
OUT = ROOT / "docs/video/figures"
OUT.mkdir(parents=True, exist_ok=True)

source = (SCRIPTS / "ItemData.as").read_text(encoding="utf-8")
templates = [ast.literal_eval(m) for m in re.findall(r"this\.item\.push\((\[.*\])\);", source)]
print("templates", len(templates))

by_map = collections.Counter(str(t[0]) for t in templates)
print("distinct maps", len(by_map))
for key, count in by_map.most_common():
    print(" ", count, key)

gold_counts, silver_counts = [], []
for t in templates:
    gold = sum(1 for block in t[1:] for z in block if z < 100)
    silver = sum(1 for block in t[1:] for z in block if z >= 100)
    gold_counts.append(gold)
    silver_counts.append(silver)
print("gold total", sum(gold_counts), "silver total", sum(silver_counts))
print("templates with no gold (group bonus impossible)", sum(1 for g in gold_counts if g == 0))
print("max gold", max(gold_counts), "max silver", max(silver_counts))


def grid(t):
    """Return list of (x, y, kind), x in coin columns from start, y downward row."""
    cells = []
    for block_index, block in enumerate(t[1:]):
        for z in block:
            kind = "silver" if z >= 100 else "gold"
            code = z - 100 if z >= 100 else z
            cells.append((block_index * 4 + code % 4, code // 4, kind))
    return cells


cols = 10
rows = (len(templates) + cols - 1) // cols
fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 1.5), facecolor="#101522")
for index, ax in enumerate(axes.flat):
    ax.set_facecolor("#101522")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if index >= len(templates):
        continue
    t = templates[index]
    for x, y, kind in grid(t):
        ax.scatter(x, -y, s=9, c="#ffd34d" if kind == "gold" else "#aab4c8", marker="o", linewidths=0)
    for block_index, block_type in enumerate(t[0]):
        colors = {1: "#ff5a5a", 2: "#3fbf6f", 3: "#58a6ff", 4: "#ffffff"}
        ax.plot([block_index * 4 - 0.5, block_index * 4 + 3.5], [-10, -10], color=colors.get(block_type, "#666"), lw=3)
    ax.set_title(f"#{index}", color="#8da0c0", fontsize=7, pad=1)
    ax.set_xlim(-1, 41)
    ax.set_ylim(-11, 1)
fig.tight_layout(pad=0.3)
fig.savefig(OUT / "struggling_coin_templates.png", dpi=110)
print("wrote", OUT / "struggling_coin_templates.png")
