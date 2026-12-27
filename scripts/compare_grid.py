"""Side-by-side grid of the first N test prompts, before vs after (not cherry-picked).

  python scripts/compare_grid.py sana_base_gpu grpo_best --n 12
"""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("before")
ap.add_argument("after")
ap.add_argument("--n", type=int, default=12)
ap.add_argument("--cols", type=int, default=6)
ap.add_argument("--out", default="results/before_after.jpg")
args = ap.parse_args()

scores = {run: {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "results/eval" / run / "scores.jsonl").read_text().splitlines()}
          for run in (args.before, args.after)}
ids = sorted(scores[args.after])[: args.n]
S, CAP = 256, 34
font = ImageFont.load_default(size=13)
rows = (len(ids) + args.cols - 1) // args.cols
grid = Image.new("RGB", (args.cols * S, rows * 2 * (S + CAP)), "white")
d = ImageDraw.Draw(grid)
for i, pid in enumerate(ids):
    x, y0 = (i % args.cols) * S, (i // args.cols) * 2 * (S + CAP)
    for j, run in enumerate((args.before, args.after)):
        y = y0 + j * (S + CAP)
        grid.paste(Image.open(ROOT / "results/gen" / run / f"{pid}_s0.png").convert("RGB").resize((S, S)), (x, y + CAP))
        s = scores[run][pid]
        d.text((x + 4, y + 2), ("before: " if j == 0 else "after: ") + s["target"][:28], fill="black", font=font)
        d.text((x + 4, y + 17), f"PaddleOCR {s['paddle']['reward']:.2f}  EasyOCR {s['easyocr']['reward']:.2f}", fill="#555", font=font)
grid.save(ROOT / args.out, quality=85)
print(ROOT / args.out)
