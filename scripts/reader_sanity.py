"""Test the readers before trusting them as a reward (week 1, step 15).

Draws known text with PIL at several sizes and checks what each reader gets back. Clean,
large text should score close to 1.0; if it doesn't, the reward is broken, not the model.
"""
import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eval.data import DATA, load_jsonl  # noqa: E402
from eval.metrics import score  # noqa: E402
from eval.readers import get_reader  # noqa: E402

FONTS = ["/System/Library/Fonts/Supplemental/Arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf"]


def font(size):
    for f in FONTS:
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default(size)


def render(text, size, blur=0.0):
    img = Image.new("RGB", (512, 512), (235, 225, 205))
    d = ImageDraw.Draw(img)
    f = font(size)
    w = d.textlength(text, font=f)
    d.text(((512 - w) / 2, 256 - size / 2), text, fill=(30, 30, 30), font=f)
    return img.filter(ImageFilter.GaussianBlur(blur)) if blur else img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--readers", default="easyocr,paddle")
    ap.add_argument("--n", type=int, default=40, help="test targets to draw")
    ap.add_argument("--gpu", action="store_true")
    args = ap.parse_args()

    targets = [r["target"] for r in load_jsonl(DATA / "test.jsonl")[: args.n]]
    settings = [(48, 0), (32, 0), (20, 0), (14, 0), (32, 2.0)]
    for name in args.readers.split(","):
        try:
            reader = get_reader(name, gpu=args.gpu, cached=False)
        except ImportError as e:
            print(f"{name}: not installed ({e.name}); skipping")
            continue
        print(f"\n{name}")
        for size, blur in settings:
            rows = [score(reader.read(render(t, size, blur)), t) for t in targets]
            mean = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
            label = f"{size}px" + (f" blur {blur}" if blur else "")
            print(f"  {label:<14} reward {mean['reward']:.3f}  contains {mean['contains']:.2f}  exact {mean['exact']:.2f}")


if __name__ == "__main__":
    main()
