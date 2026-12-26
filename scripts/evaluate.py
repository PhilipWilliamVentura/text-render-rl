"""Score a folder of generated images with both readers (week 1 steps 20-22).

  python scripts/evaluate.py --run sana_base
  python scripts/evaluate.py --run sana_base --readers easyocr      # if PaddleOCR isn't installed
Writes results/eval/<run>/scores.jsonl (one row per image) and summary.md / summary.json
broken down by length bucket and by whether the target text appears in training.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eval.data import BUCKETS, DATA, length_bucket, load_jsonl  # noqa: E402
from eval.metrics import score  # noqa: E402
from eval.readers import get_reader  # noqa: E402

METRICS = ["reward", "contains", "exact", "char_acc"]


def summarize(rows, readers):
    groups = defaultdict(list)
    for r in rows:
        groups["all"].append(r)
        groups[f"words {r['bucket']}"].append(r)
        groups["unseen targets" if r["unseen"] else "seen targets"].append(r)
    order = ["all"] + [f"words {b}" for b in BUCKETS] + ["seen targets", "unseen targets"]
    out = {}
    for g in order:
        if g not in groups:
            continue
        rs = groups[g]
        out[g] = {"n": len(rs)}
        for rd in readers:
            for m in METRICS:
                out[g][f"{rd}/{m}"] = sum(r[rd][m] for r in rs) / len(rs)
        if "quality" in rs[0]:
            out[g]["quality"] = sum(r["quality"] for r in rs) / len(rs)
    return out


def to_markdown(summary, readers, run):
    cols = [f"{rd}/{m}" for rd in readers for m in ["reward", "contains", "exact"]]
    has_q = any("quality" in v for v in summary.values())
    head = ["group", "n"] + cols + (["quality"] if has_q else [])
    lines = [f"# {run}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for g, v in summary.items():
        cells = [g, str(v["n"])] + [f"{v[c]:.3f}" for c in cols] + ([f"{v['quality']:.3f}"] if has_q else [])
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--readers", default="paddle,easyocr")
    ap.add_argument("--quality", action="store_true", help="also compute PickScore (downloads ~4 GB)")
    ap.add_argument("--gpu", action="store_true")
    args = ap.parse_args()

    gen = ROOT / "results" / "gen" / args.run
    meta = {(m["id"], m["seed"]): m for m in load_jsonl(gen / "meta.jsonl")}.values()
    unseen = {r["id"] for r in load_jsonl(DATA / "test_unseen.jsonl")}
    readers = [get_reader(n, gpu=args.gpu) for n in args.readers.split(",")]
    scorer = None
    if args.quality:
        from eval.quality import PickScore

        scorer = PickScore()
    prompts = {r["id"]: r["prompt"] for r in load_jsonl(DATA / "test.jsonl")}

    rows = []
    for m in tqdm(list(meta)):
        img = Image.open(gen / m["path"]).convert("RGB")
        row = {"id": m["id"], "seed": m["seed"], "target": m["target"], "bucket": length_bucket(m["n_words"]), "unseen": m["id"] in unseen}
        for rd in readers:
            text = rd.read(img)
            row[rd.name] = {"read": text, **score(text, m["target"])}
        if scorer:
            row["quality"] = scorer.score(img, prompts.get(m["id"], m["target"]))
        rows.append(row)

    out = ROOT / "results" / "eval" / args.run
    out.mkdir(parents=True, exist_ok=True)
    with (out / "scores.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    names = [rd.name for rd in readers]
    summary = summarize(rows, names)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    md = to_markdown(summary, names, args.run)
    (out / "summary.md").write_text(md)
    print(md)
    if len(names) == 2:
        a, b = names
        agree = sum((r[a]["contains"] == r[b]["contains"]) for r in rows) / len(rows)
        print(f"readers agree on 'target found' for {agree:.1%} of images")


if __name__ == "__main__":
    main()
