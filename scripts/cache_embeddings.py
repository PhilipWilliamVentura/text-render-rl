"""Run the text encoder once and save prompt embeddings (week 1 step 16, week 2 prep).

  python scripts/cache_embeddings.py --split test                 # all 1,018 eval prompts
  python scripts/cache_embeddings.py --split train_clean --limit 4000
Skips prompts already cached, so it can be stopped and resumed.
"""
import argparse
import random
import sys
from pathlib import Path

import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eval.data import DATA, load_jsonl  # noqa: E402
from rl.embeddings import EMB_DIR, compact  # noqa: E402
from rl.sana import DEFAULT_MODEL, encode, load_pipeline  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=None, help="random subset size (seeded)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--shard", type=int, default=256)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()

    recs = load_jsonl(DATA / f"{args.split}.jsonl")
    if args.limit:
        recs = random.Random(0).sample(recs, min(args.limit, len(recs)))
    out = EMB_DIR / args.split
    out.mkdir(parents=True, exist_ok=True)
    done = set()
    for shard in out.glob("shard_*.pt"):
        done.update(torch.load(shard)["ids"])
    todo = [r for r in recs if r["id"] not in done]
    print(f"{args.split}: {len(recs)} prompts, {len(done)} already cached, {len(todo)} to encode")
    if not todo and (EMB_DIR / "negative.pt").exists():
        return

    pipe = load_pipeline(args.model)
    pipe.transformer.to("cpu")  # only the text encoder is needed here
    _, _, neg, neg_mask = encode(pipe, [""])
    torch.save({"embeds": compact(neg, neg_mask)[0]}, EMB_DIR / "negative.pt")

    n_shard = len(list(out.glob("shard_*.pt")))
    for start in tqdm(range(0, len(todo), args.shard), desc="shards"):
        chunk = todo[start : start + args.shard]
        ids, embs = [], []
        for b in range(0, len(chunk), args.batch):
            batch = chunk[b : b + args.batch]
            e, m, _, _ = encode(pipe, [r["prompt"] for r in batch])
            ids += [r["id"] for r in batch]
            embs += compact(e, m)
        torch.save({"ids": ids, "embeds": embs}, out / f"shard_{n_shard:04d}.pt")
        n_shard += 1
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
