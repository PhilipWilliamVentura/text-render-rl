"""Generate evaluation images with the deterministic ODE sampler (week 1 steps 16-19).

  python scripts/generate.py --run sana_base --split test
  python scripts/generate.py --run grpo_step300 --lora runs/main/lora_step300
Same seeds for every run, so "before" and "after" images start from the same noise.
Skips images that already exist, so it can be resumed after a crash.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eval.data import DATA, load_jsonl  # noqa: E402
from rl.embeddings import EmbeddingStore  # noqa: E402
from rl.sana import DEFAULT_MODEL, add_lora, decode, initial_noise, latent_shape, load_pipeline, sample  # noqa: E402


def seed_for(pid, k):
    return int(pid.split("-")[1]) * 100 + k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="output folder name under results/gen/")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=None, help="first N prompts only")
    ap.add_argument("--seeds", type=int, default=1, help="images per prompt")
    ap.add_argument("--lora", default=None, help="path to a saved LoRA adapter")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--guidance", type=float, default=4.5)
    ap.add_argument("--shift", type=float, default=3.0)
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()

    out = ROOT / "results" / "gen" / args.run
    out.mkdir(parents=True, exist_ok=True)
    store = EmbeddingStore(args.split)
    recs = [r for r in load_jsonl(DATA / f"{args.split}.jsonl") if r["id"] in store]
    missing = len(load_jsonl(DATA / f"{args.split}.jsonl")) - len(recs)
    if missing:
        print(f"note: {missing} prompts have no cached embedding and are skipped")
    recs = recs[: args.limit]
    jobs = [(r, k) for r in recs for k in range(args.seeds) if not (out / f"{r['id']}_s{k}.png").exists()]
    print(f"{len(recs) * args.seeds} images, {len(jobs)} to make")
    if not jobs:
        return

    pipe = load_pipeline(args.model, text_encoder=False)
    transformer = add_lora(pipe.transformer, path=args.lora, trainable=False) if args.lora else pipe.transformer
    device = pipe._execution_device
    shape = latent_shape(pipe, args.resolution)
    meta = (out / "meta.jsonl").open("a")
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))

    t0 = time.time()
    for b in tqdm(range(0, len(jobs), args.batch)):
        batch = jobs[b : b + args.batch]
        cond = store.batch([r["id"] for r, _ in batch], device)
        x = initial_noise([seed_for(r["id"], k) for r, k in batch], shape, device)
        latents = sample(transformer, cond, x, args.steps, args.shift, args.guidance)
        for (r, k), img in zip(batch, decode(pipe, latents)):
            path = out / f"{r['id']}_s{k}.png"
            img.save(path)
            meta.write(json.dumps({"id": r["id"], "seed": k, "path": path.name, "target": r["target"], "n_words": r["n_words"]}) + "\n")
        meta.flush()
        if b == 0:
            per = (time.time() - t0) / len(batch)
            print(f"~{per:.1f} s per image, about {per * len(jobs) / 60:.0f} min for all {len(jobs)}")


if __name__ == "__main__":
    main()
