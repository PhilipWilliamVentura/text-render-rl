"""Flow-GRPO on Sana with LoRA and an OCR reward (weeks 2-3).

  python scripts/train_grpo.py --config configs/main_4090.yaml
  python scripts/train_grpo.py --config configs/smoke_mac.yaml        # tiny run to test the loop

One iteration:
  1. rollouts   for P prompts, sample a group of G images each with the SDE sampler,
                recording every step and its log-probability
  2. reward     decode the images and score them with reader A (the training reward)
  3. advantages compare each image with the rest of its group
  4. update     replay the recorded steps, compute new log-probs, and take clipped policy
                gradient steps on the LoRA weights, with a KL penalty to the frozen base model
Every `eval_every` iterations: deterministic samples on held-out validation prompts, scored by
reader A and reader B. A gap that opens between them is the reward-hacking signal.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eval.data import DATA, load_jsonl  # noqa: E402
from eval.metrics import score  # noqa: E402
from eval.readers import get_reader  # noqa: E402
from rl.embeddings import EmbeddingStore  # noqa: E402
from rl.grpo import clipped_policy_loss, group_advantages, kl_penalty, zero_std_fraction  # noqa: E402
from rl.sana import add_lora, decode, initial_noise, latent_shape, load_pipeline, sample, step_logprob  # noqa: E402

DEFAULTS = dict(
    model="Efficient-Large-Model/Sana_600M_512px_diffusers",
    run_dir="runs/debug",
    resolution=512,
    lora_rank=32, lora_alpha=64,
    lr=3e-4, max_grad_norm=1.0,
    iters=300,
    prompts_per_iter=8, group_size=8,        # 64 images per iteration
    micro_batch=8,                           # images per forward pass; lower it if you run out of memory
    train_steps=10, eval_steps=40,           # denoising reduction
    timestep_fraction=0.99,                  # train on the first 99% of steps, like Flow-GRPO
    guidance=4.5, shift=3.0, noise_level=0.7,
    beta=0.04, clip_range=1e-4, adv_clip=5.0,
    updates_per_iter=2, global_std=True,
    grad_checkpointing=False,
    reward_reader="paddle", eval_readers=["paddle", "easyocr"],
    train_split="train_clean", max_words=None,  # max_words: train only on short targets first (a curriculum)
    eval_split="val", eval_prompts=64, eval_every=25, save_every=50,  # never eval on "test" here: it's scored once, at the end
    seed=0,
    resume_from=None, start_iter=0,  # continue a run: load lora_step{N} and set start_iter=N (optimizer restarts)
)


def load_config(path):
    cfg = dict(DEFAULTS)
    if path:
        cfg.update(yaml.safe_load(Path(path).read_text()) or {})
    return argparse.Namespace(**cfg)


@torch.no_grad()
def evaluate(pipe, policy, store, eval_recs, readers, cfg, device, shape, out_dir, it):
    rows = {rd.name: [] for rd in readers}
    first_images = []
    for b in range(0, len(eval_recs), cfg.micro_batch):
        batch = eval_recs[b : b + cfg.micro_batch]
        cond = store.batch([r["id"] for r in batch], device)
        x = initial_noise([int(r["id"].split("-")[1]) * 100 for r in batch], shape, device)
        imgs = decode(pipe, sample(policy, cond, x, cfg.eval_steps, cfg.shift, cfg.guidance))
        for r, img in zip(batch, imgs):
            for rd in readers:
                rows[rd.name].append(score(rd.read(img), r["target"]))
        first_images += imgs[: max(0, 8 - len(first_images))]
    grid = np.concatenate([np.array(i) for i in first_images], axis=1)
    Image.fromarray(grid).resize((grid.shape[1] // 2, grid.shape[0] // 2)).save(out_dir / f"eval_{it:05d}.jpg")
    return {f"eval/{n}/{m}": sum(r[m] for r in rs) / len(rs) for n, rs in rows.items() for m in ["reward", "contains"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    cfg = load_config(ap.parse_args().config)
    random.seed(cfg.seed + cfg.start_iter)  # a resumed run draws new prompts, not a replay of the first ones
    torch.manual_seed(cfg.seed + cfg.start_iter)
    out = ROOT / cfg.run_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / (f"config_from{cfg.start_iter}.json" if cfg.start_iter else "config.json")).write_text(json.dumps(vars(cfg), indent=2))
    log = (out / "log.jsonl").open("a")

    pipe = load_pipeline(cfg.model, text_encoder=False)
    device = pipe._execution_device
    if cfg.grad_checkpointing:
        pipe.transformer.enable_gradient_checkpointing()
    if cfg.resume_from:
        policy = add_lora(pipe.transformer, path=cfg.resume_from, trainable=True)
        print(f"resumed from {cfg.resume_from} at iteration {cfg.start_iter}")
    else:
        policy = add_lora(pipe.transformer, cfg.lora_rank, cfg.lora_alpha)
    params = [p for p in policy.parameters() if p.requires_grad]
    print(f"trainable LoRA parameters: {sum(p.numel() for p in params) / 1e6:.1f}M of {sum(p.numel() for p in policy.parameters()) / 1e6:.0f}M")
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=1e-4)
    use_scaler = device.type == "cuda" and next(p for p in policy.parameters() if not p.requires_grad).dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)  # fp16 on the 2060 needs loss scaling

    train_store = EmbeddingStore(cfg.train_split)
    eval_store = EmbeddingStore(cfg.eval_split)
    train_recs = [r for r in load_jsonl(DATA / f"{cfg.train_split}.jsonl")
                  if r["id"] in train_store and (cfg.max_words is None or r["n_words"] <= cfg.max_words)]
    eval_recs = [r for r in load_jsonl(DATA / f"{cfg.eval_split}.jsonl") if r["id"] in eval_store][: cfg.eval_prompts]
    print(f"{len(train_recs)} training prompts with cached embeddings, {len(eval_recs)} eval prompts")
    reward_reader = get_reader(cfg.reward_reader, gpu=device.type == "cuda", cached=False)
    eval_readers = [get_reader(n, gpu=device.type == "cuda") for n in cfg.eval_readers]
    shape = latent_shape(pipe, cfg.resolution)
    n_train_steps = max(1, int(cfg.train_steps * cfg.timestep_fraction))
    g = torch.Generator(device="cpu").manual_seed(cfg.seed + cfg.start_iter)

    for it in range(cfg.start_iter + 1, cfg.iters + 1):
        t0 = time.time()
        if it == cfg.start_iter + 1 or it % cfg.eval_every == 0:
            policy.eval()
            ev = evaluate(pipe, policy, eval_store, eval_recs, eval_readers, cfg, device, shape, out, it - 1)
            print(f"[eval @ {it - 1}] " + "  ".join(f"{k}={v:.3f}" for k, v in ev.items()))
            log.write(json.dumps({"iter": it - 1, **ev}) + "\n")
            log.flush()

        # 1. Rollouts.
        prompts = random.sample(train_recs, cfg.prompts_per_iter)
        samples = [(p, k) for p in prompts for k in range(cfg.group_size)]
        traj = {"xs": [], "nexts": [], "logps": []}
        rewards, group_ids, sig = [], [], None
        policy.eval()
        for b in range(0, len(samples), cfg.micro_batch):
            batch = samples[b : b + cfg.micro_batch]
            cond = train_store.batch([p["id"] for p, _ in batch], device)
            x = torch.randn((len(batch), *shape), generator=g).to(device)
            x_final, xs, nexts, logps, sig = sample(policy, cond, x, cfg.train_steps, cfg.shift, cfg.guidance, cfg.noise_level)
            # 2. Reward from reader A.
            for (p, _), img in zip(batch, decode(pipe, x_final)):
                rewards.append(score(reward_reader.read(img), p["target"])["reward"])
                group_ids.append(p["id"])
            traj["xs"].append(xs)
            traj["nexts"].append(nexts)
            traj["logps"].append(logps)
        xs, nexts, old_logps = (torch.cat(traj[k]) for k in ["xs", "nexts", "logps"])
        rollout_time = time.time() - t0

        # 3. Advantages.
        adv = group_advantages(group_ids, rewards, cfg.global_std).clamp(-cfg.adv_clip, cfg.adv_clip).to(device)

        # 4. Policy update.
        policy.train()
        stats = {"loss": 0.0, "kl": 0.0, "clip_frac": 0.0, "ratio_dev": 0.0}
        n_terms = 0
        order = torch.randperm(len(samples), generator=g)
        for chunk in order.chunk(cfg.updates_per_iter):
            opt.zero_grad(set_to_none=True)
            micro = chunk.split(cfg.micro_batch)
            for mb in micro:
                cond = train_store.batch([samples[i][0]["id"] for i in mb.tolist()], device)
                mb_d = mb.to(device)
                for j in range(n_train_steps):
                    logp, mean, std = step_logprob(policy, xs[mb_d, j], nexts[mb_d, j], sig, j, cond, cfg.guidance, cfg.noise_level)
                    loss, ratio, clip_frac = clipped_policy_loss(logp, old_logps[mb_d, j], adv[mb_d], cfg.clip_range)
                    kl = torch.zeros((), device=device)
                    if cfg.beta > 0:
                        with torch.no_grad(), policy.disable_adapter():
                            _, ref_mean, _ = step_logprob(policy, xs[mb_d, j], nexts[mb_d, j], sig, j, cond, cfg.guidance, cfg.noise_level)
                        kl = kl_penalty(mean, ref_mean, std.expand(len(mb), 1, 1, 1))
                    total = (loss + cfg.beta * kl) / (n_train_steps * len(micro))
                    scaler.scale(total).backward()
                    stats["loss"] += loss.item()
                    stats["kl"] += kl.item()
                    stats["clip_frac"] += clip_frac.item()
                    stats["ratio_dev"] += (ratio - 1).abs().mean().item()
                    n_terms += 1
            scaler.unscale_(opt)
            grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            scaler.step(opt)
            scaler.update()

        r = torch.tensor(rewards)
        entry = {
            "iter": it, "reward": r.mean().item(), "reward_std": r.std().item(),
            "zero_std_groups": zero_std_fraction(group_ids, rewards),
            **{k: v / n_terms for k, v in stats.items()}, "grad_norm": float(grad_norm),
            "rollout_s": rollout_time, "iter_s": time.time() - t0,
        }
        if device.type == "cuda":
            entry["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
        log.write(json.dumps(entry) + "\n")
        log.flush()
        print(f"it {it:4d}  reward {entry['reward']:.3f}±{entry['reward_std']:.3f}  kl {entry['kl']:.4f}  "
              f"clip {entry['clip_frac']:.2f}  flat groups {entry['zero_std_groups']:.2f}  {entry['iter_s']:.0f}s"
              + (f" (rollout {rollout_time:.0f}s)  mem {entry['peak_mem_gb']:.1f} GB" if "peak_mem_gb" in entry else ""))

        if it % cfg.save_every == 0 or it == cfg.iters:
            policy.save_pretrained(out / f"lora_step{it}")

    policy.eval()
    ev = evaluate(pipe, policy, eval_store, eval_recs, eval_readers, cfg, device, shape, out, cfg.iters)
    log.write(json.dumps({"iter": cfg.iters, **ev}) + "\n")
    print("[final eval] " + "  ".join(f"{k}={v:.3f}" for k, v in ev.items()))


if __name__ == "__main__":
    main()
