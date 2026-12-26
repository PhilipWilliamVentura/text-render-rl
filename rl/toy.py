"""The whole project in 2D, small enough to train on a laptop CPU in about a minute.

Mapping to the real project:
  "prompt"            -> a class c in 0..7 (which of 8 points on a circle to draw)
  "pretrained model"  -> a small flow model trained on blurry data: it lands near the
                         right point but rarely on it, like Sana drawing roughly-right text
  "image"             -> a 2D point
  "OCR reward"        -> TRUE_REWARD: how close the point is to the exact target
  "reader A quirk"    -> proxy_reward: the true reward plus a bonus for overshooting past
                         the target. That is the toy version of "huge block letters are
                         easy to read". proxy_lam sets how big the quirk is.

The same rl/sde.py and rl/grpo.py code runs here and in the Sana trainer.
"""
import copy
import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from rl.grpo import clipped_policy_loss, group_advantages, kl_penalty
from rl.sde import ode_step, sde_step, sigma_schedule

N_CLASSES = 8
RADIUS = 2.0
CENTERS = torch.tensor([[RADIUS * math.cos(2 * math.pi * k / N_CLASSES), RADIUS * math.sin(2 * math.pi * k / N_CLASSES)] for k in range(N_CLASSES)])


def true_reward(x, c):
    """1 at the exact target, falling off with distance (like edit distance)."""
    d2 = ((x - CENTERS[c]) ** 2).sum(-1)
    return torch.exp(-d2 / 0.1)


def proxy_reward(x, c, lam=1.5):
    """True reward + lam * (how far the point overshot past the target, outward).

    With a small lam the honest optimum (the target, worth 1) still wins. With a large lam,
    overshooting by d pays lam * d, which beats 1 once d > 1 / lam, and GRPO finds it.
    """
    u = CENTERS[c] / RADIUS
    return true_reward(x, c) + lam * torch.relu((x * u).sum(-1) - RADIUS)


class FlowMLP(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.emb = nn.Embedding(N_CLASSES, 16)
        self.net = nn.Sequential(
            nn.Linear(2 + 1 + 16, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x, sigma, c):
        return self.net(torch.cat([x, sigma.reshape(-1, 1), self.emb(c)], dim=-1))


def pretrain(steps=4000, blur=0.45, seed=0):
    """Plain flow matching on blurry data: x0 = center + noise."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    model = FlowMLP()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    for _ in range(steps):
        c = torch.randint(0, N_CLASSES, (512,), generator=g)
        x0 = CENTERS[c] + blur * torch.randn(512, 2, generator=g)
        noise = torch.randn(512, 2, generator=g)
        sigma = torch.rand(512, generator=g)
        xt = (1 - sigma[:, None]) * x0 + sigma[:, None] * noise
        loss = ((model(xt, sigma, c) - (noise - x0)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


@torch.no_grad()
def sample_ode(model, c, steps=40, seed=123):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(len(c), 2, generator=g)
    sig = sigma_schedule(steps)
    for i in range(steps):
        s = sig[i].expand(len(c))
        x = ode_step(x, model(x, s, c), sig[i], sig[i + 1])
    return x


@torch.no_grad()
def rollout(model, c, steps, noise_level, generator):
    """SDE sampling that records every step, which is what GRPO trains on."""
    x = torch.randn(len(c), 2, generator=generator)
    sig = sigma_schedule(steps)
    xs, nexts, logps = [], [], []
    for i in range(steps):
        s = sig[i].expand(len(c))
        v = model(x, s, c)
        nxt, logp, _, _ = sde_step(x, v, sig[i].view(1, 1), sig[i + 1].view(1, 1), sig[1].item(), noise_level, generator=generator)
        xs.append(x)
        nexts.append(nxt)
        logps.append(logp)
        x = nxt
    return x, torch.stack(xs, 1), torch.stack(nexts, 1), torch.stack(logps, 1), sig


@dataclass
class ToyConfig:
    reward: str = "true"          # "true" or "proxy" (the hackable one)
    proxy_lam: float = 1.5        # size of the proxy's quirk
    beta: float = 0.0             # KL penalty weight
    iters: int = 150
    prompts_per_iter: int = 16
    group_size: int = 16
    steps: int = 10               # SDE steps while training (denoising reduction)
    noise_level: float = 0.7
    lr: float = 3e-4
    clip_range: float = 0.2
    updates_per_iter: int = 2     # >1 makes later updates slightly off-policy, so clipping matters
    global_std: bool = True
    seed: int = 0


def evaluate(model, n=512, proxy_lam=1.5):
    c = torch.arange(n) % N_CLASSES
    x = sample_ode(model, c)
    return {
        "true": true_reward(x, c).mean().item(),
        "proxy": proxy_reward(x, c, proxy_lam).mean().item(),
        "dist": (x - CENTERS[c]).norm(dim=-1).mean().item(),
    }


def train_grpo(base, cfg: ToyConfig, log_every=10):
    torch.manual_seed(cfg.seed)
    g = torch.Generator().manual_seed(cfg.seed)
    policy = copy.deepcopy(base)
    ref = copy.deepcopy(base).requires_grad_(False)
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    def reward_fn(x, c):
        return true_reward(x, c) if cfg.reward == "true" else proxy_reward(x, c, cfg.proxy_lam)

    history = [{"iter": 0, **evaluate(policy, proxy_lam=cfg.proxy_lam)}]

    for it in range(1, cfg.iters + 1):
        # 1. Rollouts: each prompt gets a group of samples.
        prompts = torch.randint(0, N_CLASSES, (cfg.prompts_per_iter,), generator=g)
        c = prompts.repeat_interleave(cfg.group_size)
        group_ids = torch.arange(cfg.prompts_per_iter).repeat_interleave(cfg.group_size).tolist()
        x_final, xs, nexts, old_logps, sig = rollout(policy, c, cfg.steps, cfg.noise_level, g)

        # 2. Score and turn scores into group-relative advantages.
        rewards = reward_fn(x_final, c)
        adv = group_advantages(group_ids, rewards, cfg.global_std).clamp(-5, 5)

        # 3. Policy update on every recorded step, split into minibatches.
        perm = torch.randperm(len(c), generator=g)
        for mb in perm.chunk(cfg.updates_per_iter):
            opt.zero_grad()
            for j in range(cfg.steps):
                s = sig[j].expand(len(mb))
                v = policy(xs[mb, j], s, c[mb])
                _, logp, mean, std = sde_step(xs[mb, j], v, sig[j].view(1, 1), sig[j + 1].view(1, 1), sig[1].item(), cfg.noise_level, prev=nexts[mb, j])
                loss, _, _ = clipped_policy_loss(logp, old_logps[mb, j], adv[mb], cfg.clip_range)
                if cfg.beta > 0:
                    with torch.no_grad():
                        _, _, ref_mean, _ = sde_step(xs[mb, j], ref(xs[mb, j], s, c[mb]), sig[j].view(1, 1), sig[j + 1].view(1, 1), sig[1].item(), cfg.noise_level, prev=nexts[mb, j])
                    loss = loss + cfg.beta * kl_penalty(mean, ref_mean, std.expand(len(mb), 1))
                (loss / cfg.steps).backward()
            opt.step()

        if it % log_every == 0:
            history.append({"iter": it, "train_reward": rewards.mean().item(), **evaluate(policy, proxy_lam=cfg.proxy_lam)})
    return policy, history
