"""The GRPO pieces: group-relative advantages, the clipped policy loss and the KL penalty.

Formulas follow DeepSeekMath (group advantages) and Flow-GRPO's train_sd3.py (loss).
"""
from collections import defaultdict

import torch


def group_advantages(group_ids, rewards, global_std=True, eps=1e-4):
    """A_i = (r_i - mean of r in i's group) / std.

    group_ids: one id per sample; samples with the same prompt share an id.
    global_std: divide by the std of the whole batch (Flow-GRPO's setting for OCR) instead
    of each group's own std. Per-group std blows up tiny differences in a group where
    every image scored almost the same.
    """
    rewards = torch.as_tensor(rewards, dtype=torch.float64)
    groups = defaultdict(list)
    for i, g in enumerate(group_ids):
        groups[g].append(i)
    adv = torch.zeros_like(rewards)
    batch_std = rewards.std(unbiased=False) + eps
    for idx in groups.values():
        r = rewards[idx]
        std = batch_std if global_std else r.std(unbiased=False) + eps
        adv[idx] = (r - r.mean()) / std
    return adv.float()


def zero_std_fraction(group_ids, rewards, tol=1e-6):
    """Share of groups where every sample got the same reward. Those groups teach nothing."""
    rewards = torch.as_tensor(rewards, dtype=torch.float64)
    groups = defaultdict(list)
    for i, g in enumerate(group_ids):
        groups[g].append(rewards[i].item())
    flat = sum(1 for r in groups.values() if max(r) - min(r) < tol)
    return flat / max(len(groups), 1)


def clipped_policy_loss(log_prob, old_log_prob, advantages, clip_range):
    """PPO-style loss. Returns (loss, ratio, clip_fraction).

    ratio = pi_new(step) / pi_old(step). Multiplying by -advantage makes good samples more
    likely and bad ones less likely; the clip stops one update from moving any step's
    probability by more than clip_range.
    """
    ratio = torch.exp(log_prob - old_log_prob)
    unclipped = -advantages * ratio
    clipped = -advantages * torch.clamp(ratio, 1 - clip_range, 1 + clip_range)
    loss = torch.maximum(unclipped, clipped).mean()
    clip_frac = ((ratio - 1).abs() > clip_range).float().mean()
    return loss, ratio, clip_frac


def kl_penalty(mean, ref_mean, std):
    """KL between the policy's and the frozen reference model's step distributions.

    Both are Gaussians with the same std, so KL = ||mean - ref_mean||^2 / (2 std^2).
    Averaged over dims like the log-probs.
    """
    dims = tuple(range(1, mean.ndim))
    if std.ndim:
        std = std.reshape(std.shape[0], *([1] * (mean.ndim - 1)))
    kl = ((mean - ref_mean) ** 2).mean(dim=dims, keepdim=True) / (2 * std**2)
    return kl.mean()
