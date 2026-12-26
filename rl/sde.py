"""Turning a deterministic flow sampler into a stochastic policy.

Convention (same as diffusers / Flow-GRPO): sigma = 1 is pure noise, sigma = 0 is a clean
image, x_sigma = (1 - sigma) * x0 + sigma * noise, and the model predicts the velocity
v = noise - x0. Sampling walks sigma from 1 down to 0.

ODE step (deterministic):  x_next = x + v * dt,             dt = sigma_next - sigma < 0
SDE step (Flow-GRPO):      x_next ~ N(mean, (std * sqrt(-dt))^2)
  mean = x * (1 + std^2 / (2 sigma) * dt) + v * (1 + std^2 * (1 - sigma) / (2 sigma)) * dt
  std  = noise_level * sqrt(sigma / (1 - sigma))
The extra drift term is chosen so every step keeps the same marginal distribution as the
ODE; the noise is what lets RL explore and gives each step a Gaussian log-probability.
"""
import math

import torch


def sigma_schedule(num_steps: int, shift: float = 1.0, device=None) -> torch.Tensor:
    """num_steps + 1 sigmas from 1 to 0, with the "time shift" flow models use.

    shift > 1 spends more steps at high noise, where the layout (and the text) is decided.
    Sana uses shift = 3.
    """
    s = torch.linspace(1.0, 0.0, num_steps + 1, dtype=torch.float64)  # float64 on CPU (MPS has none)
    s = shift * s / (1 + (shift - 1) * s)
    return s.float().to(device)


def ode_step(x, v, sigma, sigma_next):
    return x + v * (sigma_next - sigma)


def sde_step(x, v, sigma, sigma_next, sigma_max, noise_level=0.7, prev=None, generator=None):
    """One stochastic step. Returns (x_next, log_prob, mean, std).

    If `prev` is given, it is used as x_next and we only score it: this is how training
    recomputes the probability of a step that was sampled earlier.
    sigma, sigma_next: tensors broadcastable to x (one value per sample).
    sigma_max: the first sigma below 1, used to avoid dividing by zero at sigma = 1.
    log_prob is averaged (not summed) over all non-batch dims, as in Flow-GRPO.
    """
    x, v = x.float(), v.float()
    dt = sigma_next - sigma
    safe = torch.where(sigma == 1, torch.full_like(sigma, sigma_max), sigma)
    std = torch.sqrt(sigma / (1 - safe)) * noise_level
    mean = x * (1 + std**2 / (2 * sigma) * dt) + v * (1 + std**2 * (1 - sigma) / (2 * sigma)) * dt
    scale = std * torch.sqrt(-dt)
    if prev is None:
        noise = torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype)
        prev = mean + scale * noise
    prev = prev.float()
    log_prob = -((prev.detach() - mean) ** 2) / (2 * scale**2) - torch.log(scale) - math.log(math.sqrt(2 * math.pi))
    log_prob = log_prob.mean(dim=tuple(range(1, log_prob.ndim)))
    return prev, log_prob, mean, std
