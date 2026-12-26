import math

import torch

from rl.grpo import clipped_policy_loss, group_advantages, kl_penalty, zero_std_fraction
from rl.sde import ode_step, sde_step, sigma_schedule


def test_sigma_schedule_endpoints_and_shift():
    s = sigma_schedule(10, shift=3.0)
    assert len(s) == 11 and s[0] == 1 and s[-1] == 0
    assert (s[:-1] > s[1:]).all()
    # shift > 1 keeps sigma higher (noisier) for longer
    assert sigma_schedule(10, 3.0)[5] > sigma_schedule(10, 1.0)[5]


def test_sde_with_no_noise_is_the_ode():
    x, v = torch.randn(4, 3, 2, 2), torch.randn(4, 3, 2, 2)
    sig, nxt = torch.tensor(0.6), torch.tensor(0.5)
    mean = sde_step(x, v, sig, nxt, sigma_max=0.9, noise_level=1e-8)[2]
    assert torch.allclose(mean, ode_step(x, v, sig, nxt), atol=1e-5)


def test_sde_log_prob_matches_a_gaussian():
    torch.manual_seed(0)
    x, v = torch.randn(3, 5), torch.randn(3, 5)
    sig, nxt = torch.tensor(0.7), torch.tensor(0.6)
    prev, logp, mean, std = sde_step(x, v, sig, nxt, sigma_max=0.9, noise_level=0.7)
    scale = std * math.sqrt(0.1)
    expected = torch.distributions.Normal(mean, scale).log_prob(prev).mean(dim=1)
    assert torch.allclose(logp, expected, atol=1e-5)


def test_scoring_a_given_step_does_not_resample_it():
    x, v, prev = torch.randn(2, 4), torch.randn(2, 4), torch.randn(2, 4)
    out = sde_step(x, v, torch.tensor(0.5), torch.tensor(0.4), 0.9, prev=prev)[0]
    assert torch.equal(out, prev)


def test_advantages_are_relative_to_each_group():
    adv = group_advantages(["a", "a", "b", "b"], [0.0, 1.0, 10.0, 11.0], global_std=False)
    # Group b scored far higher overall, but inside each group the better one gets +1.
    assert torch.allclose(adv, torch.tensor([-1.0, 1.0, -1.0, 1.0]), atol=1e-3)


def test_flat_group_gets_zero_advantage():
    adv = group_advantages(["a", "a", "b", "b"], [0.5, 0.5, 0.0, 1.0])
    assert adv[0] == 0 and adv[1] == 0
    assert zero_std_fraction(["a", "a", "b", "b"], [0.5, 0.5, 0.0, 1.0]) == 0.5


def test_policy_loss_pushes_good_samples_up():
    logp = torch.zeros(2, requires_grad=True)
    loss, ratio, _ = clipped_policy_loss(logp, torch.zeros(2), torch.tensor([1.0, -1.0]), clip_range=0.2)
    loss.backward()
    # Gradient descent moves logp opposite to the gradient: up for the good sample, down for the bad.
    assert logp.grad[0] < 0 and logp.grad[1] > 0
    assert torch.allclose(ratio, torch.ones(2))


def test_clipping_stops_the_gradient_past_the_trust_region():
    logp = torch.tensor([0.5], requires_grad=True)  # ratio = e^0.5 = 1.65, far past 1 + 0.2
    loss, _, clip_frac = clipped_policy_loss(logp, torch.zeros(1), torch.tensor([1.0]), clip_range=0.2)
    loss.backward()
    assert logp.grad.item() == 0 and clip_frac.item() == 1.0


def test_kl_is_zero_for_identical_models():
    m = torch.randn(3, 4, 2, 2)
    assert kl_penalty(m, m.clone(), torch.full((3, 1, 1, 1), 0.5)).item() == 0
    assert kl_penalty(m, m + 0.1, torch.full((3, 1, 1, 1), 0.5)).item() > 0
