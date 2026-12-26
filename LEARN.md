# Learning RL with this repo

Read this top to bottom with the code open. Each section names the file and function
where the idea lives. Start with the toy (`python scripts/toy_grpo.py`, about 20 seconds),
because it runs the exact same RL code as the Sana trainer, on 2D points instead of images.

## 1. The setup: what is the "policy", "action" and "reward"?

| RL word | In this project | In the toy |
|---|---|---|
| policy | Sana + LoRA adapters | a small MLP flow model |
| state | the noisy latent at step j, plus the prompt | a 2D point at step j, plus the class |
| action | the next, slightly less noisy latent | the next 2D point |
| episode | 10 denoising steps from noise to image | 10 steps from noise to a point |
| reward | OCR reward on the final image, once, at the end | distance to the target point |

The reward only arrives at the end, but every step gets credit for it. That's why GRPO
replays all 10 steps during the update (`scripts/train_grpo.py`, the `for j in range(n_train_steps)` loop).

## 2. Why a flow model needs a trick to be a policy  (`rl/sde.py`)

Policy gradients need `log pi(action | state)`: how likely the model was to take the step
it took. A normal flow sampler is an ODE, `x_next = x + v * dt`. It's deterministic, so
every step has probability 1 and nothing can be "made more likely".

Flow-GRPO swaps in an SDE: same average direction, plus Gaussian noise. Now each step
is a sample from `N(mean, scale^2)`, with a log-probability you can write down
(`sde_step`). The extra drift term in `mean` is chosen so the images still come from the
same distribution as before. `tests/test_rl.py::test_sde_with_no_noise_is_the_ode` checks
that with zero noise you get the plain ODE back. `test_sde_log_prob_matches_a_gaussian`
checks the log-prob against PyTorch's own Normal distribution.

`noise_level` (0.7) controls exploration. More noise means more varied images per prompt
(more to learn from), but images that look less like the model's normal output.

## 3. Group-relative advantages  (`rl/grpo.py::group_advantages`)

Each prompt gets a group of G images. Advantage = reward minus the group's mean, divided
by a std. Two things this buys you:

- **No critic network.** PPO normally trains a second network to predict "how good is
  this state". GRPO uses the group mean as that baseline. For a 600M model, skipping a
  second big network is a big saving.
- **Fair across prompts.** "Happy 30th Jake" might be easy (rewards around 0.8) and
  "Midnight Premiere Sold Out" hard (around 0.1). Comparing each image only with its own
  group means both prompts give useful signal.

**Flat groups** (`zero_std_fraction`): if all G images score the same, every advantage
is 0 and that prompt teaches nothing. Our Mac smoke test hit this on iteration 1: Sana
scored 0 on everything. If many groups are flat, use bigger groups, or train on short
targets first (`max_words: 2` in the config).

## 4. The clipped loss  (`rl/grpo.py::clipped_policy_loss`)

`ratio = exp(new_logp - old_logp)` measures how much the update changed a step's
probability. The loss `-advantage * ratio` pushes good samples up and bad ones down.
Clipping the ratio to `[1 - clip, 1 + clip]` stops the gradient once a step has moved far
enough. That keeps one lucky batch from wrecking the model.
`test_clipping_stops_the_gradient_past_the_trust_region` shows the gradient going to
exactly 0.

Why does the ratio ever differ from 1? We split each batch into `updates_per_iter = 2`
chunks. The second chunk is scored by weights the first chunk already changed. Flow-GRPO
uses a tiny `clip_range` of 1e-4, because its log-probs are averaged over ~8,000 latent
values, so tiny changes in the mean still move the ratio.

## 5. The KL penalty  (`rl/grpo.py::kl_penalty`)

`beta * KL(policy || base model)` adds a cost for drifting away from the original Sana.
Both step distributions are Gaussians with the same std, so the KL is just the squared
distance between their means. The reference model costs no extra memory:
`policy.disable_adapter()` turns the LoRA off for one forward pass, which gives the
original weights.

## 6. Reward hacking, in 2D  (`rl/toy.py`, `results/toy/`)

The toy has two rewards:
- `true_reward`: be at the exact target. Stands in for "a person can read the right text".
- `proxy_reward`: the true reward **plus a bonus for overshooting outward**. Stands in for
  reader A's quirk, where huge block letters are easy to read.

What the four runs show (`results/toy/curves.png`, `samples.png`):
1. **True reward:** the blurry clouds collapse onto the targets (reward 0.21 → 0.98).
2. **Proxy with a mild quirk:** the same good result. A flawed reward is fine if the
   honest optimum still wins.
3. **Proxy with a strong quirk:** the model shoots out to ~55 units away. The proxy reward
   goes up about 170×, the true reward goes to 0. This is reward hacking: the number you
   optimize goes up while the thing you care about collapses.
4. **Strong quirk + KL:** the KL keeps samples near the original model, but they still
   overshoot (true reward still 0). **KL limits the damage but can't fix a broken reward.**
   You have to *detect* the hack with a reader the model never trained on, then fix the
   reward itself.

That's the exact plan for week 4: reader A (PaddleOCR) trains, reader B (EasyOCR) watches.
If A's score climbs while B's flattens, you're in run 3.

## 7. The tricks that keep it cheap

- **LoRA** (`rl/sana.py::add_lora`): 16.5M trainable parameters out of 608M. Adam state
  for 16.5M parameters is small.
- **Cached text embeddings** (`rl/embeddings.py`): the 5 GB Gemma encoder runs once, never
  during training.
- **Denoising reduction:** train with 10 steps, evaluate with 40.
- **512px:** Sana's latent is 32×16×16 at 512px, only 8,192 numbers per image.

## Exercises (do these in the toy first)

1. Set `noise_level=0.1` in `ToyConfig`. What happens to learning speed, and why?
2. Set `group_size=2`. Then 32. How does the true-reward curve change?
3. Set `global_std=False`. When does per-group std behave badly? (Hint: a group where
   all rewards are nearly equal.)
4. Find the smallest `proxy_lam` between 0.5 and 1.5 that gets hacked. Why is there a
   sharp threshold? (Compare the bonus for overshooting with the reward of 1 at the target.)
5. Try `beta` in {0.5, 2, 8} on the strong quirk. Plot true reward against how far the
   model drifted. That's the KL trade-off curve.
