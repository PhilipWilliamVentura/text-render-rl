"""Run the 2D toy: honest training, reward hacking, and reward hacking with a KL penalty.

Takes about a minute on a laptop CPU. Writes results/toy/curves.png and samples.png.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rl.toy import CENTERS, N_CLASSES, ToyConfig, pretrain, sample_ode, train_grpo  # noqa: E402

OUT = ROOT / "results" / "toy"
OUT.mkdir(parents=True, exist_ok=True)

print("pretraining the blurry base model...")
base = pretrain()

runs = {
    "TRUE reward": ToyConfig(reward="true"),
    "proxy, mild quirk": ToyConfig(reward="proxy", proxy_lam=0.5),
    "proxy, strong quirk": ToyConfig(reward="proxy", proxy_lam=1.5),
    "strong quirk + KL 2.0": ToyConfig(reward="proxy", proxy_lam=1.5, beta=2.0),
}
results, models = {}, {}
for name, cfg in runs.items():
    print(f"GRPO: {name}")
    models[name], results[name] = train_grpo(base, cfg)
    last = results[name][-1]
    print(f"   true reward {results[name][0]['true']:.3f} -> {last['true']:.3f}   "
          f"proxy {results[name][0]['proxy']:.3f} -> {last['proxy']:.3f}   "
          f"distance to target {results[name][0]['dist']:.3f} -> {last['dist']:.3f}")

(OUT / "history.json").write_text(json.dumps(results, indent=2))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for name, hist in results.items():
    it = [h["iter"] for h in hist]
    axes[0].plot(it, [h["true"] for h in hist], label=name)
    if runs[name].reward == "proxy":
        axes[1].plot(it, [h["proxy"] for h in hist], label=name)
axes[0].set(title="TRUE reward (what we want, like a held-out reader B)", xlabel="GRPO iteration")
axes[1].set(title="PROXY reward the model trained on (log scale)", xlabel="GRPO iteration", yscale="log")
for ax in axes:
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "curves.png", dpi=140)

c = torch.arange(800) % N_CLASSES
panels = {"pretrained (blurry)": base, **models}
fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.2))
for ax, (name, m) in zip(axes, panels.items()):
    x = sample_ode(m, c)
    ax.scatter(x[:, 0], x[:, 1], c=c, cmap="tab10", s=4, alpha=0.6)
    ax.scatter(CENTERS[:, 0], CENTERS[:, 1], marker="x", c="black", s=60)
    lim = max(4.5, float(x.abs().max()) * 1.05)
    ax.set(title=name, xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal")
fig.tight_layout()
fig.savefig(OUT / "samples.png", dpi=140)
print(f"saved {OUT / 'curves.png'} and {OUT / 'samples.png'}")
