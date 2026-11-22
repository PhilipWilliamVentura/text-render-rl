"""Plot how long the target strings are, and count prompts per length bucket."""
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eval.data import BUCKETS, DATA, length_bucket, load_jsonl  # noqa: E402

splits = {
    "train_clean": load_jsonl(DATA / "train_clean.jsonl"),
    "test": load_jsonl(DATA / "test.jsonl"),
    "test_unseen": load_jsonl(DATA / "test_unseen.jsonl"),
}

print(f"{'split':<12} {'n':>6}  " + "  ".join(f"{b:>12}" for b in BUCKETS))
for name, recs in splits.items():
    c = Counter(length_bucket(r["n_words"]) for r in recs)
    cells = "  ".join(f"{c[b]:>5} ({100 * c[b] / len(recs):4.1f}%)" for b in BUCKETS)
    print(f"{name:<12} {len(recs):>6}  {cells}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for name, recs in splits.items():
    words = [r["n_words"] for r in recs]
    chars = [r["n_chars"] for r in recs]
    axes[0].hist(words, bins=range(1, max(words) + 2), density=True, alpha=0.5, label=name, align="left")
    axes[1].hist(chars, bins=range(1, max(chars) + 2), density=True, alpha=0.5, label=name)
axes[0].set(title="Words per target", xlabel="words", ylabel="share of prompts")
axes[1].set(title="Characters per target (no spaces)", xlabel="characters", ylabel="share of prompts")
for ax in axes:
    ax.legend()
fig.tight_layout()

out = ROOT / "results" / "target_lengths.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=150)
print(f"saved {out}")
