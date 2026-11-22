"""Remove train prompts whose target text also appears in the test set.

The test set stays exactly as Flow-GRPO ships it, so baselines stay comparable
to the paper. Writes:
  data/train_clean.jsonl  train prompts with no target shared with test, minus
                          targets with no Latin letters or digits (an English OCR reader can't score them)
  data/test_unseen.jsonl  test prompts whose target never appears in the original train set
"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval.data import DATA, flow_grpo_norm, leak_key, load_jsonl, write_jsonl  # noqa: E402

train = load_jsonl(DATA / "train.jsonl")
test = load_jsonl(DATA / "test.jsonl")

test_keys = {leak_key(r["target"]) for r in test}
train_keys = {leak_key(r["target"]) for r in train}

unreadable = [r for r in train if not leak_key(r["target"])]
train_clean = [r for r in train if leak_key(r["target"]) and leak_key(r["target"]) not in test_keys]
test_unseen = [r for r in test if leak_key(r["target"]) not in train_keys]

train_exact = {r["target"] for r in train}
train_norm = {flow_grpo_norm(r["target"]) for r in train}
exact_overlap = sum(r["target"] in train_exact for r in test)
norm_overlap = sum(flow_grpo_norm(r["target"]) in train_norm for r in test)

write_jsonl(DATA / "train_clean.jsonl", train_clean)
write_jsonl(DATA / "test_unseen.jsonl", test_unseen)

dup_test = sum(c - 1 for c in Counter(leak_key(r["target"]) for r in test).values() if c > 1)

print("test prompts whose target is also in train:")
print(f"  exact string match:        {exact_overlap} / {len(test)}")
print(f"  Flow-GRPO normalization:   {norm_overlap} / {len(test)}")
print(f"  letters+digits only:       {len(test) - len(test_unseen)} / {len(test)}")
print(f"train: {len(train)} -> train_clean: {len(train_clean)} (removed {len(train) - len(train_clean)}, "
      f"of which {len(unreadable)} have no Latin letters or digits)")
print(f"test_unseen: {len(test_unseen)} prompts")
print(f"duplicate targets inside test itself: {dup_test}")
