"""Text-rendering metrics.

`ocr_reward` is a line-for-line port of Flow-GRPO's OcrScorer (flow_grpo/ocr.py), so
numbers stay comparable to the paper. The other metrics are stricter views we report
alongside it.
"""
from rapidfuzz.distance import Levenshtein

from eval.data import flow_grpo_norm


def ocr_reward(read: str, target: str) -> float:
    """Flow-GRPO's reward: 1 - edit_distance / len(target), in [0, 1].

    Both strings lose their spaces and are lowercased. If the target appears anywhere
    in what the reader read, the distance is 0 (extra text in the image is free). The
    distance is capped at len(target), so a wall of unrelated text scores 0, not less.
    """
    r = flow_grpo_norm(read)
    t = flow_grpo_norm(target)
    if not t:
        raise ValueError("empty target")
    dist = 0 if t in r else Levenshtein.distance(r, t)
    dist = min(dist, len(t))
    return 1 - dist / len(t)


def char_accuracy(read: str, target: str) -> float:
    """Like ocr_reward but without the substring shortcut: extra text costs points."""
    r = flow_grpo_norm(read)
    t = flow_grpo_norm(target)
    return max(0.0, 1 - Levenshtein.distance(r, t) / len(t))


def score(read: str, target: str) -> dict:
    reward = ocr_reward(read, target)
    return {
        "reward": reward,
        "contains": float(reward == 1.0),  # target appears somewhere in the image
        "exact": float(flow_grpo_norm(read) == flow_grpo_norm(target)),  # and nothing else
        "char_acc": char_accuracy(read, target),
    }
