import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def flow_grpo_norm(text):
    """The normalization Flow-GRPO's OCR reward uses: drop spaces, lowercase."""
    return text.replace(" ", "").lower()


def leak_key(text):
    """Stricter key for leakage checks: letters and digits only, lowercase.

    Catches near-duplicates like "Open Late!" vs "open late" that
    flow_grpo_norm would treat as different strings.
    """
    return re.sub(r"[^0-9a-z]", "", text.lower())


def length_bucket(n_words):
    if n_words <= 1:
        return "1"
    if n_words <= 3:
        return "2-3"
    return "4+"


BUCKETS = ["1", "2-3", "4+"]
