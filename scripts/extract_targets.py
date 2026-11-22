import json
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"

for split in ["train", "test"]:
    lines = (DATA / f"{split}.txt").read_text(encoding="utf-8").splitlines()
    out = DATA / f"{split}.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for i, prompt in enumerate(lines):
            prompt = prompt.strip()
            assert prompt.count('"') == 2, f"{split} line {i}: expected 2 quotes"
            target = prompt.split('"')[1]  # same rule as Flow-GRPO's ocr.py
            record = {
                "id": f"{split}-{i:05d}",
                "prompt": prompt,
                "target": target,
                "n_words": len(target.split()),
                "n_chars": len(target.replace(" ", "")),  # Flow-GRPO ignores spaces
            }
            f.write(json.dumps(record) + "\n")
    print(split, len(lines), "->", out)
