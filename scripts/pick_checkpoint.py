"""Pick the saved LoRA checkpoint with the best validation reward (reader A), never looking at test.

  python scripts/pick_checkpoint.py runs/main      # prints the checkpoint path

The trainer evaluates at the start of iteration it (logged as iter it - 1, i.e. after it - 1
updates) and saves lora_step{it} after iteration it. So the eval logged at iter 49 belongs to
lora_step50, one update apart, and the final eval (iter 300) to lora_step300 exactly.
"""
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
reader = sys.argv[2] if len(sys.argv) > 2 else "paddle"
evals = {}
for line in (run / "log.jsonl").read_text().splitlines():
    d = json.loads(line)
    if f"eval/{reader}/reward" in d:
        evals[d["iter"]] = d[f"eval/{reader}/reward"]

best = None
for ckpt in run.glob("lora_step*"):
    step = int(ckpt.name.removeprefix("lora_step"))
    val = evals.get(step, evals.get(step - 1))
    if val is not None and (best is None or val > best[0]):
        best = (val, step, ckpt)
if best is None:
    sys.exit(f"no checkpoint in {run} has a matching val eval")
print(f"val {reader} reward by checkpoint: " + ", ".join(f"{s}: {evals.get(s, evals.get(s - 1)):.3f}" for s in sorted(
    int(c.name.removeprefix("lora_step")) for c in run.glob("lora_step*"))), file=sys.stderr)
print(f"best: lora_step{best[1]} (val {best[0]:.3f})", file=sys.stderr)
print(best[2])
