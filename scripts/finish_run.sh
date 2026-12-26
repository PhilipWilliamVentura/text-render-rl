#!/usr/bin/env bash
# Runs on the pod after the main training run, hands-off:
#   1. waits for training to finish
#   2. baseline on the test set, on this machine (same OCR setup as the trained model)
#   3. optionally continues training (EXTEND_CONFIG, e.g. configs/main_4090_resume.yaml)
#   4. picks the best checkpoint on val across the whole run, then scores it on test once
#   5. writes runs/FINISHED, waits GRACE_MIN minutes so results can be copied off, stops the pod
#
#   setsid nohup bash scripts/finish_run.sh > runs/finish.out 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=${HF_HOME:-/workspace/hf}
RUN=${RUN:-runs/main}
GRACE_MIN=${GRACE_MIN:-120}

until grep -q "MAIN_EXIT" runs/main.out 2>/dev/null; do sleep 60; done
echo "== training finished: $(grep MAIN_EXIT runs/main.out) at $(date)"

echo "== baseline on test"
python scripts/generate.py --run sana_base_gpu --split test --batch 16
python scripts/evaluate.py --run sana_base_gpu --gpu

if [ -n "${EXTEND_CONFIG:-}" ]; then
  echo "== continue training with $EXTEND_CONFIG at $(date)"
  python scripts/train_grpo.py --config "$EXTEND_CONFIG" > runs/main_resume.out 2>&1
  echo "continued training exit $? at $(date)"
fi

echo "== pick checkpoint on val, then test"
BEST=$(python scripts/pick_checkpoint.py "$RUN")
echo "chosen: $BEST"
echo "$BEST" > "$RUN/chosen_checkpoint.txt"
python scripts/generate.py --run grpo_best --split test --batch 16 --lora "$BEST"
python scripts/evaluate.py --run grpo_best --gpu

date > runs/FINISHED
echo "== done at $(date). Stopping the pod in $GRACE_MIN min."
sleep $((GRACE_MIN * 60))
eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | sed 's/^/export /')"
runpodctl stop pod "$RUNPOD_POD_ID"
