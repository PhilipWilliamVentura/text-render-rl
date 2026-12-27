# Teaching a small image model to spell with RL

RL post-training of **Sana-0.6B** with **GRPO** and an **OCR reward**, so that it renders
the text in a prompt correctly. It reproduces the Flow-GRPO method (Liu et al., 2025) on a
model about 4× smaller than the paper's SD3.5-Medium, on a ~$50 compute budget. It adds a
reward-hacking study: train with one OCR reader (PaddleOCR), evaluate with another
(EasyOCR) the model never sees.

New to RL? Read **[LEARN.md](LEARN.md)** and run the 2D toy first.

## Status

| Part | State |
|---|---|
| Data: prompts, leakage-free split, length buckets | done (`data/`, `tests/test_leakage.py`) |
| Metrics: Flow-GRPO reward port + stricter metrics | done, tested (`eval/metrics.py`) |
| Readers: PaddleOCR (A), EasyOCR (B), with disk cache | done, sanity-checked |
| RL core: SDE sampler, GRPO advantages, clipped loss, KL | done, tested (`rl/`) |
| 2D toy: honest training + reward hacking + KL | done (`results/toy/`) |
| Sana: embedding cache, generation, evaluation | done, smoke-tested on a Mac |
| GRPO trainer on Sana + LoRA | runs end to end (2-iteration Mac smoke test) |
| Baseline on the full test set | done on the GPU: reward 0.123 (PaddleOCR), 0.095 (EasyOCR), `results/eval/sana_base_gpu/` |
| Main training run (600 iterations, RTX 4090) | done: test reward 0.242 (PaddleOCR), 0.209 (EasyOCR), `results/eval/grpo_best/` |
| Reward-hacking check | done: no sign of hacking, `results/eval/grpo_best/hacking.md` |

## Results

GRPO for 600 iterations on one RTX 4090 (about 6 hours, about $6). Checkpoint picked on the
val set (`lora_step400`, val reward 0.241). Scored once on the 1,018 test prompts, with the
same prompts, seeds and sampler as the baseline.

| test group | n | PaddleOCR (trains) before → after | EasyOCR (held out) before → after |
|---|---|---|---|
| all | 1018 | 0.123 → **0.242** | 0.095 → **0.209** |
| 1 word | 44 | 0.248 → 0.387 | 0.240 → 0.341 |
| 2-3 words | 687 | 0.127 → 0.249 | 0.100 → 0.217 |
| 4+ words | 287 | 0.095 → 0.203 | 0.061 → 0.169 |
| text seen in training | 444 | 0.132 → 0.262 | 0.108 → 0.226 |
| text never seen in training | 574 | 0.116 → 0.226 | 0.085 → 0.196 |

![First 12 test prompts, before and after (not cherry-picked)](results/before_after.jpg)

- **The reward roughly doubled, and the reader the model never saw agrees.** EasyOCR rose
  from 0.095 to 0.209. The gap between the two readers barely moved (0.028 → 0.033).
- **It generalizes to new text.** Targets never seen in training gained as much as seen ones.
- **No sign of reward hacking** (`scripts/analyze_hacking.py`). The reward lets extra text in
  the image go unpunished, so a hacking model would write more. Instead reads got *shorter*:
  median read length went from 1.19× to 0.93× the target, and reads over twice the target
  length dropped from 13% to 4%. Character accuracy, which has no substring shortcut, rose
  exactly as much as the reward. The images show the same: the same scene, with bigger,
  cleaner lettering and less gibberish around it.
- **Limit:** the model gets much closer, but rarely letter-perfect. The whole target appears
  in under 1% of images, before and after. Partial credit is where the gain is.
- **Plateau:** val reward rose steadily to iteration 400 (0.124 → 0.241), then moved between
  0.18 and 0.24 to iteration 600 (`results/runs/main/log.jsonl`).

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision          # on a CUDA machine, use the CUDA build from pytorch.org
pip install -r requirements.txt
pytest -q tests                         # 22 tests, no GPU needed
python scripts/toy_grpo.py              # the 2D RL lab, ~20 s on CPU
```

## Pipeline

```bash
# Data (already done; rerun to regenerate)
python scripts/extract_targets.py      # data/{train,test}.txt -> .jsonl
python scripts/split_train.py          # drop train prompts whose text is in test
python scripts/plot_lengths.py

# Check the readers before trusting them as a reward
python scripts/reader_sanity.py

# Run the 5 GB text encoder once, then never again
python scripts/cache_embeddings.py --split test
python scripts/cache_embeddings.py --split val
python scripts/cache_embeddings.py --split train_clean --limit 4000

# Baseline
python scripts/generate.py --run sana_base --split test
python scripts/evaluate.py --run sana_base

# GRPO
python scripts/train_grpo.py --config configs/debug_2060.yaml   # check it fits
python scripts/train_grpo.py --config configs/main_4090.yaml    # the real run

# Pick the checkpoint on val, then score it on test once, with the same seeds as the baseline
BEST=$(python scripts/pick_checkpoint.py runs/main)
python scripts/generate.py --run grpo_best --lora "$BEST"
python scripts/evaluate.py --run grpo_best
python scripts/analyze_hacking.py sana_base grpo_best
python scripts/compare_grid.py sana_base grpo_best
```

## Running on a rented GPU (RunPod RTX 4090)

```bash
cd /workspace && git clone https://github.com/PhilipWilliamVentura/text-render-rl.git
cd text-render-rl && bash scripts/setup_gpu.sh      # installs, GPU check, caches embeddings
python scripts/train_grpo.py --config configs/bench_4090.yaml    # 3 iterations: speed, memory, flat groups
# Baseline again on this machine, so before and after use the identical OCR setup
python scripts/generate.py --run sana_base --split test --batch 16
python scripts/evaluate.py --run sana_base --gpu
nohup python scripts/train_grpo.py --config configs/main_4090.yaml > runs/main.out 2>&1 &
# Hands-off: baseline, optional extension to 600, val pick, one test eval, then stops the pod
EXTEND_CONFIG=configs/main_4090_resume.yaml setsid nohup bash scripts/finish_run.sh > runs/finish.out 2>&1 < /dev/null &
```

Stop the pod when nothing is running: it bills by the hour.

## Layout

```
data/          prompts (from the Flow-GRPO repo), clean splits, cached embeddings
eval/          metrics, OCR readers, PickScore, data helpers
rl/            sde.py (stochastic sampler + log-probs), grpo.py (advantages, loss, KL),
               sana.py (model wrapper), embeddings.py, toy.py (2D lab)
scripts/       everything you run
configs/       smoke_mac, debug_2060, bench_4090, main_4090, main_4090_resume
tests/         leakage, metrics, RL math
results/       plots, evaluation summaries, per-image scores, runs/main (log, configs, val grids)
runs/          training logs, eval image grids, LoRA checkpoints
```

## Decisions (and why)

- **Test set unchanged** (1,018 Flow-GRPO prompts) so baselines compare with the paper.
  444 of them (44%) share their target text with a training prompt. Those 2,362 training
  prompts are removed, and results are also reported on the 574-prompt `test_unseen` subset.
- **Validation set** (`data/val.jsonl`, 200 prompts, 200 distinct targets) is held out of
  `train_clean`, along with every other prompt sharing those targets. The trainer monitors on
  val, and checkpoints are picked on val. The test set is scored once, with the final model.
- **Reward = Flow-GRPO's exact rule**: drop spaces, lowercase, the target appearing anywhere
  counts as perfect, distance capped at the target length.
- **Same Euler ODE sampler (40 steps, CFG 4.5, shift 3) for every evaluated model**, and
  fixed per-prompt seeds made on the CPU, so before/after images start from identical noise.
- **PaddleOCR version**: this repo works with PaddleOCR 3.x (PP-OCRv6 models). Flow-GRPO pinned
  2.9.1. For exact parity with the paper's reward, install `paddleocr==2.9.1` on the GPU machine.
- **fp16 on the RTX 2060** (Turing has no bf16), with loss scaling. bf16 on the 4090.

## Notes from the Mac smoke test

- Sana-0.6B at 512px scored an OCR reward of about 0.07 on 8 test prompts (EasyOCR): nice
  images, scrambled text. There's a lot of room to improve, but early on many groups may score
  all zeros, which gives GRPO no signal. Watch the `flat groups` number in the training log. If
  it stays high, start with `max_words: 2`.
- Both readers score ~0.98–0.99 reward on clean, drawn text, so the reward itself is sound.
