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
| Baseline on the full test set | done on the Mac: reward 0.132 (PaddleOCR), 0.104 (EasyOCR), see `results/eval/sana_base/summary.md` |
| Main training run + reward-hacking study | **to do on the GPU** |

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision          # on a CUDA machine, use the CUDA build from pytorch.org
pip install -r requirements.txt
pytest -q tests                         # 21 tests, no GPU needed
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

# Evaluate a checkpoint with the same seeds as the baseline
python scripts/generate.py --run grpo_300 --lora runs/main/lora_step300
python scripts/evaluate.py --run grpo_300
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
```

Stop the pod when nothing is running: it bills by the hour.

## Layout

```
data/          prompts (from the Flow-GRPO repo), clean splits, cached embeddings
eval/          metrics, OCR readers, PickScore, data helpers
rl/            sde.py (stochastic sampler + log-probs), grpo.py (advantages, loss, KL),
               sana.py (model wrapper), embeddings.py, toy.py (2D lab)
scripts/       everything you run
configs/       smoke_mac, debug_2060, main_4090
tests/         leakage, metrics, RL math
results/       plots and evaluation summaries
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
