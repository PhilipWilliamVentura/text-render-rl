#!/usr/bin/env bash
# One-time setup on a rented CUDA machine (RunPod "PyTorch 2.x" template, CUDA 12.x).
#   cd /workspace && git clone https://github.com/PhilipWilliamVentura/text-render-rl.git
#   cd text-render-rl && bash scripts/setup_gpu.sh
# Uses the PyTorch that ships with the image. Keeps the model cache on /workspace so it
# survives a pod restart.
set -euo pipefail
cd "$(dirname "$0")/.."

export HF_HOME=/workspace/hf
grep -q "HF_HOME" ~/.bashrc || echo "export HF_HOME=/workspace/hf" >> ~/.bashrc

echo "== Python packages (everything except Paddle)"
grep -v -E "^(torch|torchvision|paddleocr|paddlepaddle)\b" requirements.txt > /tmp/req.txt
pip install -q -r /tmp/req.txt

echo "== PaddlePaddle GPU + PaddleOCR 3.x (same OCR version as the Mac baseline)"
# Paddle ships its own CUDA libraries. If installing it breaks PyTorch's, gpu_check.py below
# will say so, and we fix it by hand (that's the one step most likely to need attention).
PCU=$(python -c "import torch; print('cu118' if torch.version.cuda.startswith('11') else 'cu126')")
pip install -q paddlepaddle-gpu==3.3.1 -i "https://www.paddlepaddle.org.cn/packages/stable/$PCU/" \
  || pip install -q paddlepaddle-gpu -i "https://www.paddlepaddle.org.cn/packages/stable/$PCU/"
pip install -q "paddleocr==3.8.0"

echo "== Tests (no GPU needed)"
python -m pytest -q tests

echo "== GPU check"
python scripts/gpu_check.py

echo "== Cache text embeddings (Gemma runs here, never during training)"
python scripts/cache_embeddings.py --split val
python scripts/cache_embeddings.py --split test
python scripts/cache_embeddings.py --split train_clean --limit 4000

echo "== Done. Next: python scripts/train_grpo.py --config configs/bench_4090.yaml"
