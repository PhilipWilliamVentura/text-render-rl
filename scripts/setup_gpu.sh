#!/usr/bin/env bash
# One-time setup on a rented CUDA machine (RunPod "PyTorch 2.x" template, CUDA 12.x).
#   cd /workspace && git clone https://github.com/PhilipWilliamVentura/text-render-rl.git
#   cd text-render-rl && bash scripts/setup_gpu.sh
# Uses the PyTorch that ships with the image. Keeps the model cache on /workspace so it
# survives a pod restart.
set -euo pipefail
cd "$(dirname "$0")/.."

export HF_HOME=/workspace/hf
export PIP_BREAK_SYSTEM_PACKAGES=1  # the RunPod image's Python is "externally managed"; the container is disposable
grep -q "HF_HOME" ~/.bashrc || echo "export HF_HOME=/workspace/hf PIP_BREAK_SYSTEM_PACKAGES=1" >> ~/.bashrc

echo "== Python packages (everything except Paddle)"
grep -v -E "^(torch|torchvision|paddleocr|paddlepaddle)\b" requirements.txt > /tmp/req.txt
pip install -q -r /tmp/req.txt

echo "== PaddlePaddle GPU + PaddleOCR 3.x (same OCR version as the Mac baseline)"
# Paddle pins slightly older CUDA libraries (cuDNN 9.9 vs PyTorch's 9.10) and pip downgrades
# PyTorch's. We snapshot PyTorch's versions first and restore them after: newer libraries
# stay compatible with Paddle, older ones may not be with PyTorch.
pip list 2>/dev/null | grep -i "^nvidia" | awk '{print $1"=="$2}' > /tmp/torch_cuda_libs.txt
PCU=$(python -c "import torch; v=torch.version.cuda; print('cu118' if v.startswith('11') else 'cu129' if v >= '12.9' else 'cu126')")
pip install -q paddlepaddle-gpu==3.3.1 --extra-index-url "https://www.paddlepaddle.org.cn/packages/stable/$PCU/"
pip install -q "paddleocr==3.8.0"
pip install -q --no-deps -r /tmp/torch_cuda_libs.txt

echo "== Tests (no GPU needed)"
python -m pytest -q tests

echo "== GPU check"
python scripts/gpu_check.py

echo "== Cache text embeddings (Gemma runs here, never during training)"
python scripts/cache_embeddings.py --split val
python scripts/cache_embeddings.py --split test
python scripts/cache_embeddings.py --split train_clean --limit 4000

echo "== Done. Next: python scripts/train_grpo.py --config configs/bench_4090.yaml"
