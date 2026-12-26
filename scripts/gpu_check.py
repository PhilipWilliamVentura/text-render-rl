"""Run this first on a new GPU machine. Checks that PyTorch and both OCR readers use the GPU.

  python scripts/gpu_check.py

PaddleOCR and PyTorch each ship their own CUDA libraries, and they can clash. If Paddle
silently falls back to the CPU, every training iteration gets minutes slower, so we time it.
"""
import sys
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval.metrics import score  # noqa: E402
from eval.readers import get_reader  # noqa: E402

ok = True
print(f"torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    sys.exit("no CUDA GPU visible to PyTorch")
p = torch.cuda.get_device_properties(0)
print(f"GPU: {p.name}, {p.total_memory / 2**30:.0f} GB, bf16: {torch.cuda.is_bf16_supported()}")
a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
torch.cuda.synchronize()
t = time.time()
for _ in range(20):
    a @ a
torch.cuda.synchronize()
print(f"bf16 matmul: {20 * 2 * 4096**3 / (time.time() - t) / 1e12:.0f} TFLOPS")

img = Image.new("RGB", (512, 512), "white")
ImageDraw.Draw(img).text((60, 220), "OPEN LATE", fill="black", font=ImageFont.load_default(size=72))
for name in ["paddle", "easyocr"]:
    try:
        reader = get_reader(name, gpu=True, cached=False)
        reader.read(img)  # warm-up
        t = time.time()
        for _ in range(10):
            text = reader.read(img)
        ms = (time.time() - t) / 10 * 1000
        r = score(text, "OPEN LATE")["reward"]
        slow = ms > 300
        print(f"{name:8s} read {text!r}, reward {r:.2f}, {ms:.0f} ms/image" + ("  <-- slow: probably on the CPU" if slow else ""))
        ok &= r > 0.9 and not slow
    except Exception as e:  # noqa: BLE001
        print(f"{name:8s} FAILED: {type(e).__name__}: {e}")
        ok = False
try:
    import paddle

    print(f"paddle {paddle.__version__}, compiled with CUDA: {paddle.device.is_compiled_with_cuda()}, device: {paddle.device.get_device()}")
except ImportError:
    pass
print("ALL GOOD" if ok else "SOMETHING IS OFF (see above)")
sys.exit(0 if ok else 1)
