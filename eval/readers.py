"""OCR readers behind one interface: read(image) -> str.

Reader A (PaddleOCR) is the training reward, as in Flow-GRPO. Reader B (EasyOCR) is a
different detector + recognizer and never touches training, so it can catch a model that
learned to fool reader A.
"""
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from eval.data import ROOT

CACHE_DIR = ROOT / "results" / "ocr_cache"


class PaddleReader:
    name = "paddle"

    def __init__(self, gpu=False):
        from paddleocr import PaddleOCR

        try:  # PaddleOCR 2.x, the version Flow-GRPO pins (2.9.1)
            self.ocr = PaddleOCR(use_angle_cls=False, lang="en", use_gpu=gpu, show_log=False)
            self.v3 = False
        except (TypeError, ValueError):  # PaddleOCR 3.x changed the constructor
            self.ocr = PaddleOCR(lang="en", use_doc_orientation_classify=False, use_doc_unwarping=False,
                                 use_textline_orientation=False, device="gpu" if gpu else "cpu")
            self.v3 = True

    def read(self, image) -> str:
        img = np.array(image.convert("RGB"))
        if self.v3:
            res = self.ocr.predict(img)
            return "".join(t for r in res for t, s in zip(r["rec_texts"], r["rec_scores"]) if s > 0)
        res = self.ocr.ocr(img, cls=False)
        # Same join as Flow-GRPO's ocr.py: concatenate every recognized line.
        return "".join(line[1][0] for line in res[0] if line[1][1] > 0) if res and res[0] else ""


class EasyReader:
    name = "easyocr"

    def __init__(self, gpu=False):
        import easyocr

        self.ocr = easyocr.Reader(["en"], gpu=gpu, verbose=False)

    def read(self, image) -> str:
        res = self.ocr.readtext(np.array(image.convert("RGB")), detail=1)
        # Reading order: top to bottom, then left to right.
        res.sort(key=lambda r: (round(min(p[1] for p in r[0]) / 20), min(p[0] for p in r[0])))
        return " ".join(r[1] for r in res)


class CachedReader:
    """Remembers every read on disk, keyed by the image's bytes. OCR is the slow part of eval."""

    def __init__(self, reader):
        self.reader = reader
        self.name = reader.name
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.path = CACHE_DIR / f"{reader.name}.jsonl"
        self.cache = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                r = json.loads(line)
                self.cache[r["key"]] = r["text"]

    def read(self, image) -> str:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        key = hashlib.sha1(buf.getvalue()).hexdigest()
        if key not in self.cache:
            self.cache[key] = self.reader.read(image)
            with self.path.open("a") as f:
                f.write(json.dumps({"key": key, "text": self.cache[key]}) + "\n")
        return self.cache[key]


def get_reader(name, gpu=False, cached=True):
    reader = {"paddle": PaddleReader, "easyocr": EasyReader}[name](gpu=gpu)
    return CachedReader(reader) if cached else reader
