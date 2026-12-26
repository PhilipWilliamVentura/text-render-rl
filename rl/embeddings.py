"""Cached text embeddings.

The Gemma-2 2B text encoder is about 5 GB, four times the Sana transformer. We run it once
over every prompt we will ever use, save the results, and never load it during generation
or training. That is what lets the whole loop fit on a 6 GB RTX 2060.

Each prompt is stored compacted (only its real tokens, fp16) to save disk; batches are
padded back up when loaded.
"""
from pathlib import Path

import torch

from eval.data import DATA

EMB_DIR = DATA / "emb"


def compact(embeds, mask):
    return [e[m.bool()].to(torch.float16).cpu() for e, m in zip(embeds, mask)]


class EmbeddingStore:
    def __init__(self, split, emb_dir=EMB_DIR):
        d = Path(emb_dir) / split
        self.rows = {}
        for shard in sorted(d.glob("shard_*.pt")):
            blob = torch.load(shard)
            self.rows.update(dict(zip(blob["ids"], blob["embeds"])))
        neg = torch.load(Path(emb_dir) / "negative.pt")
        self.neg = neg["embeds"]
        if not self.rows:
            raise FileNotFoundError(f"no cached embeddings in {d}; run scripts/cache_embeddings.py --split {split}")

    def __contains__(self, pid):
        return pid in self.rows

    def batch(self, ids, device):
        """cond dict for velocity(): padded embeds + mask, and the negative (empty) prompt."""
        rows = [self.rows[i] for i in ids]
        length = max(max(r.shape[0] for r in rows), self.neg.shape[0])  # CFG concatenates cond and neg, so pad both alike
        embeds = torch.zeros(len(rows), length, rows[0].shape[1], dtype=torch.float16)
        mask = torch.zeros(len(rows), length, dtype=torch.long)
        for k, r in enumerate(rows):
            embeds[k, : r.shape[0]] = r
            mask[k, : r.shape[0]] = 1
        neg = torch.zeros(1, length, embeds.shape[2], dtype=torch.float16)
        neg_mask = torch.zeros(1, length, dtype=torch.long)
        neg[0, : self.neg.shape[0]] = self.neg
        neg_mask[0, : self.neg.shape[0]] = 1
        return {"embeds": embeds.to(device), "mask": mask.to(device), "neg": neg.to(device), "neg_mask": neg_mask.to(device)}
