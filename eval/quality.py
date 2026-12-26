"""PickScore: a CLIP model fine-tuned on human preferences between images.

Used only for evaluation, to catch the model getting better at text while the images get
worse. Flow-GRPO also reports it.
"""
import torch
from transformers import AutoModel, AutoProcessor


class PickScore:
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoProcessor.from_pretrained("laion/CLIP-ViT-H-14-laion2B-s32B-b79K")
        self.model = AutoModel.from_pretrained("yuvalkirstain/PickScore_v1").eval().to(self.device)

    @torch.no_grad()
    def score(self, image, prompt) -> float:
        img = self.processor(images=image, return_tensors="pt").to(self.device)
        txt = self.processor(text=prompt, padding=True, truncation=True, max_length=77, return_tensors="pt").to(self.device)
        ie = self.model.get_image_features(**img)
        te = self.model.get_text_features(**txt)
        ie = ie / ie.norm(dim=-1, keepdim=True)
        te = te / te.norm(dim=-1, keepdim=True)
        return (self.model.logit_scale.exp() * (ie * te).sum(-1)).item() / 26  # ~0-1 scale, as in Flow-GRPO
