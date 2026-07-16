"""FashionCLIP image/text embedding.

FashionCLIP 2.0 is CLIP ViT-B/32 fine-tuned on ~800k fashion pairs. It
knows garment vocabulary vanilla CLIP fumbles ("peplum", "henley",
"raglan"). It does NOT fix compositionality -- that is score.py's job.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from fashion_retrieval import config


class Embedder:
    def __init__(self, model_id: str | None = None, device: str | None = None):
        from transformers import CLIPModel, CLIPProcessor
        self.model_id = model_id or config.FASHION_CLIP_ID
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(self.model_id).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(self.model_id)

    @staticmethod
    def _norm(x) -> np.ndarray:
        # transformers >=5 returns BaseModelOutputWithPooling from
        # get_text_features/get_image_features, carrying the *projected*
        # embedding in .pooler_output; transformers 4.x returned that tensor
        # directly. Accept both so the pin can move without a silent break.
        if not isinstance(x, torch.Tensor):
            x = x.pooler_output
        return (x / x.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def embed_text(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        if not texts:
            return np.zeros((0, config.EMBED_DIM), dtype=np.float32)
        out = []
        for i in range(0, len(texts), batch_size):
            batch = self.processor(text=texts[i:i + batch_size], return_tensors="pt",
                                   padding=True, truncation=True).to(self.device)
            out.append(self._norm(self.model.get_text_features(**batch)))
        return np.vstack(out)

    @torch.no_grad()
    def embed_images(self, images: list[Image.Image], batch_size: int = 16) -> np.ndarray:
        if not images:
            return np.zeros((0, config.EMBED_DIM), dtype=np.float32)
        out = []
        for i in range(0, len(images), batch_size):
            batch = self.processor(images=images[i:i + batch_size],
                                   return_tensors="pt").to(self.device)
            out.append(self._norm(self.model.get_image_features(**batch)))
        return np.vstack(out)
