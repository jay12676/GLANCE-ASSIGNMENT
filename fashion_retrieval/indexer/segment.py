"""Garment segmentation with SegFormer-B3.

We run our own segmenter rather than reading Fashionpedia's GT masks:
GT masks don't exist for the Openverse images, and using them at retrieval
time would make evaluation circular. Its 47 classes match Fashionpedia's
label space, so categories line up with the GT used for evaluation.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from fashion_retrieval import config

_BACKGROUND = {"unlabelled", "background"}


def masks_from_logits(logits: np.ndarray, id2label: dict[int, str],
                      min_area_frac: float) -> list[tuple[str, np.ndarray]]:
    """Argmax over classes, then one boolean mask per surviving class."""
    winner = logits.argmax(axis=0)
    total = winner.size
    out = []
    for class_id in np.unique(winner):
        label = id2label.get(int(class_id), "")
        if label.lower() in _BACKGROUND:
            continue
        mask = winner == class_id
        if mask.sum() / total < min_area_frac:
            continue
        out.append((label, mask))
    return out


class Segmenter:
    def __init__(self, model_id: str | None = None, device: str | None = None):
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
        self.model_id = model_id or config.SEGFORMER_ID
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = SegformerImageProcessor.from_pretrained(self.model_id)
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            self.model_id).to(self.device).eval()
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}

    @torch.no_grad()
    def segment(self, image: Image.Image,
                min_area_frac: float | None = None) -> list[tuple[str, np.ndarray]]:
        image = image.convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        logits = self.model(**inputs).logits
        # SegFormer emits logits at 1/4 resolution; upsample to the original.
        logits = torch.nn.functional.interpolate(
            logits, size=(image.height, image.width), mode="bilinear", align_corners=False)
        return masks_from_logits(
            logits[0].cpu().numpy(), self.id2label,
            min_area_frac if min_area_frac is not None else config.MIN_REGION_AREA_FRAC)
