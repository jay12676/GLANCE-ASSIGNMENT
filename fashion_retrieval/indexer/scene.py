"""Zero-shot scene label and formality score from CLIP similarities.

Zero-shot by construction: no scene classifier is trained, so adding a new
scene means adding a prompt to config.SCENE_LABELS -- nothing else.
"""
from __future__ import annotations

import numpy as np

from fashion_retrieval import config
from fashion_retrieval.indexer.embed import Embedder


def classify_scene(sims: np.ndarray, names: list[str]) -> list[str]:
    return [names[i] for i in sims.argmax(axis=1)]


def formality_from_sims(sims: np.ndarray, temperature: float = 0.07) -> list[float]:
    """sims[:, 0] is the formal prompt, sims[:, 1] the casual one."""
    z = sims / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return (e[:, 0] / e.sum(axis=1)).tolist()


class SceneTagger:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.scene_vecs = embedder.embed_text([f"a photo taken in {p}"
                                               for p in config.SCENE_LABELS])
        self.formality_vecs = embedder.embed_text(
            [f"a person wearing {p}" for p in config.FORMALITY_PROMPTS])

    def tag(self, image_vecs: np.ndarray) -> tuple[list[str], list[float]]:
        if len(image_vecs) == 0:
            return [], []
        scenes = classify_scene(image_vecs @ self.scene_vecs.T, config.SCENE_NAMES)
        formality = formality_from_sims(image_vecs @ self.formality_vecs.T)
        return scenes, formality
