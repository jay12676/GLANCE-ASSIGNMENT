"""Baselines to beat.

1. Vanilla CLIP -- what the brief warns against.
2. FashionCLIP alone -- domain adaptation without compositional handling.

The gap between (2) and the full pipeline isolates the contribution: same
encoder, same corpus, the only difference is Stage 2 binding.
"""
from __future__ import annotations

import numpy as np

from fashion_retrieval import config


class DenseRetriever:
    """Single-stage: embed the query, return nearest neighbours. No reranking."""

    def __init__(self, store, embedder, name: str):
        self.store, self.embedder, self.name = store, embedder, name

    def rank(self, query: str, k: int = 10) -> list[str]:
        qvec = self.embedder.embed_text([query])[0]
        return [i for i, _ in self.store.search_global(qvec, limit=k)]


class VanillaClipRetriever:
    """Vanilla CLIP needs its own image vectors, so it holds its own index.

    Built in memory rather than in Qdrant: it exists only for the benchmark,
    and keeping it out of the store avoids polluting the real index.
    """

    name = "vanilla_clip"

    def __init__(self, paths: dict[str, str], batch_size: int = 32, cache_path=None):
        import numpy as np
        from PIL import Image
        from tqdm import tqdm

        from fashion_retrieval.indexer.embed import Embedder

        self.image_ids = list(paths)
        cache_path = cache_path or (config.CACHE / "vanilla_clip_index.npz")
        if cache_path.exists():
            blob = np.load(cache_path, allow_pickle=True)
            if list(blob["ids"]) == self.image_ids:
                self.matrix = blob["matrix"]
                self.embedder = Embedder(model_id=config.VANILLA_CLIP_ID)
                return

        self.embedder = Embedder(model_id=config.VANILLA_CLIP_ID)
        vecs = []
        for i in tqdm(range(0, len(self.image_ids), batch_size), desc="vanilla clip index"):
            imgs = [Image.open(paths[j]).convert("RGB")
                    for j in self.image_ids[i:i + batch_size]]
            vecs.append(self.embedder.embed_images(imgs, batch_size=batch_size))
        self.matrix = np.vstack(vecs)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, ids=np.array(self.image_ids, dtype=object), matrix=self.matrix)

    def rank(self, query: str, k: int = 10) -> list[str]:
        q = self.embedder.embed_text([query])[0]
        order = np.argsort(-(self.matrix @ q))[:k]
        return [self.image_ids[i] for i in order]


class PipelineRetriever:
    """Adapter so the full two-stage system has the same interface as the baselines."""

    name = "full_pipeline"

    def __init__(self, retriever):
        self.retriever = retriever

    def rank(self, query: str, k: int = 10) -> list[str]:
        return [h.image_id for h in self.retriever.search(query, top_k=k)]
