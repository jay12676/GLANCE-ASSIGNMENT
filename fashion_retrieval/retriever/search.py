"""Two-stage retrieval.

Stage 1 is an ANN lookup over the whole corpus -- sublinear, and the only
stage whose cost grows with corpus size. Stage 2 reranks a fixed RECALL_K
candidates, so its cost is constant whether the corpus holds 1k images or
1M. That split is what makes the compositional scoring affordable.
"""
from __future__ import annotations

from dataclasses import dataclass

from fashion_retrieval import config
from fashion_retrieval.retriever.parse import parse_query
from fashion_retrieval.retriever.score import bind_score
from fashion_retrieval.schema import ImageRecord, ParsedQuery


@dataclass
class Hit:
    image_id: str
    path: str
    score: float
    recall_score: float
    bind_score: float
    scene_label: str | None
    parsed: ParsedQuery
    caption: str | None = None
    attribution: dict | None = None


def final_score(q: ParsedQuery, recall: float, bind: float,
                scene_label: str | None, formality: float | None) -> float:
    """Weighted blend. Terms the query doesn't constrain are dropped and the
    remaining weights renormalised, so an unconstrained query degrades
    cleanly to pure recall order rather than being scored against nothing."""
    terms = [(config.W_RECALL, max(0.0, min(1.0, recall)))]
    if q.garments:
        terms.append((config.W_BINDING, bind))
    if q.scene is not None:
        terms.append((config.W_SCENE, 1.0 if scene_label == q.scene else 0.0))
    if q.formality is not None and formality is not None:
        terms.append((config.W_FORMALITY, 1.0 - abs(q.formality - formality)))
    total_w = sum(w for w, _ in terms)
    return float(sum(w * v for w, v in terms) / total_w)


class Retriever:
    def __init__(self, store=None, embedder=None, llm=None):
        if store is None:
            from fashion_retrieval.indexer.store import Store
            store = Store()
        if embedder is None:
            from fashion_retrieval.indexer.embed import Embedder
            embedder = Embedder()
        self.store, self.embedder, self.llm = store, embedder, llm

    def search(self, query: str, top_k: int | None = None,
               recall_k: int | None = None) -> list[Hit]:
        top_k = top_k or config.DEFAULT_TOP_K
        parsed = parse_query(query, llm=self.llm)

        # Stage 1: dense recall over the whole corpus.
        qvec = self.embedder.embed_text([query])[0]
        candidates = self.store.search_global(qvec, limit=recall_k or config.RECALL_K)
        if not candidates:
            return []

        # Stage 2: compositional rerank of a bounded candidate set.
        ids = [i for i, _ in candidates]
        regions = self.store.get_regions(ids)
        records = self.store.get_records(ids)

        hits = []
        for image_id, recall in candidates:
            rec: ImageRecord | None = records.get(image_id)
            bind = bind_score(parsed.garments, regions.get(image_id, []))
            score = final_score(parsed, recall, bind,
                                rec.scene_label if rec else None,
                                rec.formality if rec else None)
            hits.append(Hit(image_id=image_id, path=rec.path if rec else "", score=score,
                            recall_score=recall, bind_score=bind,
                            scene_label=rec.scene_label if rec else None, parsed=parsed,
                            caption=rec.caption if rec else None,
                            attribution=rec.attribution if rec else None))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]
