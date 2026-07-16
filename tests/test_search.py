import numpy as np
import pytest

from fashion_retrieval.retriever.search import Retriever, final_score
from fashion_retrieval.schema import GarmentSlot, ImageRecord, ParsedQuery, Region


def test_final_score_combines_all_terms():
    q = ParsedQuery(raw="x", garments=[GarmentSlot("shirt", "red")], scene="park",
                    formality=0.1)
    good = final_score(q, recall=0.9, bind=1.0, scene_label="park", formality=0.1)
    bad = final_score(q, recall=0.9, bind=0.0, scene_label="office", formality=0.9)
    assert good > bad


def test_scene_mismatch_lowers_score():
    q = ParsedQuery(raw="x", scene="park")
    hit = final_score(q, 0.5, 0.0, "park", 0.5)
    miss = final_score(q, 0.5, 0.0, "office", 0.5)
    assert hit > miss


def test_unconstrained_query_falls_back_to_recall_order():
    q = ParsedQuery(raw="x")  # no garments, scene or formality
    a = final_score(q, 0.9, 0.0, "park", 0.5)
    b = final_score(q, 0.4, 0.0, "park", 0.5)
    assert a > b


def test_score_is_bounded():
    q = ParsedQuery(raw="x", garments=[GarmentSlot("shirt", "red")], scene="park",
                    formality=0.0)
    s = final_score(q, 1.0, 1.0, "park", 0.0)
    assert 0.0 <= s <= 1.0


class FakeStore:
    def __init__(self, records, regions):
        self._records, self._regions = records, regions

    def search_global(self, vector, limit=None):
        return [(i, 0.9 - 0.01 * n) for n, i in enumerate(list(self._records)[:limit or 100])]

    def get_regions(self, ids):
        return {i: self._regions.get(i, []) for i in ids}

    def get_records(self, ids):
        return {i: self._records[i] for i in ids if i in self._records}


class FakeEmbedder:
    def embed_text(self, texts, batch_size=64):
        return np.ones((len(texts), 512), dtype=np.float32) / np.sqrt(512)


def _rec(image_id, scene, formality):
    return ImageRecord(image_id=image_id, path=f"{image_id}.jpg", source="test", regions=[],
                       scene_embedding=[], global_embedding=[], scene_label=scene,
                       formality=formality, caption=None)


def _reg(cat, color):
    return Region(category=cat, color=color, color_confidence=1.0, embedding=[],
                  bbox=(0, 0, 1, 1), area_frac=0.2)


@pytest.fixture
def retriever():
    records = {"correct": _rec("correct", "park", 0.2), "swapped": _rec("swapped", "park", 0.2)}
    regions = {"correct": [_reg("shirt, blouse", "red"), _reg("pants", "blue")],
               "swapped": [_reg("shirt, blouse", "blue"), _reg("pants", "red")]}
    return Retriever(store=FakeStore(records, regions), embedder=FakeEmbedder(), llm=None)


def test_ranks_the_correct_composition_first(retriever):
    hits = retriever.search("a red shirt and blue pants", top_k=2)
    assert hits[0].image_id == "correct"


def test_returns_at_most_top_k(retriever):
    assert len(retriever.search("a red shirt", top_k=1)) == 1


def test_results_carry_an_explanation(retriever):
    hit = retriever.search("a red shirt and blue pants", top_k=1)[0]
    assert hit.parsed.garments
    assert 0.0 <= hit.score <= 1.0


def test_empty_index_returns_no_hits():
    r = Retriever(store=FakeStore({}, {}), embedder=FakeEmbedder(), llm=None)
    assert r.search("a red shirt") == []


def test_recall_k_bounds_stage_two_work():
    """Stage 2 must only ever see recall_k candidates -- that is what keeps its
    cost constant as the corpus grows to 1M images."""
    records = {f"i{n}": _rec(f"i{n}", "park", 0.2) for n in range(500)}
    seen = {}

    class CountingStore(FakeStore):
        def get_regions(self, ids):
            seen["n"] = len(ids)
            return super().get_regions(ids)

    r = Retriever(store=CountingStore(records, {}), embedder=FakeEmbedder(), llm=None)
    r.search("a red shirt", top_k=5, recall_k=100)
    assert seen["n"] == 100
