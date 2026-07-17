import numpy as np
import pytest

from fashion_retrieval.indexer.store import Store
from fashion_retrieval.schema import ImageRecord, Region


def rec(image_id, gvec, regions=(), scene="park", formality=0.2):
    return ImageRecord(image_id=image_id, path=f"/tmp/{image_id}.jpg", source="test",
                       regions=list(regions), scene_embedding=gvec.tolist(),
                       global_embedding=gvec.tolist(), scene_label=scene,
                       formality=formality, caption="a caption")


def unit(seed):
    v = np.random.default_rng(seed).normal(size=512).astype(np.float32)
    return v / np.linalg.norm(v)


@pytest.fixture
def store(tmp_path):
    return Store(path=tmp_path / "q", recreate=True)


def test_upsert_then_search_returns_the_nearest(store):
    a, b = unit(1), unit(2)
    store.upsert([rec("a", a), rec("b", b)])
    hits = store.search_global(a, limit=1)
    assert hits[0][0] == "a"


def test_search_respects_the_limit(store):
    store.upsert([rec(str(i), unit(i)) for i in range(10)])
    assert len(store.search_global(unit(0), limit=3)) == 3


def test_regions_roundtrip(store):
    r = Region(category="shirt, blouse", color="blue", color_confidence=0.9,
               embedding=[0.0] * 512, bbox=(1, 2, 3, 4), area_frac=0.3)
    store.upsert([rec("a", unit(1), regions=[r])])
    got = store.get_regions(["a"])
    assert got["a"][0].category == "shirt, blouse"
    assert got["a"][0].color == "blue"
    assert got["a"][0].bbox == (1, 2, 3, 4)


def test_get_records_returns_scene_and_formality(store):
    store.upsert([rec("a", unit(1), scene="office", formality=0.9)])
    got = store.get_records(["a"])
    assert got["a"].scene_label == "office"
    assert got["a"].formality == 0.9


def test_get_regions_for_an_image_without_regions(store):
    store.upsert([rec("a", unit(1))])
    assert store.get_regions(["a"]) == {"a": []}


def test_count_reports_indexed_images(store):
    store.upsert([rec(str(i), unit(i)) for i in range(5)])
    assert store.count() == 5


def test_upsert_is_idempotent(store):
    store.upsert([rec("a", unit(1))])
    store.upsert([rec("a", unit(1))])
    assert store.count() == 1
