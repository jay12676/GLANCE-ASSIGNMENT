import numpy as np
import pytest
from PIL import Image

from fashion_retrieval.indexer.embed import Embedder


@pytest.fixture(scope="module")
def emb():
    return Embedder()


def test_text_embedding_is_unit_normalised(emb):
    v = emb.embed_text(["a red shirt"])
    assert v.shape == (1, 512)
    assert np.linalg.norm(v[0]) == pytest.approx(1.0, abs=1e-4)


def test_image_embedding_shape(emb):
    imgs = [Image.new("RGB", (224, 224), (200, 30, 30))]
    assert emb.embed_images(imgs).shape == (1, 512)


def test_fashion_clip_prefers_the_right_garment(emb):
    """Sanity: the domain model must at least separate obvious garments."""
    red = Image.new("RGB", (224, 224), (200, 30, 30))
    iv = emb.embed_images([red])
    tv = emb.embed_text(["a red shirt", "a blue shirt"])
    sims = iv @ tv.T
    assert sims[0, 0] > sims[0, 1]


def test_batching_matches_single(emb):
    imgs = [Image.new("RGB", (64, 64), c) for c in [(200, 0, 0), (0, 0, 200), (0, 200, 0)]]
    batched = emb.embed_images(imgs, batch_size=2)
    singles = np.vstack([emb.embed_images([i]) for i in imgs])
    assert np.allclose(batched, singles, atol=1e-3)


def test_empty_input_returns_empty_array(emb):
    assert emb.embed_images([]).shape == (0, 512)
