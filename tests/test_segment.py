import numpy as np
import pytest
from PIL import Image

from fashion_retrieval.indexer.segment import Segmenter, masks_from_logits


def test_masks_from_logits_splits_classes():
    logits = np.zeros((3, 4, 4))   # 3 classes, 4x4
    logits[0] = 1.0                # class 0 (background) wins everywhere
    logits[1, :2, :] = 5.0         # class 1 wins on the top half
    id2label = {0: "unlabelled", 1: "shirt, blouse", 2: "pants"}
    masks = masks_from_logits(logits, id2label, min_area_frac=0.01)
    assert len(masks) == 1
    assert masks[0][0] == "shirt, blouse"
    assert masks[0][1].sum() == 8


def test_masks_from_logits_drops_background():
    logits = np.zeros((2, 4, 4)); logits[0] = 1.0
    assert masks_from_logits(logits, {0: "unlabelled", 1: "pants"}, 0.01) == []


def test_masks_from_logits_drops_specks():
    logits = np.zeros((2, 10, 10)); logits[0] = 1.0
    logits[1, 0, 0] = 5.0          # 1 pixel of 100 = 1%
    assert masks_from_logits(logits, {0: "unlabelled", 1: "pants"}, 0.05) == []


@pytest.fixture(scope="module")
def seg():
    return Segmenter()


def test_segmenter_returns_masks_at_image_resolution(seg):
    img = Image.new("RGB", (300, 400), (120, 120, 120))
    for _, mask in seg.segment(img):
        assert mask.shape == (400, 300)


def test_segmenter_labels_are_from_the_fashionpedia_space(seg):
    assert "shirt, blouse" in seg.id2label.values()
    assert "pants" in seg.id2label.values()
    assert len(seg.id2label) == 47
