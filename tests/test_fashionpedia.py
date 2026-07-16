import json

import pytest

from fashion_retrieval.indexer.fashionpedia import (decode_segmentation,
                                                    load_annotations, gt_regions_for_image)


@pytest.fixture(scope="module")
def ann():
    return load_annotations()


def test_loads_all_annotated_val_images(ann):
    assert len(ann.images) == 1158
    assert len(ann.categories) == 46


def test_category_lookup_returns_names(ann):
    assert ann.categories[0] == "shirt, blouse"
    assert "pants" in ann.categories.values()


def test_no_attribute_is_a_color(ann):
    """Documents WHY colour ground truth must come from a VLM."""
    colors = {"red", "blue", "green", "yellow", "black", "white", "pink", "purple"}
    for name in ann.attributes.values():
        assert not (set(name.lower().split()) & colors), f"unexpected colour attr: {name}"


def test_groups_annotations_by_image(ann):
    img_id = next(iter(ann.by_image))
    assert all(a["image_id"] == img_id for a in ann.by_image[img_id])


def test_decodes_polygon_segmentation_to_mask():
    seg = [[0, 0, 10, 0, 10, 10, 0, 10]]  # a 10x10 square
    mask = decode_segmentation(seg, height=20, width=20)
    assert mask.shape == (20, 20)
    assert mask[5, 5]
    assert not mask[15, 15]
    assert 80 <= mask.sum() <= 121


def test_gt_regions_carry_category_and_mask(ann):
    img = ann.images[0]
    regions = gt_regions_for_image(ann, img["id"])
    assert all(r.category in ann.categories.values() for r in regions)
    assert all(r.mask.shape == (img["height"], img["width"]) for r in regions)
