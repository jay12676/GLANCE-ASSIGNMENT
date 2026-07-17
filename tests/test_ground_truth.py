from fashion_retrieval.evaluation.ground_truth import (build_attribute_queries,
                                                       build_compositional_pairs, simple_name)


def test_simple_name_takes_the_first_synonym():
    assert simple_name("shirt, blouse") == "shirt"
    assert simple_name("top, t-shirt, sweatshirt") == "top"
    assert simple_name("pants") == "pants"


def test_attribute_query_groups_images_by_color_and_garment():
    labels = {
        "img1": [{"category": "shirt, blouse", "color": "blue", "area_frac": 0.3}],
        "img2": [{"category": "shirt, blouse", "color": "blue", "area_frac": 0.3}],
        "img3": [{"category": "shirt, blouse", "color": "red", "area_frac": 0.3}],
    }
    qs = build_attribute_queries(labels, min_support=2)
    blue = next(q for q in qs if q.text == "a blue shirt")
    assert blue.relevant == {"img1", "img2"}


def test_attribute_queries_respect_min_support():
    labels = {"img1": [{"category": "pants", "color": "olive", "area_frac": 0.3}]}
    assert build_attribute_queries(labels, min_support=2) == []


def test_compositional_pair_needs_two_distinct_colors():
    labels = {"img1": [{"category": "shirt, blouse", "color": "red", "area_frac": 0.3},
                       {"category": "pants", "color": "blue", "area_frac": 0.3}]}
    pairs = build_compositional_pairs(labels)
    assert len(pairs) == 1
    p = pairs[0]
    assert p.correct_query == "a red shirt and blue pants"
    assert p.swapped_query == "a blue shirt and red pants"
    assert p.image_id == "img1"


def test_no_pair_when_both_garments_share_a_color():
    """A swap of identical colours is the same sentence -- it tests nothing."""
    labels = {"img1": [{"category": "shirt, blouse", "color": "red", "area_frac": 0.3},
                       {"category": "pants", "color": "red", "area_frac": 0.3}]}
    assert build_compositional_pairs(labels) == []


def test_no_pair_from_a_single_garment():
    labels = {"img1": [{"category": "shirt, blouse", "color": "red", "area_frac": 0.3}]}
    assert build_compositional_pairs(labels) == []


def test_pairs_skip_tiny_regions():
    labels = {"img1": [{"category": "shirt, blouse", "color": "red", "area_frac": 0.3},
                       {"category": "pants", "color": "blue", "area_frac": 0.001}]}
    assert build_compositional_pairs(labels, min_area_frac=0.02) == []


def test_swapped_query_uses_the_same_words_as_the_correct_one():
    """The whole point: both queries are the same bag of words, so only a system
    that binds colour to garment can tell them apart."""
    labels = {"img1": [{"category": "shirt, blouse", "color": "red", "area_frac": 0.3},
                       {"category": "pants", "color": "blue", "area_frac": 0.3}]}
    p = build_compositional_pairs(labels)[0]
    assert sorted(p.correct_query.split()) == sorted(p.swapped_query.split())
    assert p.correct_query != p.swapped_query
