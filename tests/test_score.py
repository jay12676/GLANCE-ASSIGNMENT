from fashion_retrieval.schema import GarmentSlot, ParsedQuery, Region
from fashion_retrieval.retriever.score import bind_score, category_matches


def region(cat, color, conf=1.0, area=0.2):
    return Region(category=cat, color=color, color_confidence=conf,
                  embedding=[0.0] * 512, bbox=(0, 0, 1, 1), area_frac=area)


def test_exact_color_and_category_match_scores_high():
    q = [GarmentSlot("shirt", "blue")]
    assert bind_score(q, [region("shirt", "blue")]) > 0.9


def test_right_garment_wrong_color_scores_low():
    q = [GarmentSlot("shirt", "blue")]
    assert bind_score(q, [region("shirt", "red")]) < 0.5


def test_compositional_swap_is_separated():
    """THE test. Same garments, same colors, different assignment."""
    correct = [region("shirt", "red"), region("pants", "blue")]
    swapped = [region("shirt", "blue"), region("pants", "red")]
    q = [GarmentSlot("shirt", "red"), GarmentSlot("pants", "blue")]
    assert bind_score(q, correct) - bind_score(q, swapped) > 0.4


def test_binding_is_order_invariant():
    q = [GarmentSlot("shirt", "red"), GarmentSlot("pants", "blue")]
    a = bind_score(q, [region("shirt", "red"), region("pants", "blue")])
    b = bind_score(q, [region("pants", "blue"), region("shirt", "red")])
    assert a == b


def test_one_region_cannot_satisfy_two_slots():
    """A single red shirt must not answer 'red shirt and red tie'."""
    q = [GarmentSlot("shirt", "red"), GarmentSlot("tie", "red")]
    one = bind_score(q, [region("shirt", "red")])
    two = bind_score(q, [region("shirt", "red"), region("tie", "red")])
    assert two > one


def test_low_color_confidence_region_is_not_penalised_as_a_mismatch():
    q = [GarmentSlot("shirt", "blue")]
    unsure = bind_score(q, [region("shirt", "red", conf=0.2)])
    wrong = bind_score(q, [region("shirt", "red", conf=1.0)])
    assert unsure > wrong


def test_colorless_slot_matches_on_category_alone():
    q = [GarmentSlot("jacket", None)]
    assert bind_score(q, [region("jacket", "green")]) > 0.9


def test_no_regions_scores_zero():
    assert bind_score([GarmentSlot("shirt", "red")], []) == 0.0


def test_no_slots_is_neutral():
    assert bind_score([], [region("shirt", "red")]) == 0.0


def test_category_synonyms_match():
    assert category_matches("shirt", "shirt, blouse")
    assert category_matches("t-shirt", "top, t-shirt, sweatshirt")
    assert not category_matches("shirt", "pants")
