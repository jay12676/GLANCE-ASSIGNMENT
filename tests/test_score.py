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


# --- invariants found by adversarial probing; each locks in a real fix ---

def test_neighbour_colour_beats_abstention():
    """Regression: _NEIGHBOUR_CREDIT sat below _UNSURE_CREDIT, so a region
    confidently read as 'navy' scored WORSE for a 'blue' query than a region
    we could not name at all -- punishing the model for knowing something."""
    q = [GarmentSlot("shirt", "blue")]
    neighbour = bind_score(q, [region("shirt", "navy", conf=1.0)])
    abstain = bind_score(q, [region("shirt", None, conf=0.0)])
    wrong = bind_score(q, [region("shirt", "yellow", conf=1.0)])
    assert neighbour > abstain > wrong


def test_colour_neighbours_are_symmetric():
    """Regression: the map was hand-written per-key, so black/white/teal/olive
    had no neighbours at all. Confusability is mutual -- if shading turns blue
    into navy, it turns navy into blue."""
    from fashion_retrieval.retriever.score import _COLOR_NEIGHBOURS
    for colour, neighbours in _COLOR_NEIGHBOURS.items():
        for other in neighbours:
            assert colour in _COLOR_NEIGHBOURS[other], f"{colour}->{other} not mutual"


def test_black_query_credits_a_navy_region():
    """Regression: 'black' had no neighbour entry, yet black<->navy under
    shading is exactly the drift this mechanism exists to absorb -- and black
    is among the most common fashion queries."""
    q = [GarmentSlot("coat", "black")]
    navy = bind_score(q, [region("coat", "navy", conf=1.0)])
    unrelated = bind_score(q, [region("coat", "yellow", conf=1.0)])
    assert navy > unrelated


def test_uses_the_configured_purity_threshold():
    """Regression: the abstention gate hardcoded 0.35 while config defined the
    same number, so tuning config would silently not apply."""
    from fashion_retrieval import config
    q = [GarmentSlot("shirt", "blue")]
    below = bind_score(q, [region("shirt", "red", conf=config.COLOR_PURITY_MIN - 0.01)])
    above = bind_score(q, [region("shirt", "red", conf=config.COLOR_PURITY_MIN + 0.01)])
    assert below > above  # below the gate we abstain; above it we count the mismatch


def test_extra_regions_do_not_dilute_the_score():
    """A real image has many garments; a query names one. The others must not
    drag the average down."""
    q = [GarmentSlot("shirt", "red")]
    alone = bind_score(q, [region("shirt", "red")])
    crowded = bind_score(q, [region("shirt", "red"), region("pants", "blue"),
                             region("shoe", "black"), region("bag", "brown")])
    assert alone == crowded == 1.0


def test_picks_the_best_region_among_competitors():
    q = [GarmentSlot("shirt", "red")]
    assert bind_score(q, [region("shirt", "green"), region("shirt", "blue"),
                          region("shirt", "red")]) == 1.0


def test_score_never_leaves_the_unit_interval():
    import random
    rng = random.Random(0)
    colours = [None, "red", "blue", "navy", "black", "yellow", "maroon"]
    cats = ["shirt", "pants", "tie", "coat"]
    for _ in range(2000):
        slots = [GarmentSlot(rng.choice(cats), rng.choice(colours))
                 for _ in range(rng.randint(0, 4))]
        regions = [region(rng.choice(cats), rng.choice(colours), conf=rng.random())
                   for _ in range(rng.randint(0, 5))]
        assert 0.0 <= bind_score(slots, regions) <= 1.0
