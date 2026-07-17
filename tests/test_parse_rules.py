from fashion_retrieval.retriever.parse import parse_with_rules


def test_binds_adjacent_color_to_its_garment():
    q = parse_with_rules("a person in a bright yellow raincoat")
    assert len(q.garments) == 1
    assert q.garments[0].category == "raincoat"
    assert q.garments[0].color == "yellow"


def test_binds_two_colors_to_the_right_garments():
    q = parse_with_rules("a red tie and a white shirt")
    got = {(g.category, g.color) for g in q.garments}
    assert got == {("tie", "red"), ("shirt", "white")}


def test_extracts_scene():
    q = parse_with_rules("professional business attire inside a modern office")
    assert q.scene == "office"


def test_extracts_formality():
    formal = parse_with_rules("professional business attire in an office")
    casual = parse_with_rules("casual weekend outfit for a city walk")
    assert formal.formality is not None and formal.formality > 0.7
    assert casual.formality is not None and casual.formality < 0.3


def test_park_bench_query():
    q = parse_with_rules("someone wearing a blue shirt sitting on a park bench")
    assert q.scene == "park"
    assert ("shirt", "blue") in {(g.category, g.color) for g in q.garments}


def test_garment_without_color_is_kept():
    q = parse_with_rules("a person in a jacket")
    assert q.garments[0].category == "jacket"
    assert q.garments[0].color is None


def test_records_which_parser_ran():
    assert parse_with_rules("a red shirt").parser == "rules"


def test_unknown_words_do_not_crash():
    q = parse_with_rules("xyzzy plugh frobnicate")
    assert q.garments == []
    assert q.scene is None


# --- invariants found by adversarial probing ---

def test_two_garments_of_the_same_category_both_survive():
    """Regression: the loop broke after the first match per category, so
    'a red shirt and a blue shirt' silently dropped the blue one -- losing half
    of exactly the compositional query this project exists to answer."""
    q = parse_with_rules("a red shirt and a blue shirt")
    assert len(q.garments) == 2
    assert {g.color for g in q.garments} == {"red", "blue"}


def test_garments_come_out_in_query_order():
    """Regression: slots were ordered by _GARMENTS word length, not by where
    they appear in the query."""
    q = parse_with_rules("a red tie and a white shirt")
    assert [g.category for g in q.garments] == ["tie", "shirt"]


def test_scene_picks_the_best_match_not_the_first_declared():
    """Regression: next(...) returned the first scene in dict order, so a query
    mentioning street twice still resolved to office because office is declared
    first in _SCENES."""
    q = parse_with_rules("walking down a busy city street, urban sidewalk")
    assert q.scene == "street"


def test_compositional_swap_parses_distinctly():
    a = parse_with_rules("a red shirt and blue pants")
    b = parse_with_rules("a blue shirt and red pants")
    assert {(g.category, g.color) for g in a.garments} == {("shirt", "red"), ("pants", "blue")}
    assert {(g.category, g.color) for g in b.garments} == {("shirt", "blue"), ("pants", "red")}
