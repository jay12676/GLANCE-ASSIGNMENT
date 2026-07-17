import pytest

from fashion_retrieval.retriever.parse import parse_query
from fashion_retrieval.schema import ParsedQuery


class FakeLLM:
    def __init__(self, payload=None, fail=False):
        self.payload, self.fail, self.calls = payload, fail, 0

    def json(self, prompt, schema, model=None):
        self.calls += 1
        if self.fail:
            raise RuntimeError("api down")
        return self.payload


def test_uses_llm_result_when_available():
    llm = FakeLLM({"garments": [{"category": "tie", "color": "red"},
                                {"category": "shirt", "color": "white"}],
                   "scene": "office", "formality": 0.9})
    q = parse_query("a red tie and a white shirt in a formal setting", llm=llm)
    assert q.parser == "llm"
    assert {(g.category, g.color) for g in q.garments} == {("tie", "red"), ("shirt", "white")}
    assert q.scene == "office"
    assert q.formality == 0.9


def test_falls_back_to_rules_when_llm_raises():
    llm = FakeLLM(fail=True)
    q = parse_query("a bright yellow raincoat", llm=llm)
    assert q.parser == "rules"
    assert q.garments[0].color == "yellow"


def test_falls_back_when_llm_returns_garbage():
    q = parse_query("a bright yellow raincoat", llm=FakeLLM({"nonsense": True}))
    assert q.parser == "rules"
    assert q.garments[0].category == "raincoat"


def test_falls_back_when_llm_is_none():
    q = parse_query("a blue shirt", llm=None)
    assert q.parser == "rules"


def test_normalises_unknown_color_to_none():
    llm = FakeLLM({"garments": [{"category": "shirt", "color": "chartreuse"}],
                   "scene": None, "formality": None})
    q = parse_query("a chartreuse shirt", llm=llm)
    assert q.garments[0].color is None  # unknown colour must not fabricate a match


def test_clamps_formality_into_range():
    llm = FakeLLM({"garments": [], "scene": None, "formality": 5.0})
    assert parse_query("x", llm=llm).formality == 1.0


def test_accepts_every_scene_the_index_uses():
    """Regression: _validate whitelisted against _SCENES (the rule parser's
    keyword table, 5 entries) while the LLM schema and the index both use
    config.SCENE_NAMES (6, including 'runway'). The LLM was told runway was
    legal, returned it, and had it silently dropped."""
    from fashion_retrieval import config
    for scene in config.SCENE_NAMES:
        llm = FakeLLM({"garments": [], "scene": scene, "formality": None})
        assert parse_query("x", llm=llm).scene == scene, f"{scene} was dropped"


def test_rejects_a_scene_outside_the_index_vocabulary():
    llm = FakeLLM({"garments": [], "scene": "underwater", "formality": None})
    assert parse_query("x", llm=llm).scene is None
