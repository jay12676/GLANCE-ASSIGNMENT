import pytest

from fashion_retrieval.evaluation.label_colors import (ColorLabelCache, LabellerUnavailable,
                                                       label_crop)


class FakeLLM:
    def __init__(self, color="red", fail=False):
        self.color, self.fail, self.calls = color, fail, 0

    def json(self, prompt, schema, model=None, image_b64=None):
        self.calls += 1
        if self.fail:
            raise RuntimeError("Error code: 402 - Insufficient credits")
        return {"color": self.color}


def _jpeg(path):
    from PIL import Image
    Image.new("RGB", (32, 32), (200, 30, 30)).save(path)
    return path


def test_label_crop_returns_a_known_color(tmp_path):
    assert label_crop(_jpeg(tmp_path / "a.jpg"), FakeLLM("red")) == "red"


def test_unknown_color_is_rejected(tmp_path):
    assert label_crop(_jpeg(tmp_path / "a.jpg"), FakeLLM("chartreuse")) is None


def test_multicolored_maps_to_none(tmp_path):
    """The labeller must be allowed to abstain -- forcing a colour onto a
    patterned garment would put noise into the ground truth itself."""
    assert label_crop(_jpeg(tmp_path / "a.jpg"), FakeLLM("multicolored")) is None


def test_cache_prevents_a_second_call(tmp_path):
    cache = ColorLabelCache(tmp_path / "c.json")
    llm = FakeLLM()
    img = _jpeg(tmp_path / "a.jpg")
    cache.get_or_label("k1", img, llm)
    cache.get_or_label("k1", img, llm)
    assert llm.calls == 1


def test_cache_persists_a_none_verdict(tmp_path):
    """An abstention is a result worth caching -- re-paying for a known
    'multicolored' on every run is money for nothing."""
    p = tmp_path / "c.json"
    img = _jpeg(tmp_path / "a.jpg")
    ColorLabelCache(p).get_or_label("k1", img, FakeLLM("multicolored"))
    llm2 = FakeLLM()
    ColorLabelCache(p).get_or_label("k1", img, llm2)
    assert llm2.calls == 0


def test_api_failure_raises_instead_of_looking_like_an_abstention(tmp_path):
    """Regression, and the most consequential bug in the project.

    label_crop swallowed every exception as None, so an OpenRouter 402 (out of
    credits) was indistinguishable from "this garment is patterned". It wrote
    2042 false abstentions and silently cut the benchmark from 751 regions to
    127 -- no error, no crash, just quietly wrong ground truth."""
    with pytest.raises(LabellerUnavailable):
        label_crop(_jpeg(tmp_path / "a.jpg"), FakeLLM(fail=True))


def test_a_real_abstention_is_still_none_not_an_error(tmp_path):
    """The other half: a genuine 'no dominant colour' must NOT raise."""
    assert label_crop(_jpeg(tmp_path / "a.jpg"), FakeLLM("multicolored")) is None
