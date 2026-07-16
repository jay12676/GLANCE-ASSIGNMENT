from fashion_retrieval.evaluation.label_colors import ColorLabelCache, label_crop


class FakeLLM:
    def __init__(self, color="red"):
        self.color, self.calls = color, 0

    def json(self, prompt, schema, model=None, image_b64=None):
        self.calls += 1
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
