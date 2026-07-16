import json

from fashion_retrieval.indexer.caption import CaptionCache, caption_image


class FakeLLM:
    def __init__(self, text="a person in a red shirt", fail=False):
        self.text, self.fail, self.calls = text, fail, 0

    def json(self, prompt, schema, model=None, image_b64=None):
        self.calls += 1
        if self.fail:
            raise RuntimeError("boom")
        return {"caption": self.text}


def test_caption_returns_text(tmp_path):
    img = tmp_path / "a.jpg"
    _write_jpeg(img)
    assert caption_image(img, FakeLLM()) == "a person in a red shirt"


def test_caption_returns_none_on_failure(tmp_path):
    img = tmp_path / "a.jpg"
    _write_jpeg(img)
    assert caption_image(img, FakeLLM(fail=True)) is None


def test_cache_avoids_a_second_api_call(tmp_path):
    cache = CaptionCache(tmp_path / "c.json")
    llm = FakeLLM()
    img = tmp_path / "a.jpg"
    _write_jpeg(img)
    a = cache.get_or_caption("id1", img, llm)
    b = cache.get_or_caption("id1", img, llm)
    assert a == b
    assert llm.calls == 1  # captioning costs money; never pay twice


def test_cache_persists_across_instances(tmp_path):
    p = tmp_path / "c.json"
    img = tmp_path / "a.jpg"
    _write_jpeg(img)
    CaptionCache(p).get_or_caption("id1", img, FakeLLM())
    llm2 = FakeLLM()
    CaptionCache(p).get_or_caption("id1", img, llm2)
    assert llm2.calls == 0


def _write_jpeg(path):
    from PIL import Image
    Image.new("RGB", (32, 32), (200, 30, 30)).save(path)
