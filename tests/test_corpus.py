from fashion_retrieval.indexer.corpus import CorpusEntry, load_manifest, save_manifest


def test_manifest_roundtrips(tmp_path):
    entries = [
        CorpusEntry(image_id="fp_1", path="a.jpg", source="fashionpedia", attribution=None),
        CorpusEntry(image_id="ov_2", path="b.jpg", source="openverse",
                    attribution={"license": "by", "creator": "Jane"}),
    ]
    p = tmp_path / "m.json"
    save_manifest(entries, p)
    got = load_manifest(p)
    assert got == entries


def test_manifest_preserves_attribution(tmp_path):
    p = tmp_path / "m.json"
    save_manifest([CorpusEntry("ov_1", "b.jpg", "openverse", {"license": "cc0"})], p)
    assert load_manifest(p)[0].attribution["license"] == "cc0"


def test_load_missing_manifest_returns_empty(tmp_path):
    assert load_manifest(tmp_path / "nope.json") == []
