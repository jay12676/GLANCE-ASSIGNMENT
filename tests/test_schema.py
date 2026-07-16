from fashion_retrieval.schema import Region, ImageRecord, GarmentSlot, ParsedQuery


def test_region_roundtrips_through_dict():
    r = Region(category="shirt", color="blue", color_confidence=0.8,
               embedding=[0.1] * 512, bbox=(0, 0, 10, 10), area_frac=0.25)
    assert Region.from_dict(r.to_dict()) == r


def test_image_record_holds_regions_and_scene():
    rec = ImageRecord(image_id="a1", path="data/x.jpg", source="fashionpedia",
                      regions=[], scene_embedding=[0.0] * 512, global_embedding=[0.0] * 512,
                      scene_label="park", formality=0.2, caption="a person")
    assert rec.image_id == "a1"
    assert rec.regions == []


def test_parsed_query_defaults_are_empty_not_none():
    q = ParsedQuery(raw="a red shirt")
    assert q.garments == []
    assert q.scene is None
    assert q.formality is None


def test_garment_slot_allows_color_free_garment():
    s = GarmentSlot(category="shirt", color=None)
    assert s.color is None
