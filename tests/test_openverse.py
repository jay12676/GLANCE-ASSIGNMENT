from fashion_retrieval.indexer.openverse import build_search_url, parse_results


def test_url_requests_only_permissive_licenses():
    url = build_search_url("person in park", page=1, page_size=20)
    assert "license=cc0%2Cby" in url or "license=cc0,by" in url
    assert "q=person+in+park" in url or "q=person%20in%20park" in url


def test_url_paginates():
    assert "page=3" in build_search_url("x", page=3, page_size=20)


def test_parse_keeps_attribution():
    payload = {"results": [{
        "id": "abc", "url": "https://example.com/a.jpg", "title": "A person",
        "license": "by", "license_version": "2.0", "creator": "Jane",
        "foreign_landing_url": "https://example.com/page",
    }]}
    refs = parse_results(payload, bucket="park")
    assert len(refs) == 1
    r = refs[0]
    assert r.image_id == "openverse_abc"
    assert r.bucket == "park"
    assert r.attribution["license"] == "by"
    assert r.attribution["creator"] == "Jane"


def test_parse_skips_results_without_a_url():
    payload = {"results": [{"id": "a", "license": "by"},
                           {"id": "b", "url": "https://x/b.jpg", "license": "cc0"}]}
    assert len(parse_results(payload, bucket="home")) == 1


def test_parse_handles_empty_payload():
    assert parse_results({"results": []}, bucket="office") == []
