from fashion_retrieval.evaluation.figures import comparison_chart, result_grid


def _img(path, color=(200, 30, 30)):
    from PIL import Image
    Image.new("RGB", (64, 64), color).save(path)
    return str(path)


def test_result_grid_writes_a_file(tmp_path):
    paths = [_img(tmp_path / f"{i}.jpg") for i in range(3)]
    out = result_grid("a red shirt", paths, tmp_path / "grid.png")
    assert out.exists()


def test_result_grid_handles_fewer_images_than_slots(tmp_path):
    out = result_grid("q", [_img(tmp_path / "a.jpg")], tmp_path / "g.png", cols=5)
    assert out.exists()


def test_result_grid_with_no_images_still_writes(tmp_path):
    assert result_grid("q", [], tmp_path / "g.png").exists()


def test_comparison_chart_writes_a_file(tmp_path):
    results = {"compositional": [
        {"system": "vanilla_clip", "accuracy": 0.1},
        {"system": "fashionclip_only", "accuracy": 0.2},
        {"system": "full_pipeline", "accuracy": 0.7},
    ]}
    assert comparison_chart(results, tmp_path / "c.png").exists()
