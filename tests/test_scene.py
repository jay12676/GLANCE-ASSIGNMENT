import numpy as np

from fashion_retrieval.indexer.scene import classify_scene, formality_from_sims


def test_classify_scene_picks_the_argmax():
    sims = np.array([[0.1, 0.9, 0.2, 0.1, 0.0, 0.0]])
    assert classify_scene(sims, ["office", "street", "park", "home", "studio", "runway"]) \
        == ["street"]


def test_classify_scene_handles_a_batch():
    sims = np.array([[0.9, 0.1], [0.1, 0.9]])
    assert classify_scene(sims, ["office", "park"]) == ["office", "park"]


def test_formality_is_a_softmax_over_two_prompts():
    assert formality_from_sims(np.array([[0.9, 0.1]]))[0] > 0.5
    assert formality_from_sims(np.array([[0.1, 0.9]]))[0] < 0.5


def test_formality_is_bounded():
    f = formality_from_sims(np.array([[10.0, -10.0], [-10.0, 10.0]]))
    assert all(0.0 <= x <= 1.0 for x in f)
