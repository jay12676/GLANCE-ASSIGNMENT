from fashion_retrieval.evaluation.benchmark import compositional_accuracy, evaluate_system
from fashion_retrieval.evaluation.ground_truth import CompositionalPair, Query


class FakeRetriever:
    name = "fake"

    def __init__(self, ranking):
        self.ranking = ranking

    def rank(self, query, k=10):
        return self.ranking.get(query, [])[:k]


def test_evaluate_system_reports_p_at_k_and_mrr():
    queries = [Query(text="a blue shirt", relevant={"img1"}, kind="attribute")]
    r = FakeRetriever({"a blue shirt": ["img1", "img2", "img3", "img4", "img5"]})
    res = evaluate_system(r, queries)
    assert res["p@5"] == 0.2   # 1 relevant of 5 slots
    assert res["mrr"] == 1.0
    assert res["n_queries"] == 1


def test_evaluate_system_averages_over_queries():
    queries = [Query("q1", {"a"}, "attribute"), Query("q2", {"b"}, "attribute")]
    r = FakeRetriever({"q1": ["a"], "q2": ["z"]})
    assert evaluate_system(r, queries)["mrr"] == 0.5


def test_compositional_accuracy_rewards_ranking_correct_above_swap():
    pairs = [CompositionalPair("img1", "a red shirt and blue pants",
                               "a blue shirt and red pants", ("shirt", "red"),
                               ("pants", "blue"))]
    good = FakeRetriever({"a red shirt and blue pants": ["img1"],
                          "a blue shirt and red pants": ["other"]})
    assert compositional_accuracy(good, pairs)["accuracy"] == 1.0


def test_compositional_accuracy_punishes_indifference():
    """A model that returns the same image for both phrasings has not bound
    anything -- this is precisely the vanilla-CLIP failure mode."""
    pairs = [CompositionalPair("img1", "a red shirt and blue pants",
                               "a blue shirt and red pants", ("shirt", "red"),
                               ("pants", "blue"))]
    blind = FakeRetriever({"a red shirt and blue pants": ["img1"],
                           "a blue shirt and red pants": ["img1"]})
    assert blind.rank("a red shirt and blue pants")[0] == "img1"
    assert compositional_accuracy(blind, pairs)["accuracy"] == 0.0


def test_compositional_accuracy_is_not_gamed_by_returning_nothing():
    """Rejecting the swap is only half the job -- a system that returns nothing
    rejects every swap and must still score zero."""
    pairs = [CompositionalPair("img1", "a red shirt and blue pants",
                               "a blue shirt and red pants", ("shirt", "red"),
                               ("pants", "blue"))]
    silent = FakeRetriever({})
    res = compositional_accuracy(silent, pairs)
    assert res["swap_reject_rate"] == 1.0
    assert res["accuracy"] == 0.0


def test_compositional_accuracy_with_no_pairs():
    assert compositional_accuracy(FakeRetriever({}), [])["accuracy"] == 0.0
