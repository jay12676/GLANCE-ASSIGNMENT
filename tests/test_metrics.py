import pytest

from fashion_retrieval.evaluation.metrics import mrr, precision_at_k, recall_at_k


def test_precision_at_k_counts_relevant_in_the_top_k():
    assert precision_at_k(["a", "b", "c", "d"], {"a", "c"}, k=4) == 0.5


def test_precision_at_k_truncates_to_k():
    assert precision_at_k(["a", "b", "c"], {"a"}, k=1) == 1.0
    assert precision_at_k(["b", "a"], {"a"}, k=1) == 0.0


def test_precision_with_no_relevant_items_is_zero():
    assert precision_at_k(["a", "b"], set(), k=2) == 0.0


def test_precision_with_fewer_results_than_k_divides_by_k():
    """Returning 1 correct result out of a possible 5 is not perfect precision."""
    assert precision_at_k(["a"], {"a"}, k=5) == pytest.approx(0.2)


def test_mrr_uses_the_first_relevant_rank():
    assert mrr(["x", "a", "y"], {"a"}) == pytest.approx(0.5)
    assert mrr(["a"], {"a"}) == 1.0


def test_mrr_is_zero_when_nothing_relevant_is_returned():
    assert mrr(["x", "y"], {"a"}) == 0.0


def test_recall_at_k():
    assert recall_at_k(["a", "b"], {"a", "c"}, k=2) == 0.5


def test_recall_with_empty_ground_truth_is_zero():
    assert recall_at_k(["a"], set(), k=1) == 0.0
