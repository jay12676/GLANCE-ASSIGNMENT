"""Run every system over every query family and emit the results table."""
from __future__ import annotations

import json

from fashion_retrieval import config
from fashion_retrieval.evaluation.ground_truth import (CompositionalPair, Query,
                                                       build_attribute_queries,
                                                       build_compositional_pairs, load_labels)
from fashion_retrieval.evaluation.metrics import mrr, precision_at_k

EVAL_QUERIES = [
    "A person in a bright yellow raincoat.",
    "Professional business attire inside a modern office.",
    "Someone wearing a blue shirt sitting on a park bench.",
    "Casual weekend outfit for a city walk.",
    "A red tie and a white shirt in a formal setting.",
]


def evaluate_system(retriever, queries: list[Query]) -> dict:
    if not queries:
        return {"system": retriever.name, "n_queries": 0, "p@5": 0.0, "p@10": 0.0, "mrr": 0.0}
    p5 = p10 = rr = 0.0
    for q in queries:
        ranked = retriever.rank(q.text, k=10)
        p5 += precision_at_k(ranked, q.relevant, 5)
        p10 += precision_at_k(ranked, q.relevant, 10)
        rr += mrr(ranked, q.relevant)
    n = len(queries)
    return {"system": retriever.name, "n_queries": n, "p@5": p5 / n, "p@10": p10 / n,
            "mrr": rr / n}


def compositional_accuracy(retriever, pairs: list[CompositionalPair], k: int = 5) -> dict:
    """Fraction of pairs where the image ranks in the correct query's top-k but
    NOT in the swapped query's top-k.

    Both conditions matter. Returning the image for the correct phrasing is
    easy; excluding it from the swap is what proves colour was bound to a
    garment rather than to the sentence.
    """
    if not pairs:
        return {"system": retriever.name, "n_pairs": 0, "accuracy": 0.0,
                "correct_hit_rate": 0.0, "swap_reject_rate": 0.0}
    both = hits = rejects = 0
    for p in pairs:
        in_correct = p.image_id in retriever.rank(p.correct_query, k=k)
        in_swapped = p.image_id in retriever.rank(p.swapped_query, k=k)
        hits += in_correct
        rejects += not in_swapped
        both += in_correct and not in_swapped
    n = len(pairs)
    return {"system": retriever.name, "n_pairs": n, "accuracy": both / n,
            "correct_hit_rate": hits / n, "swap_reject_rate": rejects / n}


def run_benchmark(write_figures: bool = False, max_pairs: int | None = 150) -> dict:
    from fashion_retrieval.evaluation.baselines import (DenseRetriever, PipelineRetriever,
                                                        VanillaClipRetriever)
    from fashion_retrieval.indexer.embed import Embedder
    from fashion_retrieval.indexer.store import Store
    from fashion_retrieval.retriever.search import Retriever

    labels = load_labels()
    if not labels:
        raise RuntimeError("no colour ground truth; run evaluation.label_colors.label_corpus()")

    attribute_queries = build_attribute_queries(labels)
    pairs = build_compositional_pairs(labels)
    if max_pairs and len(pairs) > max_pairs:
        # Each pair costs 2 queries x 3 systems. Cap it, and say so out loud --
        # a silent truncation reads as "we tested everything" when we did not.
        print(f"note: sampling {max_pairs} of {len(pairs)} compositional pairs")
        pairs = pairs[:max_pairs]
    print(f"{len(attribute_queries)} attribute queries | {len(pairs)} compositional pairs")

    store = Store()
    embedder = Embedder()
    llm = None
    try:
        from fashion_retrieval.llm import OpenRouterLLM
        llm = OpenRouterLLM()
    except Exception as e:
        print(f"note: LLM parser unavailable ({e}); pipeline will use rules")

    fashionclip = DenseRetriever(store, embedder, name="fashionclip_only")
    pipeline = PipelineRetriever(Retriever(store=store, embedder=embedder, llm=llm))

    records = store.get_records(store.all_image_ids())
    vanilla = VanillaClipRetriever({i: r.path for i, r in records.items()})

    systems = [vanilla, fashionclip, pipeline]
    results = {
        "attribute": [evaluate_system(s, attribute_queries) for s in systems],
        "compositional": [compositional_accuracy(s, pairs) for s in systems],
        "eval_queries": {},
        "corpus_size": len(records),
    }

    for q in EVAL_QUERIES:
        results["eval_queries"][q] = {s.name: s.rank(q, k=5) for s in systems}

    config.OUTPUTS.mkdir(parents=True, exist_ok=True)
    (config.OUTPUTS / "benchmark.json").write_text(json.dumps(results, indent=1),
                                                   encoding="utf-8")
    _print_table(results)

    if write_figures:
        from fashion_retrieval.evaluation.figures import write_all
        write_all(results, records)
    return results


def _print_table(results: dict) -> None:
    print("\n=== Attribute queries ===")
    print(f"{'system':<20} {'P@5':>8} {'P@10':>8} {'MRR':>8}")
    for r in results["attribute"]:
        print(f"{r['system']:<20} {r['p@5']:>8.3f} {r['p@10']:>8.3f} {r['mrr']:>8.3f}")
    print("\n=== Compositional (correct ranked in, swap ranked out) ===")
    print(f"{'system':<20} {'acc':>8} {'hit':>8} {'reject':>8}")
    for r in results["compositional"]:
        print(f"{r['system']:<20} {r['accuracy']:>8.3f} {r['correct_hit_rate']:>8.3f} "
              f"{r['swap_reject_rate']:>8.3f}")
