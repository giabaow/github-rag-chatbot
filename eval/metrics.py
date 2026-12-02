"""Retrieval metrics for the RAG evaluation (pure functions, no model needed)."""


def first_relevant_rank(retrieved_files, expected_files):
    """1-based rank of the first retrieved chunk whose file is expected, or None."""
    expected = set(expected_files)
    for rank, path in enumerate(retrieved_files, start=1):
        if path in expected:
            return rank
    return None


def hit_at_k(rank, k):
    """True if a relevant chunk appears in the top k."""
    return rank is not None and rank <= k


def reciprocal_rank(rank):
    """1 / rank of the first relevant chunk, 0 if none was retrieved."""
    return 0.0 if rank is None else 1.0 / rank


def summarise(ranks, ks):
    """Hit@k for each k and mean reciprocal rank over all questions."""
    n = len(ranks)
    out = {f"hit@{k}": sum(hit_at_k(r, k) for r in ranks) / n for k in ks}
    out["mrr"] = sum(reciprocal_rank(r) for r in ranks) / n
    out["questions"] = n
    return out
