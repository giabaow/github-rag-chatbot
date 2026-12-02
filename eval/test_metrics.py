from eval.metrics import first_relevant_rank, hit_at_k, reciprocal_rank, summarise


def test_first_relevant_rank():
    assert first_relevant_rank(["a.py", "b.py", "c.py"], ["b.py"]) == 2
    assert first_relevant_rank(["a.py"], ["z.py"]) is None


def test_hit_and_reciprocal_rank():
    assert hit_at_k(3, 3) and not hit_at_k(4, 3) and not hit_at_k(None, 10)
    assert reciprocal_rank(4) == 0.25 and reciprocal_rank(None) == 0.0


def test_summarise():
    s = summarise([1, 2, None, 5], [1, 3, 5])
    assert s["hit@1"] == 0.25 and s["hit@3"] == 0.5 and s["hit@5"] == 0.75
    assert abs(s["mrr"] - (1 + 0.5 + 0 + 0.2) / 4) < 1e-9
