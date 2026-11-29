import numpy as np

from dasmind.generate import SamplingParams, find_draft, token_distribution


def test_find_draft_prefers_longest_recent_match():
    h = [1, 2, 3, 4, 9, 9, 1, 2, 3, 5, 7, 1, 2, 3]
    assert find_draft(h, 3) == [5, 7, 1]  # most recent earlier occurrence of [1, 2, 3]
    assert find_draft([1, 2, 3], 3) == []
    assert find_draft(h, 0) == []


def test_token_distribution_truncation():
    lg = np.log(np.array([0.5, 0.3, 0.15, 0.05], dtype=np.float32))
    ids, p = token_distribution(lg, SamplingParams(temperature=1.0, top_k=0, top_p=0.8), [])
    assert ids.tolist() == [0, 1] and np.isclose(p.sum(), 1) and np.isclose(p[0], 0.5 / 0.8)
    ids, p = token_distribution(lg, SamplingParams(temperature=1.0, top_k=3, top_p=1.0, min_p=0.5), [])
    assert ids.tolist() == [0, 1]
    ids, p = token_distribution(lg, SamplingParams(temperature=0), [])
    assert ids.tolist() == [0] and p.tolist() == [1.0]


def test_penalties_apply_once_per_token():
    lg = np.array([2.0, 1.9, -1.0], dtype=np.float32)
    sp = SamplingParams(temperature=0, repetition_penalty=2.0)
    ids, _ = token_distribution(lg, sp, [0, 0, 0])
    assert ids.tolist() == [1]
