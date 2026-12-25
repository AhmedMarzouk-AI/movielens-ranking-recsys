"""Tests for the ranking metric code, which is where a silent bug is easiest."""

import numpy as np
from scipy import sparse

from src.metrics import rank_of_target, ranking_metrics


def test_rank_of_target_is_one_based_and_ignores_seen_items():
    # 2 users, 4 items. User 0's target is item 2; item 0 is seen and must be masked.
    scores = np.array([[0.9, 0.1, 0.8, 0.2],
                       [0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    seen = sparse.csr_matrix(np.array([[1, 0, 0, 0], [0, 0, 0, 0]], dtype=np.float32))
    ranks = rank_of_target(scores, np.array([0, 1]), np.array([2, 3]), seen)
    assert ranks[0] == 1  # item 0 masked, nothing scores above 0.8
    assert ranks[1] == 1  # all zeros: ties count as nothing scoring strictly higher


def test_ranking_metrics_known_values():
    ranks = np.array([1, 2, 10, 11])
    m = ranking_metrics(ranks, k=10)
    assert abs(m["hr@10"] - 0.75) < 1e-9
    assert abs(m["ndcg@10"] - (1.0 + 1 / np.log2(3) + 1 / np.log2(11) + 0) / 4) < 1e-9
    assert abs(m["mrr@10"] - (1.0 + 0.5 + 0.1 + 0) / 4) < 1e-9


def test_metric_is_zero_when_nothing_is_in_top_k():
    m = ranking_metrics(np.array([500, 900]), k=10)
    assert m["hr@10"] == 0.0 and m["ndcg@10"] == 0.0 and m["mrr@10"] == 0.0
