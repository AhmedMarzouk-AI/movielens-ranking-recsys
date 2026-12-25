"""Ranking metrics for one-relevant-item-per-user evaluation.

All three metrics assume exactly one relevant item per user, which is what the
leave-one-out protocol produces. They are computed on a ranked list of the top K
candidates after masking items the user already interacted with.

HR@K    - did the held-out item appear in the top K? (1 or 0)
NDCG@K  - 1 / log2(rank + 1) if the item is in the top K, else 0. With one
          relevant item this is a graded version of HR: position 1 scores 1.0,
          position 10 scores 0.29.
MRR@K   - 1 / rank if in the top K, else 0.
"""

from __future__ import annotations

import numpy as np


def rank_of_target(scores: np.ndarray, user_ids: np.ndarray, targets: np.ndarray,
                   seen: np.ndarray) -> np.ndarray:
    """Return the 1-based rank of each user's held-out item in their score row.

    `seen` is the train interaction matrix; seen items are pushed to -inf so they
    can never be recommended.
    """
    rows = scores[user_ids]
    mask = seen[user_ids]
    rows = np.where(mask.toarray() > 0, -np.inf, rows)
    target_scores = rows[np.arange(len(user_ids)), targets][:, None]
    # Rank = 1 + number of candidates scoring strictly higher.
    better = (rows > target_scores).sum(axis=1)
    return better + 1


def ranking_metrics(ranks: np.ndarray, k: int) -> dict:
    in_top = ranks <= k
    return {
        f"hr@{k}": float(in_top.mean()),
        f"ndcg@{k}": float(np.where(in_top, 1.0 / np.log2(ranks + 1), 0.0).mean()),
        f"mrr@{k}": float(np.where(in_top, 1.0 / ranks, 0.0).mean()),
        f"mean_rank": float(ranks.mean()),
        f"median_rank": float(np.median(ranks)),
    }
