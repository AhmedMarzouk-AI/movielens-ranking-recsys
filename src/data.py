"""MovieLens-1M loading and the leave-one-out split.

Dataset: MovieLens 1M (GroupLens), 1,000,209 ratings, 6,040 users, 3,706 movies,
ratings 1-5. Downloaded from https://files.grouplens.org/datasets/movielens/ml-1m.zip

Split protocol (the one used by NCF and most ranking papers, so the numbers are
comparable to published work):
  - A positive interaction is a rating >= 4.
  - For each user, the most recent positive interaction is held out as the test
    item. The model never sees it.
  - Evaluation ranks all 3,706 items for that user and asks where the held-out
    item lands. Items the user already interacted with in train are masked out,
    because recommending them again is not a useful recommendation.

This is a hard protocol: 3,706 candidates per user, one correct answer.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

POSITIVE_THRESHOLD = 4


def load_ratings(root: str | Path) -> pd.DataFrame:
    """Read ratings.dat and map user/movie ids to contiguous indices."""
    path = Path(root) / "ratings.dat"
    df = pd.read_csv(path, sep="::", engine="python", header=None,
                     names=["user_id", "movie_id", "rating", "timestamp"])
    df["user"] = pd.factorize(df["user_id"])[0]
    df["item"] = pd.factorize(df["movie_id"])[0]
    return df.sort_values(["user", "timestamp"], kind="stable")


def load_movies(root: str | Path) -> pd.DataFrame:
    path = Path(root) / "movies.dat"
    return pd.read_csv(path, sep="::", engine="python", header=None,
                       names=["movie_id", "title", "genres"], encoding="latin-1")


def leave_one_out(df: pd.DataFrame, threshold: int = POSITIVE_THRESHOLD) -> dict:
    """Build the train matrix and the held-out test item per user.

    Users with no positive rating are dropped from evaluation: there is nothing
    to rank. That count is reported so the protocol is not silently shrinking
    the population.
    """
    pos = df[df["rating"] >= threshold].copy()
    test_rows = pos.groupby("user").tail(1)
    train_pos = pos.drop(test_rows.index)

    n_users = int(df["user"].max()) + 1
    n_items = int(df["item"].max()) + 1

    train_mat = sparse.csr_matrix(
        (np.ones(len(train_pos), dtype=np.float32), (train_pos["user"], train_pos["item"])),
        shape=(n_users, n_items))
    train_mat.sum_duplicates()
    train_mat.data[:] = 1.0  # implicit: one interaction per (user, item)

    test_items = test_rows.set_index("user")["item"]
    eval_users = np.array(sorted(test_items.index.tolist()))

    audit = {
        "ratings": int(len(df)),
        "users": int(df["user_id"].nunique()),
        "items": int(df["movie_id"].nunique()),
        "positive_threshold": threshold,
        "positive_ratings": int(len(pos)),
        "users_with_test": int(len(eval_users)),
        "users_dropped_no_positive": int(n_users - len(eval_users)),
        "train_interactions": int(train_mat.nnz),
        "density": float(train_mat.nnz / (n_users * n_items)),
    }
    return {"train": train_mat, "test_items": test_items, "eval_users": eval_users,
            "n_users": n_users, "n_items": n_items, "audit": audit,
            "train_pos": train_pos, "movies": None}
