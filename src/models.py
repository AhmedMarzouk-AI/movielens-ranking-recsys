"""Recommenders, from the dumbest possible baseline to a closed-form linear model.

Every model exposes fit(train_matrix) and score() -> dense (n_users, n_items)
float32 array. Keeping the interface identical is what makes the comparison fair:
same train matrix, same candidates, same metric.

The four models exist to answer four different questions:

  Random         - the floor. If a model cannot beat random by a wide margin,
                   something is wrong with the evaluation, not the model.
  MostPopular    - how much of the task is just "recommend what everyone
                   watched"? On MovieLens this is a surprisingly strong
                   baseline and most published gains are measured against it.
  ItemKNN        - collaborative filtering with no learned parameters: cosine
                   similarity between item vectors, score = sum of similarities
                   to the user's items.
  EASE           - a closed-form linear autoencoder (Steck 2019). One matrix
                   inversion, no gradient descent, and on standard benchmarks it
                   beats neural models that cost 100x more to train.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse


class RandomRecommender:
    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def fit(self, train: sparse.csr_matrix) -> "RandomRecommender":
        self.shape = train.shape
        return self

    def score(self) -> np.ndarray:
        return self.rng.random(self.shape, dtype=np.float32)


class MostPopular:
    name = "most_popular"

    def fit(self, train: sparse.csr_matrix) -> "MostPopular":
        self.pop = np.asarray(train.sum(axis=0)).ravel().astype(np.float32)
        self.n_users = train.shape[0]
        return self

    def score(self) -> np.ndarray:
        return np.tile(self.pop, (self.n_users, 1))


class ItemKNN:
    """Item-item cosine similarity, top-k neighbours kept per item."""

    name = "item_knn_cosine"

    def __init__(self, k: int = 200, shrink: float = 100.0):
        self.k = k
        self.shrink = shrink

    def fit(self, train: sparse.csr_matrix) -> "ItemKNN":
        self.train = train.tocsr().astype(np.float32)
        X = self.train.T.tocsr()  # items x users
        norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
        norms[norms == 0] = 1.0
        # Cosine similarity with shrinkage: sim = co / (sqrt(n_i * n_j) + shrink)
        co = (X @ X.T).toarray()
        denom = np.outer(norms, norms) + self.shrink
        sim = co / denom
        np.fill_diagonal(sim, 0.0)
        # Keep only the k strongest neighbours per item to bound cost and noise.
        if self.k < sim.shape[1]:
            idx = np.argpartition(-sim, self.k, axis=1)[:, :self.k]
            mask = np.zeros_like(sim, dtype=bool)
            np.put_along_axis(mask, idx, True, axis=1)
            sim = np.where(mask, sim, 0.0)
        self.sim = sim.astype(np.float32)
        return self

    def score(self) -> np.ndarray:
        return (self.train @ self.sim).astype(np.float32)


class EASE:
    """Embarrassingly Shallow AutoEncoder: B = I - P * diag(1/diag(P)).

    P = (X^T X + lambda I)^-1. The closed form is the whole model: no epochs, no
    learning rate, no validation curve. lambda is chosen on a validation split,
    never on the test item.
    """

    name = "ease"

    def __init__(self, lam: float = 200.0):
        self.lam = lam

    def fit(self, train: sparse.csr_matrix) -> "EASE":
        self.train = train.tocsr().astype(np.float32)
        G = (self.train.T @ self.train).toarray().astype(np.float64)
        G[np.diag_indices_from(G)] += self.lam
        P = np.linalg.inv(G)
        B = P / (-np.diag(P)[None, :])
        np.fill_diagonal(B, 0.0)
        self.B = B.astype(np.float32)
        return self

    def score(self) -> np.ndarray:
        return (self.train @ self.B).astype(np.float32)


class PureSVD:
    """Truncated SVD on the interaction matrix: the classic latent factor model.

    Kept because it is the cheapest way to show what a low-rank assumption buys
    and where it stops helping: the factors are dense and cannot represent a
    niche item that only a few users rated.
    """

    name = "pure_svd"

    def __init__(self, n_factors: int = 64, seed: int = 0):
        self.n_factors = n_factors
        self.seed = seed

    def fit(self, train: sparse.csr_matrix) -> "PureSVD":
        from scipy.sparse.linalg import svds
        X = train.tocsr().astype(np.float32)
        k = min(self.n_factors, min(X.shape) - 1)
        u, s, vt = svds(X, k=k, random_state=self.seed)
        order = np.argsort(-s)
        self.user_factors = (u[:, order] * s[order]).astype(np.float32)
        self.item_factors = vt[order].T.astype(np.float32)
        return self

    def score(self) -> np.ndarray:
        return (self.user_factors @ self.item_factors.T).astype(np.float32)
