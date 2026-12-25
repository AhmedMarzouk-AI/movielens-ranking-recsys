"""Run the MovieLens-1M ranking comparison end to end.

Protocol, in order:
  1. Leave-one-out split: the last positive rating per user is the test item,
     the second-to-last is the validation item.
  2. Hyperparameters (EASE lambda, ItemKNN k) are chosen on the validation item
     only, using a training matrix that excludes both the validation and test
     items.
  3. Final models are trained on everything except the test item and scored on
     the test item, ranking all 3,706 candidates with train items masked.
  4. Cold-start and popularity-bias breakdowns are computed for the best model.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import POSITIVE_THRESHOLD, leave_one_out, load_movies, load_ratings  # noqa: E402
from src.metrics import rank_of_target, ranking_metrics  # noqa: E402
from src.models import EASE, ItemKNN, MostPopular, PureSVD, RandomRecommender  # noqa: E402


def build_matrix(pos: pd.DataFrame, n_users: int, n_items: int) -> sparse.csr_matrix:
    m = sparse.csr_matrix((np.ones(len(pos), dtype=np.float32), (pos["user"], pos["item"])),
                          shape=(n_users, n_items))
    m.sum_duplicates()
    m.data[:] = 1.0
    return m


def evaluate_model(model, train: sparse.csr_matrix, users: np.ndarray, targets: np.ndarray,
                   k: int = 10) -> tuple[dict, np.ndarray]:
    t0 = time.time()
    scores = model.score()
    ranks = rank_of_target(scores, users, targets, train)
    metrics = ranking_metrics(ranks, k)
    metrics["score_seconds"] = round(time.time() - t0, 1)
    return metrics, ranks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/ml-1m")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", default="results/metrics.json")
    ap.add_argument("--tune", action="store_true", help="tune EASE lambda and ItemKNN k")
    args = ap.parse_args()

    (ROOT / "results").mkdir(parents=True, exist_ok=True)
    ratings = load_ratings(ROOT / args.data_root)
    split = leave_one_out(ratings, threshold=POSITIVE_THRESHOLD)
    n_users, n_items = split["n_users"], split["n_items"]
    audit = split["audit"]
    print(f"ratings {audit['ratings']:,}  users {audit['users']:,}  items {audit['items']:,}  "
          f"positives {audit['positive_ratings']:,}  eval users {audit['users_with_test']:,}")

    pos = ratings[ratings["rating"] >= POSITIVE_THRESHOLD].sort_values(["user", "timestamp"])
    test_rows = pos.groupby("user").tail(1)
    rest = pos.drop(test_rows.index)
    val_rows = rest.groupby("user").tail(1)
    train_wo_val = rest.drop(val_rows.index)

    test_items = test_rows.set_index("user")["item"]
    val_items = val_rows.set_index("user")["item"]
    users = np.array(sorted(test_items.index.tolist()))
    targets = test_items.loc[users].to_numpy()
    val_users = np.array(sorted(val_items.index.tolist()))
    val_targets = val_items.loc[val_users].to_numpy()

    train_full = build_matrix(rest, n_users, n_items)          # for final evaluation
    train_tune = build_matrix(train_wo_val, n_users, n_items)  # for hyperparameter choice

    results = {"dataset": "MovieLens-1M (GroupLens)", "audit": audit, "k": args.k,
               "protocol": "leave-one-out, last positive as test, full 3706-item ranking, "
                           "train items masked", "tuning": {}, "models": {}}

    if args.tune:
        tune_rows = []
        for lam in (50.0, 200.0, 800.0):
            model = EASE(lam=lam).fit(train_tune)
            ranks = rank_of_target(model.score(), val_users, val_targets, train_tune)
            m = ranking_metrics(ranks, args.k)
            tune_rows.append({"lam": lam, **m})
            print(f"tune EASE lam={lam:6.0f}  NDCG@{args.k} {m[f'ndcg@{args.k}']:.4f}")
        best_lam = max(tune_rows, key=lambda r: r[f"ndcg@{args.k}"])["lam"]
        results["tuning"]["ease"] = {"grid": tune_rows, "chosen_lambda": best_lam}

        knn_rows = []
        for k in (50, 200):
            model = ItemKNN(k=k).fit(train_tune)
            ranks = rank_of_target(model.score(), val_users, val_targets, train_tune)
            m = ranking_metrics(ranks, args.k)
            knn_rows.append({"k": k, **m})
            print(f"tune ItemKNN k={k:4d}  NDCG@{args.k} {m[f'ndcg@{args.k}']:.4f}")
        best_k = max(knn_rows, key=lambda r: r[f"ndcg@{args.k}"])["k"]
        results["tuning"]["item_knn"] = {"grid": knn_rows, "chosen_k": best_k}
    else:
        best_lam, best_k = 200.0, 200

    models = [
        RandomRecommender(seed=0),
        MostPopular(),
        ItemKNN(k=best_k),
        PureSVD(n_factors=64),
        EASE(lam=best_lam),
    ]
    for model in models:
        t0 = time.time()
        model.fit(train_full)
        fit_s = time.time() - t0
        metrics, ranks = evaluate_model(model, train_full, users, targets, k=args.k)
        metrics["fit_seconds"] = round(fit_s, 1)
        results["models"][model.name] = metrics
        print(f"{model.name:16s} HR@{args.k} {metrics[f'hr@{args.k}']:.4f}  "
              f"NDCG@{args.k} {metrics[f'ndcg@{args.k}']:.4f}  "
              f"MRR {metrics[f'mrr@{args.k}']:.4f}  median rank {metrics['median_rank']:.0f}  "
              f"(fit {fit_s:.1f}s)")
        del metrics, ranks

    # --- cold start: does the best model work for items with little data? ---
    item_counts = np.asarray(train_full.sum(axis=0)).ravel()
    best_name = max(results["models"], key=lambda n: results["models"][n][f"ndcg@{args.k}"])
    best = [m for m in models if m.name == best_name][0]
    scores = best.score()
    ranks = rank_of_target(scores, users, targets, train_full)
    buckets = [(0, 4, "<5 train interactions"), (5, 19, "5-19"), (20, 99, "20-99"),
               (100, 10**9, "100+")]
    cold = []
    for lo, hi, label in buckets:
        mask = (item_counts[targets] >= lo) & (item_counts[targets] <= hi)
        if mask.sum() == 0:
            continue
        m = ranking_metrics(ranks[mask], args.k)
        cold.append({"bucket": label, "n_users": int(mask.sum()), **m})
        print(f"cold start {label:24s} n={mask.sum():5d} NDCG@{args.k} {m[f'ndcg@{args.k}']:.4f}")
    results["cold_start"] = {"model": best_name, "buckets": cold}

    # --- popularity bias: what fraction of top-10 slots go to the top 1% of items? ---
    pop = np.asarray(train_full.sum(axis=0)).ravel()
    top1pct = np.argsort(-pop)[: max(1, int(0.01 * n_items))]
    top10 = np.argpartition(-scores[users], args.k, axis=1)[:, :args.k]
    share = float(np.isin(top10, top1pct).mean())
    distinct = int(len(np.unique(top10)))
    results["popularity_bias"] = {
        "model": best_name,
        "share_of_top10_from_top1pct_popular_items": share,
        "distinct_items_recommended": distinct,
        "catalogue_size": int(n_items),
        "share_of_catalogue_recommended": distinct / n_items,
    }
    print(f"popularity bias: {share:.2%} of top-{args.k} slots are top-1% popular items; "
          f"{distinct}/{n_items} distinct items recommended")

    with open(ROOT / args.out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"wrote {ROOT / args.out}")


if __name__ == "__main__":
    main()
