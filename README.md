# Ranking movies: five recommenders, one honest leaderboard

A recommender-system comparison on MovieLens-1M, from a random baseline to a
closed-form linear model, evaluated by full-catalogue ranking with one held-out
item per user.

**Headline:** **EASE** reaches **NDCG@10 0.0525 / HR@10 0.107 / median rank 142**
over 3,706 candidates, against **0.0195 NDCG@10** for most-popular and **0.0010**
for random. EASE is a single matrix inversion: 4.7 seconds of training on one CPU
core, no epochs, no gradient descent.

| Model | HR@10 | NDCG@10 | MRR@10 | Median rank | Fit time |
|---|---|---|---|---|---|
| Random | 0.0017 | 0.0010 | 0.0007 | 1770 | 0.0 s |
| Most popular | 0.0409 | 0.0195 | 0.0131 | 371 | 0.0 s |
| Item-item cosine kNN (k=200) | 0.0588 | 0.0296 | 0.0208 | 266 | 0.9 s |
| Pure SVD (64 factors) | 0.0936 | 0.0470 | 0.0330 | 154 | 0.6 s |
| **EASE (lambda=200)** | **0.1068** | **0.0525** | **0.0364** | **142** | 4.7 s |

Every number comes from `scripts/run_all.py` and is written to
`results/metrics.json`.

## The problem

Given a user's past positive interactions, rank the whole catalogue so the item
they will actually engage with next is near the top. Evaluation: hold out each
user's most recent positive rating, rank all 3,706 films, and see where it lands.
No negative sampling, no "did the model like this one item" classification
shortcut: the model has to beat 3,705 other candidates.

## The data

MovieLens-1M from GroupLens: <https://files.grouplens.org/datasets/movielens/ml-1m.zip>

**1,000,209 ratings** from **6,040 users** on **3,706 films**, 1-5 stars, plus
genre and title metadata (unused here). A positive interaction is a rating of 4
or 5: **575,281 positives**. After holding out one item per user, the training
matrix has **569,243 interactions at 2.54% density**. Two users had no positive
rating and are excluded from evaluation; that count is reported in the run
rather than quietly dropped.

## What I did

* **Leave-one-out split**, the protocol used by the NCF and ranking literature,
  so the numbers are comparable to published work.
* **A separate validation item** for every hyperparameter. The second-to-last
  positive per user tunes EASE's lambda and kNN's k on a training matrix that
  excludes both the validation and the test item. The test item is touched
  exactly once, at the end.
* **Five models spanning the design space:** random (floor), popularity
  (how much is just "what everyone watches"), item-item cosine kNN (classic
  neighbourhood CF), pure SVD (low-rank factors), EASE (closed-form linear
  autoencoder, Steck 2019).
* **Tuning recorded, not just used.** EASE lambda grid: 50 -> 0.0518 NDCG@10,
  200 -> 0.0543, 800 -> 0.0530, chose 200. kNN: k=50 -> 0.0311, k=200 -> 0.0318,
  chose 200.
* **Two breakdowns that matter more than the leaderboard:** cold-start
  performance by item popularity, and popularity concentration of the
  recommendations.

## Where it fails

* **0.0525 NDCG@10 is low in absolute terms.** The median correct item lands at
  rank 142 out of 3,706. That is a real improvement over popularity (rank 371)
  and it is nowhere near a good product.
* **Cold items get nothing.** NDCG@10 by training interactions of the held-out
  item: under 5 interactions **0.0000** (n=34), 5-19 **0.0000** (n=179), 20-99
  **0.0011** (n=842), 100+ **0.0635** (n=4,983). Every point of the headline
  number comes from already-popular films. A pure collaborative model cannot
  recommend what nobody has rated, and this is the measured size of that hole.
* **Recommendations concentrate.** 51.4% of top-10 slots go to the top 1% most
  popular films, and the model recommends 855 of 3,706 distinct items (23% of the
  catalogue). The accuracy is partly a popularity prior.
* **One held-out item per user is a noisy target.** HR@10 has high variance
  across users and the split is single-draw; a 5-fold leave-one-out would give
  error bars this project does not have. Treat differences under ~0.005 NDCG@10
  as unproven, which is why I do not claim EASE beats SVD by a wide margin.
* **No sequence, no time, no side information.** A user's taste drifts and this
  model treats their whole history as one bag. Genres, years and cast are in the
  dataset and unused.
* **EASE cannot handle a new user without retraining or a fold-in step.** It is
  a transductive model: the user vector is a column of the training matrix.

## Decisions, and how I would defend them

* **Why full ranking instead of sampled negatives.** Sampling 99 random items
  per user inflates every metric by an order of magnitude and makes results
  incomparable. Ranking the real catalogue is the harder, honest version, and it
  is why these numbers look small next to papers that sample.
* **Why mask items the user already rated.** Recommending something they have
  already seen is not a useful recommendation, and leaving those in makes the
  ranking trivially easy.
* **Why popularity is not a strawman.** It gets 0.0195 NDCG@10, which is 20x
  random and 37% of EASE's score. Any model that does not clear it comfortably is
  not doing collaborative filtering, it is doing popularity with extra steps.
* **Why EASE at all.** It is a closed-form solution with one hyperparameter, and
  it beats a 64-factor SVD by 12% NDCG@10 here. Implementing it teaches the
  lesson the literature already reports: on standard benchmarks, a well-posed
  linear model is very hard to beat, and a neural recommender needs a lot of
  tuning to match it.
* **Why no neural recommender in the table.** On one CPU core, a BPR or NCF run
  that has not converged would produce a number that says more about the compute
  budget than about the method. I would rather publish four models I can defend
  than five where one is a half-trained guess.
* **Why tune lambda on a separate item.** Choosing lambda on the test item is
  the most common silent leak in recommender projects. The extra split costs one
  matrix inversion and removes the doubt.

## Reproducing

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py     # fetches ml-1m.zip into data/
python scripts/run_all.py --tune    # ~4 minutes on one CPU core
```

On 1 vCPU / 2 GB: the tuning grid plus five final models and the breakdowns runs
in about **4 minutes**. The dominant costs are the three EASE matrix inversions
during tuning and the SVD.

Outputs: `results/metrics.json` with per-model metrics, the tuning grids, the
cold-start table and the popularity-bias statistics.

## Layout

```
src/data.py      MovieLens loading, leave-one-out split, audit counts
src/models.py    random, most-popular, item-kNN, EASE, pure SVD
src/metrics.py   HR@K, NDCG@K, MRR@K and rank computation with masking
scripts/run_all.py  tuning, final evaluation, breakdowns
```

## Data licence

MovieLens-1M is distributed by GroupLens for research use; check their terms
before reuse. The dataset is downloaded, not vendored.
