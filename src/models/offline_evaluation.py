"""Chronological offline evaluation from notebooks/movieRecommender.ipynb."""

import hashlib

import numpy as np
import pandas as pd

from src.data.split import chronological_split
from src.models.recommender import MatrixFactorization, rating_history, recommend

PROTOCOL = "notebook-warm-unseen-global80-rating4-at10-v1"
K = 10
DISCOUNTS = 1 / np.log2(np.arange(2, K + 2))


def ranking_metrics(ranked, relevant):
    hits = np.asarray([movie in relevant for movie in ranked])
    ideal = DISCOUNTS[: min(len(relevant), K)].sum()
    return np.array(
        [
            hits.sum() / K,
            hits.sum() / len(relevant),
            hits @ DISCOUNTS[: len(ranked)] / ideal,
        ]
    )


def evaluate(ratings, *, factors=24, epochs=12, regularization=3.0, seed=42):
    """Fit fresh evaluation candidates and return macro metrics and split provenance."""
    timestamps = pd.to_numeric(ratings["timestamp"], errors="coerce")
    valid = (
        timestamps.gt(0) & pd.to_datetime(timestamps, unit="s", utc=True, errors="coerce").notna()
    )
    data = ratings.loc[valid, ["user_id", "movie_id", "rating"]].copy()
    data["timestamp"] = timestamps[valid]
    data = (
        data.sort_values("timestamp", kind="stable")
        .drop_duplicates(["user_id", "movie_id"], keep="last")
        .sort_values(["timestamp", "user_id", "movie_id"])
    )

    if data.empty:
        raise ValueError("Offline evaluation requires ratings with valid Unix timestamps.")
    train, holdout, cutoff = chronological_split(data)
    history = rating_history(train)
    popularity = train.groupby("movie_id", sort=True).size()
    warm = holdout["user_id"].isin(history) & holdout["movie_id"].isin(popularity.index)
    relevant = rating_history(holdout.loc[warm & holdout["rating"].ge(4)])
    if not relevant:
        raise ValueError("Offline evaluation has no warm users with relevant holdout ratings.")

    model = MatrixFactorization().fit(train, factors, epochs, regularization, seed)
    metrics = {}
    for method in ("popularity", "mf"):
        totals = np.zeros(3)
        for user, actual in relevant.items():
            ranked = recommend(user, K, model, popularity, history, method).index
            totals += ranking_metrics(ranked, actual)
        for name, value in zip(
            ("precision", "recall", "ndcg"), totals / len(relevant), strict=True
        ):
            metrics[f"{method}_{name}_at_10"] = float(value)

    digest = hashlib.sha256(PROTOCOL.encode())
    digest.update(pd.util.hash_pandas_object(data, index=False).to_numpy(dtype="<u8").tobytes())
    return metrics, {
        "protocol": PROTOCOL,
        "comparison_key": digest.hexdigest(),
        "cutoff_timestamp": int(cutoff),
        "train_ratings": len(train),
        "holdout_ratings": len(holdout),
        "warm_holdout_ratings": int(warm.sum()),
        "evaluated_users": len(relevant),
        "invalid_timestamps": int((~valid).sum()),
        "seed": seed,
        "factors": factors,
        "epochs": epochs,
        "regularization": regularization,
    }
