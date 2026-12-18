import numpy as np
import pandas as pd
import pytest

from src.models import offline_evaluation as offline


@pytest.fixture
def ratings():
    return pd.DataFrame(
        [
            (1, 1, 4, 1),
            (2, 1, 4, 2),
            (2, 2, 5, 3),
            (2, 3, 5, 4),
            (3, 2, 5, 5),
            (3, 3, 4, 6),
            (4, 2, 5, 7),
            (4, 3, 4, 8),
            (1, 2, 5, 8),
            (9, 99, 5, 10),
        ],
        columns=["user_id", "movie_id", "rating", "timestamp"],
    )


def test_tied_cutoff_and_train_only_fit(ratings, monkeypatch):
    fit = offline.MatrixFactorization.fit

    def checked_fit(self, train, *args):
        assert train.timestamp.max() == 7
        assert set(train.loc[train.user_id == 1, "movie_id"]) == {1}
        return fit(self, train, *args)

    monkeypatch.setattr(offline.MatrixFactorization, "fit", checked_fit)
    metrics, provenance = offline.evaluate(ratings, factors=2, epochs=1)
    assert provenance["train_ratings"] == 7
    assert provenance["holdout_ratings"] == 3
    assert provenance["warm_holdout_ratings"] == 2
    assert provenance["evaluated_users"] == 2
    assert metrics["popularity_precision_at_10"] == pytest.approx(0.1)
    assert metrics["popularity_recall_at_10"] == 1
    assert metrics["popularity_ndcg_at_10"] == pytest.approx((1 + 1 / np.log2(3)) / 2)
    assert metrics["mf_recall_at_10"] == 1


def test_comparison_key_depends_on_inputs(ratings):
    _, original = offline.evaluate(ratings, factors=2, epochs=1)
    _, shuffled = offline.evaluate(ratings.sample(frac=1), factors=1, epochs=1)
    assert original["comparison_key"] == shuffled["comparison_key"]
    ratings.loc[0, "rating"] = 1
    _, changed = offline.evaluate(ratings, factors=2, epochs=1)
    assert original["comparison_key"] != changed["comparison_key"]


def test_empty_cohort(ratings):
    ratings.loc[ratings.timestamp >= 8, "rating"] = 1
    with pytest.raises(ValueError, match="no warm users"):
        offline.evaluate(ratings)


def test_degraded_candidate_warns_on_same_holdout(ratings, tmp_path, monkeypatch, capsys):
    import hashlib

    from mlflow import MlflowClient

    from src.models.quality_monitor import monitor_run

    content = ratings.to_csv(index=False).encode()
    checksum = hashlib.sha256(content).hexdigest()
    client = MlflowClient(tracking_uri=f"sqlite:///{tmp_path}/tracking.db")
    experiment = client.create_experiment("offline-demo", artifact_location=tmp_path.as_uri())

    def evaluate_candidate():
        run_id = client.create_run(experiment).info.run_id
        for key, value in {"factors": 2, "epochs": 1, "regularization": 3, "seed": 42}.items():
            client.log_param(run_id, key, value)
        client.set_terminated(run_id)
        monitor_run(client, client.get_run(run_id), lambda: content, checksum, "fixture")
        return client.get_run(run_id)

    first = evaluate_candidate()
    normal = evaluate_candidate()
    assert first.data.tags["quality_status"] == "first_baseline"
    assert normal.data.tags["quality_status"] == "normal"

    # A broken MF filter drops all candidates. Popularity and holdout are identical.
    recommend = offline.recommend

    def broken_filter(user_id, n, model, popularity, history, method):
        ranked = recommend(user_id, n, model, popularity, history, method)
        return ranked.iloc[:0] if method == "mf" else ranked

    monkeypatch.setattr(offline, "recommend", broken_filter)
    degraded = evaluate_candidate()
    assert degraded.data.tags["quality_baseline_run"] == normal.info.run_id
    assert degraded.data.tags["quality_status"] == "warning"
    assert degraded.data.metrics["mf_recall_at_10"] == 0
    assert degraded.data.metrics["popularity_recall_at_10"] == 1
    assert "::warning::" in capsys.readouterr().out
