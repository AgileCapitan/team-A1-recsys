"""Run three scheduled invocations with two B2 releases and a local tracking store."""

import json
from datetime import UTC, datetime, timedelta
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import boto3
import pandas as pd
from mlflow import MlflowClient

from src.data.storage import sha256_hex
from src.models import train_from_b2


def test_retraining_across_scheduled_days(tmp_path, monkeypatch):
    objects = {}
    storage = Mock()
    storage.get_object.side_effect = lambda Bucket, Key: {"Body": BytesIO(objects[Key])}
    storage.get_paginator.return_value.paginate.side_effect = lambda **_: [
        {"Contents": [{"Key": key} for key in objects]}
    ]
    monkeypatch.setattr(boto3, "client", Mock(return_value=storage))
    for name in ("B2_BUCKET", "B2_REGION", "B2_KEY_ID", "B2_APPLICATION_KEY", "B2_ENDPOINT"):
        monkeypatch.setenv(name, "fixture")

    sqlite_uri = f"sqlite:///{tmp_path}/tracking.db"
    tracker = MlflowClient(tracking_uri=sqlite_uri)
    name = train_from_b2.load_params()["mlflow"]["experiment_name"]
    experiment = tracker.create_experiment(name, artifact_location=tmp_path.as_uri())
    # Redirect both paths into the same SQLite tracker without contacting a server.
    monkeypatch.setattr(train_from_b2, "MlflowClient", Mock(return_value=tracker))
    monkeypatch.setattr(
        train_from_b2,
        "os",
        SimpleNamespace(
            environ={
                "MLFLOW_TRACKING_URI": "https://fixture.invalid",
            }
        ),
    )
    monkeypatch.setenv("MLFLOW_TRACKING_URI", sqlite_uri)
    # The fluent API caches its URI and experiment globally. Restore both after this test.
    monkeypatch.setattr("mlflow.tracking._tracking_service.utils._tracking_uri", sqlite_uri)
    monkeypatch.setattr("mlflow.tracking.fluent._active_experiment_id", experiment)

    day = datetime(2026, 12, 16, 5, 23, tzinfo=UTC)
    created = MlflowClient.create_run

    def scheduled_run(client, *args, **kwargs):
        kwargs["start_time"] = int(day.timestamp() * 1000)
        return created(client, *args, **kwargs)

    monkeypatch.setattr(MlflowClient, "create_run", scheduled_run)

    def publish(version, rounds):
        rows = []
        for j in range(rounds):
            for user in range(15):
                movie = (user + j) % 15
                rows.append((user, movie, 4, f"Movie {movie}", 100 + len(rows)))
        data = (
            pd.DataFrame(rows, columns=["user_id", "movie_id", "rating", "title", "timestamp"])
            .to_csv(index=False)
            .encode()
        )
        prefix = f"{train_from_b2.DATASET_PREFIX}v{version}/"
        ratings_key = prefix + "ratings.csv"
        objects[ratings_key] = data
        objects[prefix + "manifest.json"] = json.dumps(
            {"outputs": [{"key": ratings_key, "sha256": sha256_hex(data)}]}
        ).encode()
        return sha256_hex(data)

    def invoke():
        train_from_b2.train_from_b2(tmp_path / "model.joblib", "trainer", "commit", "monitor")
        return tracker.search_runs([experiment], order_by=["attributes.start_time ASC"])

    v1 = publish(1, 9)
    (first,) = invoke()
    dates = [day.date()]
    downloaded = storage.get_object.call_count
    day += timedelta(days=1)
    (duplicate,) = invoke()
    assert duplicate.info.run_id == first.info.run_id
    assert storage.get_object.call_count == downloaded + 1  # manifest only
    day += timedelta(days=1)
    dates.append(day.date())
    v2 = publish(2, 10)
    runs = invoke()
    assert len({r.info.run_id for r in runs}) == 2
    assert [r.data.tags["dataset_sha256"] for r in runs] == [v1, v2]
    assert [r.data.metrics["training_ratings"] for r in runs] == [135, 150]
    assert [datetime.fromtimestamp(r.info.start_time / 1000, UTC).date() for r in runs] == dates
    for r in runs:
        assert r.info.status == "FINISHED"
        assert r.data.tags["quality_completed"] == "monitor"
        assert r.data.tags["quality_status"] == "first_baseline"
        assert len([metric for metric in r.data.metrics if metric.endswith("_at_10")]) == 6
        assert tracker.list_artifacts(r.info.run_id, "quality")[0].path == "quality/provenance.json"
