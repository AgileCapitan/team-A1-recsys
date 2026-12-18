"""One real selection, registry, release and API startup with local external boundaries."""

from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from mlflow import MlflowClient

from api.main import app
from src.data.storage import sha256_hex
from src.models import selection_holdout
from src.models.quality_monitor import monitor_run
from src.models.recommender import MatrixFactorization, rating_history
from src.models.select_champion import select_champion
from src.serving import release_champion as release
from src.serving import stage_artifacts as staging


def test_monitored_champion_reaches_fastapi(tmp_path, s3, monkeypatch):
    bucket = "fixture"
    prefix = "processed/v1/"
    name = "fixture-recommender"
    ratings_key = prefix + "ratings.csv"
    catalog_key = prefix + "movies.csv"
    content = (
        b"user_id,movie_id,rating,timestamp\n"
        b"1,10,5,1\n2,20,2,2\n2,30,5,3\n2,40,4,4\n2,50,5,5\n"
        b"3,20,2,6\n3,30,5,7\n3,40,4,8\n1,20,5,9\n9,50,3,10\n"
    )
    ratings = pd.read_csv(BytesIO(content))
    titles = {movie: f"Movie {movie} (2001)" for movie in sorted(ratings.movie_id.unique())}
    catalog = (
        "movie_id,title,genres\n"
        + "".join(f"{movie},{title},Action\n" for movie, title in titles.items())
    ).encode()
    manifest = release.encoded(
        {
            "outputs": [
                {"key": key, "sha256": sha256_hex(payload), "size_bytes": len(payload)}
                for key, payload in ((ratings_key, content), (catalog_key, catalog))
            ]
        }
    )
    s3.objects.update(
        {
            (bucket, ratings_key): content,
            (bucket, catalog_key): catalog,
            (bucket, prefix + "manifest.json"): manifest,
        }
    )
    settings = SimpleNamespace(from_env=lambda **_: SimpleNamespace(bucket=bucket))
    for module in (selection_holdout, staging):
        monkeypatch.setattr(module, "StorageSettings", settings)
        monkeypatch.setattr(module, "make_client", lambda _: s3)

    client = MlflowClient(tracking_uri=f"sqlite:///{tmp_path}/tracking.db")
    exp = client.create_experiment("recsys", artifact_location=(tmp_path / "artifacts").as_uri())
    rid = client.create_run(
        exp,
        tags={
            "dataset_uri": f"s3://{bucket}/{ratings_key}",
            "dataset_sha256": sha256_hex(content),
            "dataset_manifest_sha256": sha256_hex(manifest),
            "model_version": "bundle-v1",
        },
    ).info.run_id
    params = {"epochs": 2, "factors": 2, "regularization": 3.0, "seed": 42}
    for key, value in params.items():
        client.log_param(rid, key, value)
    model = tmp_path / "fixture.joblib"
    joblib.dump(
        {
            "model_version": "bundle-v1",
            "model": MatrixFactorization().fit(ratings, **params),
            "popularity": ratings.groupby("movie_id").size(),
            "history": rating_history(ratings),
            "titles": titles,
        },
        model,
    )
    client.log_artifact(rid, str(model), "model")
    client.set_terminated(rid)
    monitor_run(client, client.get_run(rid), lambda: content, sha256_hex(content), "fixture-v1")

    # Selection must read verified source bytes independently of monitor_run.
    s3.objects[bucket, ratings_key] = content.replace(b"1,20,5,9", b"1,20,1,9")
    with pytest.raises(ValueError, match="checksum"):
        select_champion(client, name, rid, tmp_path)
    s3.objects[bucket, ratings_key] = content
    decision = select_champion(client, name, rid, tmp_path)
    assert decision["ranking_method"] == "popularity"
    expected_holdout = b"user_id,movie_id,rating,timestamp\n1,20,5,9\n9,50,3,10\n"
    assert decision["evaluation"]["heldout_sha256"] == sha256_hex(expected_holdout)

    dispatch = Mock()
    monkeypatch.setattr(staging, "_dispatch_deployment", dispatch)
    monkeypatch.setattr(staging.shutil, "which", lambda _: "/fixture/gh")
    deployments = Mock()
    deployments.find.return_value = None
    deployments.wait.return_value = {"id": 123}
    receipt = release.release_champion(client, s3, bucket, name, tmp_path, deployments=deployments)
    assert receipt["status"] == "dispatched"
    summary, deployment_run = dispatch.call_args.args
    assert deployment_run == rid

    # Execute the deployment validator on the exact bytes referenced by dispatch.
    staged = tmp_path / "staged"
    staged.mkdir()
    model = staged / "movielens-v1.joblib"
    catalog_file = staged / "movie-catalog.csv"
    for path, key in [(model, "model"), (catalog_file, "catalog")]:
        path.write_bytes(s3.objects[bucket, summary[key]["key"]])
    staging.validate_and_write_manifest(
        model,
        catalog_file,
        manifest_path=staged / "staged-version.json",
        model_key=summary["model"]["key"],
        catalog_key=summary["catalog"]["key"],
        expected_model_sha256=summary["model"]["sha256"],
        expected_catalog_sha256=summary["catalog"]["sha256"],
        expected_version=summary["model_version"],
        mlflow_run_id=deployment_run,
        ranking_method=summary["ranking_method"],
    )
    monkeypatch.setenv("MODEL_ARTIFACT_PATH", str(model))
    monkeypatch.setenv("CATALOG_PATH", str(catalog_file))
    monkeypatch.setenv("ALLOW_FALLBACK_PREDICTOR", "false")
    with TestClient(app) as api:
        assert api.get("/health").json()["ranking_method"] == "popularity"
        response = api.post("/recommend", json={"user_id": 1, "top_k": 3})
        assert response.status_code == 200
        assert [(r["movie_id"], r["score"]) for r in response.json()["recommendations"]] == [
            (30, 2),
            (40, 2),
            (50, 2),
        ]
