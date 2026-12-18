import pytest
from mlflow import MlflowClient

from src.data.storage import sha256_hex
from src.models import select_champion as selector
from src.serving.release_champion import resolve_champion


@pytest.fixture
def selection(tmp_path, monkeypatch):
    client = MlflowClient(tracking_uri=f"sqlite:///{tmp_path}/tracking.db")
    exp = client.create_experiment("selection", artifact_location=tmp_path.as_uri())
    monkeypatch.setattr(selector, "verified_holdout_sha256", lambda source, provenance: "f" * 64)

    def source(popularity, mf, cohort="A"):
        version = "monitor"
        dataset_sha = sha256_hex(cohort.encode())
        comparison = sha256_hex(("protocol:" + cohort).encode())
        key = sha256_hex(f"{dataset_sha}:{version}:{comparison}".encode())
        r = client.create_run(
            exp,
            tags={
                "model_version": "bundle-v1",
                "dataset_sha256": dataset_sha,
                "dataset_manifest_sha256": "a" * 64,
                "dataset_uri": "s3://bucket/v1/ratings.csv",
                "quality_key": key,
                "quality_completed": version,
            },
        ).info.run_id
        for method, value in [("popularity", popularity), ("mf", mf)]:
            for metric in ("precision", "recall", "ndcg"):
                client.log_metric(r, f"{method}_{metric}_at_10", value)
        client.log_dict(r, {"comparison_key": comparison}, "quality/provenance.json")
        bundle = tmp_path / "model.joblib"
        bundle.write_bytes(f"immutable fixture {r}".encode())
        client.log_artifact(r, str(bundle), "model")
        client.set_terminated(r)
        return r

    return client, exp, source


def test_selects_and_retains_without_mutating_promoted_decision(selection, tmp_path):
    client, exp, source = selection
    name = "recsys"

    def select(rid):
        return selector.select_champion(client, name, rid, tmp_path)

    first = source(0.3, 0.3)
    assert select(first)["ranking_method"] == "popularity"
    v1, _, decision, eid = resolve_champion(client, name, tmp_path)
    assert decision["model_sha256"] == sha256_hex(f"immutable fixture {first}".encode())
    assert v1.tags["release.ranking_method"] == "popularity"
    assert select(first)["decision"] == "unchanged"
    for scores in [(0.2, 0.3), (0.1, 0.2)]:
        retained = select(source(*scores))
        assert (retained["decision"], retained["source_run_id"]) == ("retained", first)
    assert select(source(0.8, 0.9, "B"))["reason"] == "incomparable cohort or evaluation revision"
    assert resolve_champion(client, name, tmp_path)[3] == eid
    better = source(0.4, 0.5)
    promoted = select(better)
    assert (promoted["ranking_method"], promoted["source_run_id"]) == ("mf", better)
    assert promoted["evaluation"]["candidate_run_ids"] == [better, first]
    version, _, _, _ = resolve_champion(client, name, tmp_path)
    assert version.tags["release.ranking_method"] == "mf"
    assert selector.latest_candidate(client, exp) == better
    assert len(client.search_model_versions(f"name = '{name}'")) == 2


def test_recovers_version_after_failed_publication(selection, tmp_path, monkeypatch):
    client, _, source = selection
    run = source(0.2, 0.5)
    name = "recsys"
    with monkeypatch.context() as patch:

        def fail(*args):
            raise RuntimeError("interrupted")

        patch.setattr(client, "set_registered_model_alias", fail)
        with pytest.raises(RuntimeError, match="interrupted"):
            selector.select_champion(client, name, run, tmp_path)
    selector.select_champion(client, name, run, tmp_path)
    assert len(client.search_model_versions(f"name = '{name}'")) == 1
    assert resolve_champion(client, name, tmp_path)[0].run_id == run


def test_automatic_bootstrap_uses_best_on_latest_cohort(selection, tmp_path):
    client, experiment, source = selection
    source(0.99, 0.98, "different")
    strongest = source(0.67, 0.85)
    recent = source(0.78, 0.6)
    result = selector.select_champion(client, "recsys", None, tmp_path, experiment=experiment)
    assert result["ranking_method"] == "mf"
    assert result["source_run_id"] == strongest
    assert result["evaluation"]["candidate_run_ids"] == [strongest, recent]


def test_retry_rejects_mutated_source_bundle(selection, tmp_path, monkeypatch):
    client, _, source = selection
    run = source(0.2, 0.5)
    with monkeypatch.context() as patch:

        def fail(*args):
            raise RuntimeError("interrupted")

        patch.setattr(client, "set_registered_model_alias", fail)
        with pytest.raises(RuntimeError, match="interrupted"):
            selector.select_champion(client, "recsys", run, tmp_path)
    bundle = tmp_path / "model.joblib"
    bundle.write_bytes(b"changed")
    client.log_artifact(run, str(bundle), "model")
    with pytest.raises(ValueError, match="Persisted registry decision differs"):
        selector.select_champion(client, "recsys", run, tmp_path)
    assert not client.get_registered_model("recsys").aliases
