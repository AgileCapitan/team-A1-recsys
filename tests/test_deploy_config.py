from src.serving.deploy_config import resolve


def test_push_keeps_active_champion_and_verified_catalog():
    active = {
        "model_key": "models/champions/release/model.joblib",
        "catalog_key": "dataset/v2/movies.csv",
        "mlflow_run_id": "run",
        "model_sha256": "a" * 64,
        "catalog_sha256": "b" * 64,
        "model_version": "v2",
        "ranking_method": "popularity",
    }
    config = resolve({"VAR_MODEL_KEY": "models/legacy.joblib"}, active)
    assert config["should_stage"] == "true"
    for field in active.keys() - {"model_version"}:
        assert config[field] == active[field]
    assert config["expected_version"] == active["model_version"]

    replacement = resolve({"INPUT_MODEL_KEY": "models/new.joblib"}, active)
    assert replacement["model_key"] == "models/new.joblib"
    assert replacement["ranking_method"] == "mf"


def test_first_deploy_and_legacy_push_use_repository_configuration():
    assert resolve({}, {})["should_stage"] == "false"
    config = resolve({"VAR_MODEL_KEY": "models/default.joblib"}, {"model_key": "models/old.joblib"})
    assert config["model_key"] == "models/default.joblib"
    assert config["ranking_method"] == "mf"
