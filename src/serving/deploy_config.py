"""Resolve a deployment's staging inputs from the explicit request and the active VM manifest."""

import json
import os
from pathlib import Path


def resolve(env, active):
    model_key = env.get("INPUT_MODEL_KEY") or env.get("VAR_MODEL_KEY", "")
    config = {
        "model_key": model_key,
        "catalog_key": env.get("INPUT_CATALOG_KEY")
        or env.get("VAR_CATALOG_KEY")
        or "processed/movielens-1m/v1/movies.csv",
        "expected_version": env.get("INPUT_EXPECTED_VERSION")
        or env.get("VAR_EXPECTED_VERSION", ""),
        "mlflow_run_id": env.get("INPUT_MLFLOW_RUN_ID") or env.get("VAR_MLFLOW_RUN_ID", ""),
        "ranking_method": env.get("INPUT_RANKING_METHOD") or "mf",
        "model_sha256": env.get("INPUT_MODEL_SHA256", ""),
        "catalog_sha256": env.get("INPUT_CATALOG_SHA256", ""),
    }
    # Reuse the champion's immutable artifact pair when refreshing code and metadata.
    if not env.get("INPUT_MODEL_KEY") and active.get("model_key", "").startswith(
        "models/champions/"
    ):
        for field in (
            "model_key",
            "catalog_key",
            "model_sha256",
            "catalog_sha256",
            "mlflow_run_id",
        ):
            config[field] = active[field]
        config["expected_version"] = active["model_version"]
        config["ranking_method"] = active.get("ranking_method", "mf")
    if config["ranking_method"] not in ("mf", "popularity"):
        raise ValueError("Unsupported ranking method")
    if any(
        not isinstance(value, str) or "\n" in value or "\r" in value for value in config.values()
    ):
        raise ValueError("Deployment inputs must be single-line strings")
    return {**config, "should_stage": str(bool(config["model_key"])).lower()}


def verify_champion_ranking(manifest, result):
    expected = manifest["expected_user_1_top3_ids"]
    actual = [rec["movie_id"] for rec in result["recommendations"]]
    if not expected or actual != expected:
        raise ValueError(
            f"Champion top-3 order mismatch for user 1: expected {expected}, got {actual}"
        )
    print(
        f"Verified user 1 top-3 movie IDs {actual} "
        f"for source run {manifest['mlflow_run_id']}, model {manifest['model_version']}, "
        f"ranking method {manifest['ranking_method']}"
    )


if __name__ == "__main__":
    manifest = Path(os.environ["RUNNER_TEMP"]) / "active-staged-version.json"
    active = json.loads(manifest.read_text()) if manifest.exists() else {}
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        for key, value in resolve(os.environ, active).items():
            print(f"{key}={value}", file=output)
