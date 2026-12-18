"""Publish a registry decision using completed offline evaluations."""

import argparse
import json
import math
import re
import tempfile
from pathlib import Path

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.data.storage import sha256_hex
from src.models.mlflow_config import load_params
from src.models.selection_holdout import verified_holdout_sha256
from src.serving.release_champion import DECISION_PATH, EVALUATION_TAG, digest, require

METHOD_TAG = "release.ranking_method"
SELECTION_TAG = "release.selection_id"
RULE = "Choose higher NDCG@10; prefer popularity on a candidate tie. Replace a comparable incumbent only on strict improvement."


def method_scores(run):
    scores = {
        method: run.data.metrics.get(f"{method}_ndcg_at_10") for method in ("popularity", "mf")
    }
    require(
        all(
            isinstance(value, (int, float)) and math.isfinite(value) and 0 <= value <= 1
            for value in scores.values()
        ),
        "Both methods need valid NDCG@10",
    )
    return scores


def latest_candidate(client, experiment):
    runs = client.search_runs(
        [experiment],
        "attributes.status = 'FINISHED' AND tags.quality_completed LIKE '%'",
        order_by=["attributes.start_time DESC", "attributes.run_id ASC"],
        max_results=1,
    )
    require(bool(runs), "No finished, monitored training run found")
    return runs[0].info.run_id


def bootstrap_candidate(client, latest):
    """Use the newest monitored cohort; rank all its runs, choosing the oldest on a score tie."""
    key = digest(latest.data.tags.get("quality_key"))
    eligible = []
    token = None
    while True:
        page = client.search_runs(
            [latest.info.experiment_id],
            f"attributes.status = 'FINISHED' AND tags.quality_key = '{key}' "
            "AND tags.quality_completed LIKE '%'",
            order_by=["attributes.start_time ASC", "attributes.run_id ASC"],
            max_results=1000,
            page_token=token,
        )
        eligible.extend(page)
        token = page.token
        if not token:
            break
    require(bool(eligible), "Completed bootstrap cohort disappeared")
    winner = max(eligible, key=lambda run: max(method_scores(run).values()))
    return winner.info.run_id, [run.info.run_id for run in eligible]


def select_champion(client, name, run_id, work, *, experiment=None):
    """An explicit run challenges the incumbent directly. Automatic bootstrap ranks the cohort."""
    require(re.fullmatch(r"[a-zA-Z0-9_.-]+", name), "Invalid registered model name")
    try:
        registered = client.get_registered_model(name)
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        registered = None
    has_champion = registered is not None and "champion" in registered.aliases
    cohort = []
    if run_id is None:
        run_id = latest_candidate(client, experiment)
        if not has_champion:
            run_id, cohort = bootstrap_candidate(client, client.get_run(run_id))
    source = client.get_run(run_id)
    require(
        experiment is None or source.info.experiment_id == experiment,
        "Candidate is outside the configured training experiment",
    )
    tags = source.data.tags
    require(
        source.info.status == "FINISHED" and tags.get("quality_completed"),
        "Candidate requires a finished run and completed quality evaluation",
    )
    require(
        tags.get("dataset_uri", "").startswith("s3://") and tags.get("model_version"),
        "Candidate lacks dataset or model identity",
    )
    dataset_digest = digest(tags.get("dataset_sha256"))
    digest(tags.get("dataset_manifest_sha256"))
    provenance = json.loads(
        Path(client.download_artifacts(run_id, "quality/provenance.json", str(work))).read_bytes()
    )
    key = digest(tags.get("quality_key"))
    require(
        key
        == sha256_hex(
            f"{dataset_digest}:{tags['quality_completed']}:{digest(provenance.get('comparison_key'))}".encode()
        ),
        "Quality provenance and completion tags disagree",
    )
    ranking_metrics = {
        f"{method}_{metric}_at_10": source.data.metrics.get(f"{method}_{metric}_at_10")
        for method in ("popularity", "mf")
        for metric in ("precision", "recall", "ndcg")
    }
    require(
        all(
            isinstance(value, (int, float)) and math.isfinite(value) and 0 <= value <= 1
            for value in ranking_metrics.values()
        ),
        "Six finite top-ten ranking metrics are required",
    )
    scores = method_scores(source)
    method = max(scores, key=scores.get)
    metric = f"{method}_ndcg_at_10"
    incumbent = None
    outcome = "promoted"
    reason = "bootstrap"
    if has_champion:
        incumbent = client.get_model_version_by_alias(name, "champion")
        prior = client.get_run(incumbent.tags[EVALUATION_TAG])
        require(prior.info.status == "FINISHED", "Incumbent evaluation is incomplete")
        if incumbent.run_id == run_id and prior.data.tags.get("selection.quality_key") == key:
            return {
                "decision": "unchanged",
                "registry_version": incumbent.version,
                "ranking_method": incumbent.tags[METHOD_TAG],
                "source_run_id": run_id,
            }
        if prior.data.tags.get("selection.quality_key") != key:
            outcome, reason = "retained", "incomparable cohort or evaluation revision"
        elif not math.isfinite(prior.data.metrics["selected_ndcg_at_10"]):
            raise ValueError("Incumbent evaluation score is invalid")
        elif scores[method] <= prior.data.metrics["selected_ndcg_at_10"]:
            outcome, reason = "retained", "incumbent ties or exceeds candidate"
        else:
            reason = "strict improvement"
    selection = sha256_hex(
        json.dumps(
            [name, run_id, key, incumbent.version if incumbent else None, scores, outcome, cohort],
            sort_keys=True,
        ).encode()
    )
    evaluations = client.search_runs(
        [source.info.experiment_id], f"tags.`{SELECTION_TAG}` = '{selection}'", max_results=1
    )
    evaluation = (
        evaluations[0]
        if evaluations
        else client.create_run(
            source.info.experiment_id,
            tags={
                SELECTION_TAG: selection,
                "selection.quality_key": key,
                "selection.candidate_run_id": run_id,
            },
        )
    )
    eid = evaluation.info.run_id
    version = incumbent
    decision = {
        "schema_version": 1,
        "registered_model": name,
        "decision": outcome,
        "reason": reason,
        "ranking_method": method if outcome == "promoted" else incumbent.tags.get(METHOD_TAG),
        "candidate_method": method,
        "candidate_scores": scores,
        "candidate_metrics": ranking_metrics,
        "candidate_run_id": run_id,
    }
    if outcome == "promoted":
        heldout_sha = digest(verified_holdout_sha256(source, provenance))
        artifacts = [
            f.path
            for f in client.list_artifacts(run_id, "model")
            if not f.is_dir and f.path.endswith(".joblib")
        ]
        require(len(artifacts) == 1, "Source must contain one serving bundle")
        path = artifacts[0]
        bundle = Path(client.download_artifacts(run_id, path, str(work)))
        if registered is None:
            registered = client.create_registered_model(name)
        versions = client.search_model_versions(
            f"name = '{name}' AND tags.`{SELECTION_TAG}` = '{selection}'"
        )
        version = (
            versions[0]
            if versions
            else client.create_model_version(
                name,
                f"{source.info.artifact_uri.rstrip('/')}/{path}",
                run_id=run_id,
                tags={SELECTION_TAG: selection, EVALUATION_TAG: eid, METHOD_TAG: method},
            )
        )
        require(
            version.status == "READY"
            and version.run_id == run_id
            and version.tags[EVALUATION_TAG] == eid
            and version.tags.get(METHOD_TAG) == method
            and version.source == f"{source.info.artifact_uri.rstrip('/')}/{path}",
            "Registry version is not ready for this selection",
        )
        decision.update(
            model_artifact=path,
            model_sha256=sha256_hex(bundle.read_bytes()),
            bundle_version=tags["model_version"],
            evaluation={
                "primary_metric": metric,
                "k": 10,
                "heldout_sha256": heldout_sha,
                "retention_rule": RULE,
                "candidate_run_ids": list(
                    dict.fromkeys([run_id] + cohort + ([incumbent.run_id] if incumbent else []))
                ),
            },
        )
    decision.update(registry_version=str(version.version), source_run_id=version.run_id)
    if evaluation.info.status != "FINISHED":
        for metric_name, value in ranking_metrics.items():
            client.log_metric(eid, metric_name, value)
        if outcome == "promoted":
            client.log_metric(eid, "selected_ndcg_at_10", scores[method])
        client.log_dict(eid, decision, DECISION_PATH)
        client.set_terminated(eid)
    else:
        saved = json.loads(
            Path(client.download_artifacts(eid, DECISION_PATH, str(work))).read_bytes()
        )
        require(saved == decision, "Persisted registry decision differs from current evidence")
        require(
            outcome != "promoted"
            or (
                evaluation.data.metrics.get("selected_ndcg_at_10") == scores[method]
                and evaluation.data.metrics.get(metric) == scores[method]
            ),
            "Persisted primary score differs from current evidence",
        )
    if outcome == "promoted":
        client.set_registered_model_alias(name, "champion", version.version)
    return decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registered-model", required=True)
    parser.add_argument("--run-id")
    args = parser.parse_args()
    client = MlflowClient()
    experiment = client.get_experiment_by_name(load_params()["mlflow"]["experiment_name"])
    require(experiment is not None, "Training experiment is missing")
    with tempfile.TemporaryDirectory() as work:
        print(
            json.dumps(
                select_champion(
                    client,
                    args.registered_model,
                    args.run_id,
                    Path(work),
                    experiment=experiment.experiment_id,
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
