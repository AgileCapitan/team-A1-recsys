"""Log offline ranking quality on a finished training run."""

import os
from io import BytesIO

import pandas as pd

from src.data.storage import sha256_hex
from src.models.offline_evaluation import evaluate

# Absolute drops in macro-averaged top-ten metrics, on a 0–1 scale.
DROP_THRESHOLD = 0.02


def report(message, *, warning=False):
    print(("::warning::" if warning else "") + message)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as output:
            print(message + "\n", file=output)


def monitor_run(client, run, load_bytes, checksum, revision):
    run_id = run.info.run_id
    if run.data.tags.get("quality_completed") == revision:
        report(f"Offline quality already evaluated for run {run_id}.")
        return

    content = load_bytes()
    if sha256_hex(content) != checksum:
        raise ValueError("Offline evaluation ratings checksum differs from the training manifest")
    ratings = pd.read_csv(BytesIO(content), usecols=["user_id", "movie_id", "timestamp", "rating"])
    params = run.data.params
    metrics, provenance = evaluate(
        ratings,
        factors=int(params["factors"]),
        epochs=int(params["epochs"]),
        regularization=float(params["regularization"]),
        seed=int(params["seed"]),
    )
    key = sha256_hex(f"{checksum}:{revision}:{provenance['comparison_key']}".encode())
    previous = client.search_runs(
        [run.info.experiment_id],
        f"attributes.status = 'FINISHED' AND tags.quality_key = '{key}' "
        f"AND tags.quality_completed = '{revision}' AND attributes.run_id != '{run_id}'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    warnings = []
    baseline_id = "none"
    if previous:
        baseline = previous[0]
        baseline_id = baseline.info.run_id
        for metric, value in metrics.items():
            prior = baseline.data.metrics[metric]
            if round(prior - value, 12) >= DROP_THRESHOLD:
                warnings.append(f"{metric} fell from {prior:.4f} to {value:.4f}")
    status = ("warning" if warnings else "normal") if previous else "first_baseline"
    # A previous monitor revision must stop serving as a baseline before its
    # metrics are overwritten, even if a later artifact write fails.
    if "quality_completed" in run.data.tags:
        client.delete_tag(run_id, "quality_completed")
    for metric, value in metrics.items():
        client.log_metric(run_id, metric, value)
    client.log_dict(run_id, provenance, "quality/provenance.json")
    for tag, value in {
        "quality_key": key,
        "quality_status": status,
        "quality_baseline_run": baseline_id,
        "quality_warning": ", ".join(warnings) or "none",
    }.items():
        client.set_tag(run_id, tag, value)
    report(
        f"Offline quality {status} for {run_id} (baseline {baseline_id}). " + ", ".join(warnings),
        warning=bool(warnings),
    )
    # Write last so a failed log operation can be retried on this same training run.
    client.set_tag(run_id, "quality_completed", revision)
