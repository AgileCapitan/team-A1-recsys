# Scheduled offline quality check

After the scheduled B2 trainer finds or creates a finished model run, it evaluates popularity and matrix factorization on held-out ratings. Open the training run in the shared MLflow experiment. The six metrics end in `_at_10`. The artifact `quality/provenance.json` records the evaluation protocol and cohort. Full-data training produces the release artifact independently.

The monitor uses the latest other finished, fully evaluated run in the same experiment with the same ratings checksum, evaluation cohort/protocol fingerprint and monitor revision. A different input or protocol starts a new baseline. A drop of **at least 0.02 absolute** in any one metric versus that run sets `quality_status=warning` and emits a GitHub Actions warning and step summary naming the metric, old score and new score. This demo threshold represents two percentage points on a 0–1 scale. It is an operational sensitivity setting without statistical calibration. Smaller drops and improvements give `normal`. The first comparable observation gives `first_baseline`. The tag `quality_baseline_run` identifies the reference.

The workflow checks evaluation completion separately from training completion. On first deployment it evaluates the matching existing run for the latest manifest using its recorded fit parameters. A later invocation retries incomplete evaluations. A completed evaluation for the current monitor revision skips the ratings download. Workflow concurrency serializes scheduled and push-triggered evaluations.

Run `pytest -q tests/test_quality_monitor.py tests/test_train_from_b2.py` to exercise a first baseline, a 0.019 drop, a deliberately injected 0.020 drop, a changed cohort, duplicate skips and recovery after a partial MLflow write. The MLflow fixtures use local SQLite and local artifacts.

The Actions job runs `dvc repro pipelines/retraining/dvc.yaml:train`. This stage checks the B2 manifest on every invocation. MLflow stores durable completion records for each version, so an ephemeral Actions runner can skip duplicate work. The root DVC pipeline still supports reproducible cleaning, splitting and feature generation with `dvc repro`.

To demonstrate a ranking regression on the same holdout, run `pytest -q tests/test_offline_evaluation.py::test_degraded_candidate_warns_on_same_holdout`. The fixture disables MF recommendations for its third run. MF Recall@10 falls from 1 to 0 while popularity Recall@10 stays at 1.
