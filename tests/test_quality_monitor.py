from unittest.mock import Mock

import pytest
from mlflow import MlflowClient

from src.data.storage import sha256_hex
from src.models import quality_monitor


@pytest.fixture
def tracking(tmp_path):
    client = MlflowClient(tracking_uri=f"sqlite:///{tmp_path}/tracking.db")
    experiment = client.create_experiment("quality", artifact_location=tmp_path.as_uri())

    def finished_run():
        run_id = client.create_run(experiment).info.run_id
        for key, value in {"factors": 4, "epochs": 2, "regularization": 1, "seed": 42}.items():
            client.log_param(run_id, key, value)
        client.set_terminated(run_id)
        return client.get_run(run_id)

    return client, finished_run


def test_baseline_normal_warning_and_input_change(tracking, monkeypatch, tmp_path, capsys):
    client, finished = tracking
    summary = tmp_path / "summary"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    # Stub the fit to prescribe an exact boundary drop on a fixed evaluation cohort.
    evaluate = Mock()
    monkeypatch.setattr(quality_monitor, "evaluate", evaluate)
    history = []
    for value, cohort, expected in [
        (0.32, "A", "first_baseline"),
        (0.301, "A", "normal"),
        (0.281, "A", "warning"),
        (0.1, "B", "first_baseline"),
    ]:
        evaluate.return_value = ({"mf_recall_at_10": value}, {"comparison_key": cohort})
        data = b"user_id,movie_id,rating,timestamp\n1,2,4,10\n"
        run = finished()
        quality_monitor.monitor_run(client, run, Mock(return_value=data), sha256_hex(data), "v1")
        logged = client.get_run(run.info.run_id)
        assert logged.data.metrics["mf_recall_at_10"] == value
        assert logged.data.tags["quality_status"] == expected
        baseline = logged.data.tags["quality_baseline_run"]
        assert baseline == ("none" if expected == "first_baseline" else history[-1])
        history.append(run.info.run_id)
        quality_monitor.monitor_run(client, logged, Mock(side_effect=AssertionError), "", "v1")
    assert "::warning::Offline quality warning" in capsys.readouterr().out
    assert "mf_recall_at_10 fell from 0.3010 to 0.2810" in summary.read_text()


def test_partial_log_retries_existing_run(tracking, monkeypatch):
    client, finished = tracking
    run = finished()
    data = b"user_id,movie_id,rating,timestamp\n1,2,4,10\n"
    monkeypatch.setattr(
        quality_monitor,
        "evaluate",
        Mock(
            return_value=(
                {"mf_recall_at_10": 0.1},
                {"comparison_key": "A"},
            )
        ),
    )
    with monkeypatch.context() as patch:
        patch.setattr(client, "log_dict", Mock(side_effect=RuntimeError("tracker unavailable")))
        with pytest.raises(RuntimeError, match="tracker unavailable"):
            quality_monitor.monitor_run(
                client, run, Mock(return_value=data), sha256_hex(data), "v1"
            )
    partial = client.get_run(run.info.run_id)
    assert "quality_completed" not in partial.data.tags
    quality_monitor.monitor_run(client, partial, Mock(return_value=data), sha256_hex(data), "v1")
    assert client.get_run(run.info.run_id).data.tags["quality_completed"] == "v1"
