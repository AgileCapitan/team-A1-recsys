import json

import pandas as pd
import pytest

from src.data import fetch_dataset
from src.data.prepare_movielens import prepare, publish
from tests.test_prepare_movielens import BUCKET, KEYS, RATINGS, sources

ROOT = "processed/movielens-1m/"


def publish_version(s3, tmp_path, version: str):
    prefix = f"{ROOT}{version}/"
    prepare(sources(), KEYS, tmp_path / version, prefix, BUCKET, version="test")
    publish(s3, BUCKET, tmp_path / version, prefix)


@pytest.fixture
def paths(tmp_path):
    raw = tmp_path / "raw"
    return raw / "ratings.csv", raw / "source.json"


def test_add_release_year_from_title():
    frame = pd.DataFrame(
        {
            "title": ["Toy Story (1995)", "Dr. Strangelove or: How I Learned (1963)", "No Year"],
            "genres": ["Comedy", "War", "Drama"],
            "gender": ["F", "M", "F"],
        },
        dtype="string",
    )
    result = fetch_dataset.add_release_year(frame)

    assert list(result.columns) == ["title", "genres", "release_year", "gender"]
    assert result["release_year"].tolist() == [1995, 1963, pd.NA]


def test_latest_prefix_picks_highest_version_numerically(s3, tmp_path):
    for version in ("v1", "v2", "v10"):
        publish_version(s3, tmp_path, version)
    s3.put_object(Bucket=BUCKET, Key=f"{ROOT}v11/ratings.csv", Body=b"no manifest yet")

    assert fetch_dataset.latest_prefix(s3, BUCKET) == f"{ROOT}v10/"


def test_latest_prefix_requires_a_release(s3):
    with pytest.raises(ValueError, match="No published release"):
        fetch_dataset.latest_prefix(s3, BUCKET)


def test_fetch_writes_latest_verified_release_for_the_cleaner(s3, tmp_path, paths):
    publish_version(s3, tmp_path, "v1")
    publish_version(s3, tmp_path, "v2")
    output, info_path = paths

    result = fetch_dataset.fetch(s3, BUCKET, output, info_path)

    written = pd.read_csv(output, dtype={"zip_code": "string"})
    info = json.loads(info_path.read_text(encoding="utf-8"))
    assert result["downloaded"] is True
    assert info["version"] == "v2"
    assert info["dataset_uri"] == f"s3://{BUCKET}/{ROOT}v2/ratings.csv"
    assert len(written) == info["row_count"] == len(RATINGS)
    assert list(written.columns)[5:8] == ["genres", "release_year", "gender"]
    assert written.loc[0, "zip_code"] == "02138"
    assert written.loc[0, "release_year"] == 1995


def test_fetch_skips_download_when_release_and_file_are_unchanged(s3, tmp_path, paths):
    publish_version(s3, tmp_path, "v1")
    output, info_path = paths
    fetch_dataset.fetch(s3, BUCKET, output, info_path)

    assert fetch_dataset.fetch(s3, BUCKET, output, info_path)["downloaded"] is False

    output.write_text("edited locally\n", encoding="utf-8")
    assert fetch_dataset.fetch(s3, BUCKET, output, info_path)["downloaded"] is True


def test_fetch_switches_to_a_newly_published_release(s3, tmp_path, paths):
    publish_version(s3, tmp_path, "v1")
    output, info_path = paths
    fetch_dataset.fetch(s3, BUCKET, output, info_path)

    publish_version(s3, tmp_path, "v2")
    result = fetch_dataset.fetch(s3, BUCKET, output, info_path)

    assert result["downloaded"] is True
    assert json.loads(info_path.read_text(encoding="utf-8"))["version"] == "v2"


def test_fetch_can_pin_a_release(s3, tmp_path, paths):
    publish_version(s3, tmp_path, "v1")
    publish_version(s3, tmp_path, "v2")
    output, info_path = paths

    result = fetch_dataset.fetch(s3, BUCKET, output, info_path, prefix=f"{ROOT}v1")

    assert result["version"] == "v1"


def test_fetch_refuses_a_file_that_does_not_match_the_manifest(s3, tmp_path, paths):
    publish_version(s3, tmp_path, "v1")
    s3.objects[(BUCKET, f"{ROOT}v1/ratings.csv")] += b"tampered\n"
    output, info_path = paths

    with pytest.raises(ValueError, match="does not match"):
        fetch_dataset.fetch(s3, BUCKET, output, info_path)
    assert not output.exists()


def test_main_uses_environment_settings(s3, tmp_path, paths, monkeypatch):
    publish_version(s3, tmp_path, "v1")
    monkeypatch.setattr(fetch_dataset, "make_client", lambda settings: s3)
    for name, value in {
        "B2_ENDPOINT": "https://example.invalid",
        "B2_REGION": "test",
        "B2_BUCKET": BUCKET,
        "B2_KEY_ID": "id",
        "B2_APPLICATION_KEY": "secret",
    }.items():
        monkeypatch.setenv(name, value)
    output, info_path = paths

    fetch_dataset.main(["--output", str(output)])

    assert output.is_file()
    assert json.loads(info_path.read_text(encoding="utf-8"))["version"] == "v1"
