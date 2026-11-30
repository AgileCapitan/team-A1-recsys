"""Fetch the latest published MovieLens ratings CSV from object storage for the DVC pipeline.

By default the newest release under ``processed/movielens-1m/`` is used (the highest
``vN/`` that has a ``manifest.json``), the same rule as ``src/models/train_from_b2.py``,
so data preparation and training always see the same release. ``--prefix`` pins a
specific release instead.

The CSV is checked against its manifest (SHA-256 and size) before it is used, and a
``release_year`` column is derived from the title (``"Title (1995)"``) because the
feature stage uses it. ``source.json`` records which release was used. When the release
has not changed and the local file is intact, nothing is downloaded.

    python -m src.data.fetch_dataset --output data/raw/movielens-1m/ratings.csv
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path

import pandas as pd

from src.data.storage import (
    PROCESSED_PREFIX,
    StorageSettings,
    download,
    make_client,
    normalize_prefix,
    sha256_hex,
)

DATASET_ROOT = PROCESSED_PREFIX.rsplit("/", 2)[0] + "/"
MANIFEST_KEY = re.compile(rf"{re.escape(DATASET_ROOT)}v([1-9][0-9]*)/manifest\.json")
DATASET_NAME = "ratings.csv"
MANIFEST_NAME = "manifest.json"
YEAR_PATTERN = r"\((\d{4})\)\s*$"


def latest_prefix(client, bucket: str) -> str:
    """Return the prefix of the highest published version, e.g. ``.../v2/``."""
    versions = []
    request = {"Bucket": bucket, "Prefix": DATASET_ROOT}
    while True:
        page = client.list_objects_v2(**request)
        for entry in page.get("Contents", []):
            if match := MANIFEST_KEY.fullmatch(entry["Key"]):
                versions.append(int(match[1]))
        if not page.get("IsTruncated"):
            break
        request["ContinuationToken"] = page["NextContinuationToken"]
    if not versions:
        raise ValueError(f"No published release under s3://{bucket}/{DATASET_ROOT}")
    return f"{DATASET_ROOT}v{max(versions)}/"


def add_release_year(frame: pd.DataFrame) -> pd.DataFrame:
    """Insert ``release_year`` (from the trailing ``(YYYY)`` of the title) after ``genres``."""
    frame = frame.copy()
    years = frame["title"].str.extract(YEAR_PATTERN, expand=False).astype("Int64")
    frame.insert(frame.columns.get_loc("genres") + 1, "release_year", years)
    return frame


def read_manifest(client, bucket: str, prefix: str) -> tuple[dict, dict]:
    """Return the release description and the manifest entry for ``ratings.csv``."""
    prefix = normalize_prefix(prefix)
    manifest_key = f"{prefix}{MANIFEST_NAME}"
    raw_manifest = download(client, bucket, manifest_key)
    manifest = json.loads(raw_manifest.decode("utf-8"))

    key = f"{prefix}{DATASET_NAME}"
    entry = next((item for item in manifest["outputs"] if item["key"] == key), None)
    if entry is None:
        raise ValueError(f"{manifest_key} does not list {key}.")
    source = {
        "version": prefix.rstrip("/").rsplit("/", 1)[-1],
        "dataset_uri": f"s3://{bucket}/{key}",
        "dataset_sha256": entry["sha256"],
        "manifest_uri": f"s3://{bucket}/{manifest_key}",
        "manifest_sha256": sha256_hex(raw_manifest),
        "row_count": entry["row_count"],
    }
    return source, entry


def download_verified(client, bucket: str, entry: dict) -> bytes:
    data = download(client, bucket, entry["key"])
    if sha256_hex(data) != entry["sha256"] or len(data) != entry["size_bytes"]:
        raise ValueError(f"{entry['key']} does not match its manifest; refusing to use it.")
    return data


def to_pipeline_csv(data: bytes) -> bytes:
    """Return the CSV the cleaner reads: the release file plus ``release_year``."""
    frame = pd.read_csv(
        BytesIO(data),
        encoding="utf-8",
        dtype={"zip_code": "string", "title": "string", "genres": "string"},
        keep_default_na=False,
        na_values=[""],
    )
    return add_release_year(frame).to_csv(index=False, lineterminator="\n").encode("utf-8")


def is_current(source: dict, output: Path, info_path: Path) -> bool:
    """True when the local file was built from this exact release and is unmodified."""
    if not output.is_file() or not info_path.is_file():
        return False
    previous = json.loads(info_path.read_text(encoding="utf-8"))
    same_release = all(previous.get(key) == value for key, value in source.items())
    return same_release and previous.get("output_sha256") == sha256_hex(output.read_bytes())


def fetch(client, bucket: str, output: Path, info_path: Path, prefix: str | None = None) -> dict:
    prefix = normalize_prefix(prefix) if prefix else latest_prefix(client, bucket)
    source, entry = read_manifest(client, bucket, prefix)
    if is_current(source, output, info_path):
        return {**source, "downloaded": False}

    csv_bytes = to_pipeline_csv(download_verified(client, bucket, entry))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(csv_bytes)
    info = {**source, "output_sha256": sha256_hex(csv_bytes)}
    info_path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return {**source, "downloaded": True}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--prefix", help="Pin a release (e.g. processed/movielens-1m/v1/). Default: latest."
    )
    parser.add_argument("--output", type=Path, default=Path("data/raw/movielens-1m/ratings.csv"))
    parser.add_argument(
        "--source-info",
        type=Path,
        help="Where to record the release used (default: source.json next to --output).",
    )
    parser.add_argument("--bucket", help="Defaults to B2_BUCKET.")
    args = parser.parse_args(argv)

    settings = StorageSettings.from_env(bucket=args.bucket)
    info_path = args.source_info or args.output.with_name("source.json")
    result = fetch(make_client(settings), settings.bucket, args.output, info_path, args.prefix)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
