"""Reconstruct the exact chronological holdout recorded by the v1 quality monitor."""

import hashlib
from io import BytesIO
from urllib.parse import urlparse

import pandas as pd

from src.data.split import chronological_split
from src.data.storage import StorageSettings, download, make_client, sha256_hex
from src.models.offline_evaluation import PROTOCOL


def verified_holdout_sha256(source, provenance):
    tags = source.data.tags
    uri = urlparse(tags["dataset_uri"])
    settings = StorageSettings.from_env()
    if uri.scheme != "s3" or uri.netloc != settings.bucket:
        raise ValueError("Source ratings URI does not identify the configured B2 bucket")
    content = download(make_client(settings), settings.bucket, uri.path.lstrip("/"))
    if sha256_hex(content) != tags["dataset_sha256"]:
        raise ValueError("Source ratings checksum differs from the evaluated training run")

    # Verify the original protocol fingerprint before deriving a hash of the held-out rows.
    # This supports finished v1 runs, which recorded the cutoff and full cohort fingerprint.
    if provenance["protocol"] != PROTOCOL:
        raise ValueError("Unsupported evaluation protocol")
    columns = ["user_id", "movie_id", "rating", "timestamp"]
    data = pd.read_csv(BytesIO(content), usecols=columns)[columns]
    timestamps = pd.to_numeric(data["timestamp"], errors="coerce")
    valid = (
        timestamps.gt(0) & pd.to_datetime(timestamps, unit="s", utc=True, errors="coerce").notna()
    )
    data = data.assign(timestamp=timestamps).loc[valid]
    data = (
        data.sort_values("timestamp", kind="stable")
        .drop_duplicates(["user_id", "movie_id"], keep="last")
        .sort_values(["timestamp", "user_id", "movie_id"])
    )
    fingerprint = hashlib.sha256(PROTOCOL.encode())
    fingerprint.update(
        pd.util.hash_pandas_object(data, index=False).to_numpy(dtype="<u8").tobytes()
    )
    if fingerprint.hexdigest() != provenance["comparison_key"]:
        raise ValueError("Evaluation fingerprint differs from the verified ratings")
    train, holdout, cutoff = chronological_split(data)
    if (cutoff, len(train), len(holdout)) != (
        provenance["cutoff_timestamp"],
        provenance["train_ratings"],
        provenance["holdout_ratings"],
    ):
        raise ValueError("Recorded chronological split differs from the verified ratings")
    return sha256_hex(holdout.to_csv(index=False, lineterminator="\n").encode())
