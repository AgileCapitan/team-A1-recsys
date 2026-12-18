"""Publish the app's saved ratings, merged with MovieLens, as a new versioned training dataset.

Every run rebuilds the dataset from scratch: the original MovieLens files from
``raw/movielens-1m/`` plus the *current* snapshot of the app's explicit ratings. Previous
exports are never used as a baseline, so edits and deletions in the app are applied and no
app row is duplicated across versions.

Privacy: only the ``ratings`` table is read (never usernames, password hashes, sessions or
preferences), and app user IDs are replaced by stable pseudonymous training IDs
(``APP_USER_ID_OFFSET + app user id``) that cannot collide with MovieLens user IDs.

The output keeps the trainer's schema and the existing B2 layout:
``processed/movielens-1m/vN/{ratings,users,movies}.csv`` + ``manifest.json`` (uploaded last).
TMDB movies rated in the app are added to ``movies.csv`` (title and genres from the latest
TMDB catalog additions), because the serving catalog must contain every trained movie.
If the result is identical to the latest published version, nothing is published.

    # Build and validate locally, publish nothing (needs read access to B2):
    python -m src.data.export_app_ratings --db snapshot.sqlite3
    # Publish the next version when the ratings changed:
    python -m src.data.export_app_ratings --db snapshot.sqlite3 --publish
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import closing
from pathlib import Path

import pandas as pd

from src.data.ingest_tmdb_movies import latest_additions_key
from src.data.prepare_movielens import (
    MANIFEST_NAME,
    MOVIE_COLUMNS,
    OUTPUT_COLUMNS,
    OUTPUT_FILES,
    USER_COLUMNS,
    ValidationError,
    build_manifest,
    build_outputs,
    check_readback,
    load_sources_from_storage,
    manifest_bytes,
    pipeline_version,
    to_csv_bytes,
    verify_published,
)
from src.data.storage import (
    PROCESSED_PREFIX,
    RAW_PREFIX,
    StorageSettings,
    download,
    make_client,
    normalize_prefix,
    sha256_hex,
    upload_verified,
)
from src.serving.catalog_additions import TMDB_MOVIE_ID_OFFSET, decode_additions

APP_USER_ID_OFFSET = 10_000_000
DATASET_ROOT = PROCESSED_PREFIX.rsplit("/", 2)[0] + "/"
NO_GENRES = "(no genres listed)"
APP_COLUMNS = ["app_user_id", "movie_id", "title", "rating", "updated_at"]
APP_SNAPSHOT_KEY = "app:onboarding.sqlite3#ratings"
# Clock skew allowed between the app server and the export runner.
FUTURE_TOLERANCE = pd.Timedelta(days=1)
EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


# --------------------------------------------------------------------------- app snapshot
def read_app_ratings(db_path: Path) -> pd.DataFrame:
    """Read explicit ratings from a SQLite snapshot, read-only, and nothing else."""
    if not Path(db_path).is_file():
        raise FileNotFoundError(f"App database snapshot not found: {db_path}")
    uri = f"{Path(db_path).resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        rows = connection.execute(
            "SELECT user_id, movie_id, title, rating, updated_at FROM ratings "
            "ORDER BY user_id, movie_id"
        ).fetchall()
    return pd.DataFrame(rows, columns=APP_COLUMNS)


def _require(mask: pd.Series, frame: pd.DataFrame, message: str) -> None:
    if mask.any():
        examples = frame.loc[mask, ["movie_id", "rating"]].head(3).to_dict("records")
        raise ValidationError(f"App ratings: {message}: {int(mask.sum())} row(s), e.g. {examples}")


def pseudonymize(app: pd.DataFrame, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Validate app rows and map them to the trainer's columns with pseudonymous user IDs."""
    now = now or pd.Timestamp.now(tz="UTC")
    frame = app.copy()
    for column in ("app_user_id", "movie_id", "rating"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        not_integer = frame[column].isna() | frame[column].mod(1).ne(0)
        _require(not_integer, frame, f"'{column}' must be an integer")
        frame[column] = frame[column].astype("Int64")
    _require(frame["app_user_id"].lt(1), frame, "user IDs must be positive")
    _require(frame["movie_id"].lt(1), frame, "movie IDs must be positive")
    _require(~frame["rating"].between(1, 5), frame, "ratings must be between 1 and 5")

    rated_at = pd.to_datetime(frame["updated_at"], utc=True, errors="coerce", format="ISO8601")
    _require(rated_at.isna(), frame, "'updated_at' is not a valid ISO-8601 time")
    _require(rated_at.gt(now + FUTURE_TOLERANCE), frame, "'updated_at' is in the future")

    result = pd.DataFrame(
        {
            "user_id": frame["app_user_id"] + APP_USER_ID_OFFSET,
            "movie_id": frame["movie_id"],
            "rating": frame["rating"],
            "timestamp": ((rated_at - EPOCH) // pd.Timedelta(seconds=1)).astype("Int64"),
            "app_title": frame["title"].astype("string"),
        }
    )
    duplicated = result.duplicated(["user_id", "movie_id"], keep=False)
    _require(duplicated, result, "duplicate (user, movie) pairs")
    return result


# --------------------------------------------------------------------------- dataset build
def additions_catalog(additions: Sequence[Mapping]) -> dict[int, dict]:
    return {
        int(movie["movie_id"]): {"title": movie["title"], "genres": "|".join(movie["genres"])}
        for movie in additions
    }


def build_dataset(
    base: Mapping[str, pd.DataFrame], app: pd.DataFrame, additions: Sequence[Mapping]
) -> tuple[dict[str, pd.DataFrame], dict]:
    """Return MovieLens + current app ratings in the published schema, plus build statistics."""
    base_movies = base["movies.csv"]
    known = set(base_movies["movie_id"].astype(int))
    is_tmdb = app["movie_id"].ge(TMDB_MOVIE_ID_OFFSET)
    unknown = ~app["movie_id"].isin(known) & ~is_tmdb
    if unknown.any():
        examples = sorted(app.loc[unknown, "movie_id"].astype(int).unique())[:5]
        raise ValidationError(f"App ratings reference unknown MovieLens movie IDs: {examples}")

    tmdb_catalog = additions_catalog(additions)
    tmdb_rows, missing_metadata = [], 0
    tmdb_rated = app.loc[is_tmdb].drop_duplicates("movie_id").sort_values("movie_id")
    for movie_id, app_title in zip(tmdb_rated["movie_id"], tmdb_rated["app_title"], strict=True):
        meta = tmdb_catalog.get(int(movie_id))
        if meta is None:
            missing_metadata += 1
            meta = {"title": str(app_title).strip(), "genres": NO_GENRES}
        if not meta["title"]:
            raise ValidationError(f"TMDB movie {movie_id} has no title.")
        tmdb_rows.append({"movie_id": int(movie_id), **meta})
    extra_movies = pd.DataFrame(tmdb_rows, columns=MOVIE_COLUMNS)

    movies = pd.concat([base_movies, extra_movies], ignore_index=True)
    movies["movie_id"] = movies["movie_id"].astype("Int64")
    movies = movies.astype({"title": "string", "genres": "string"})

    app_users = pd.DataFrame({"user_id": sorted(app["user_id"].astype(int).unique())})
    users = pd.concat([base["users.csv"], app_users], ignore_index=True)[USER_COLUMNS]

    app_ratings = (
        app.drop(columns="app_title")
        .merge(movies, on="movie_id", how="left", validate="many_to_one")
        .reindex(columns=OUTPUT_COLUMNS)
    )
    ratings = pd.concat([base["ratings.csv"], app_ratings], ignore_index=True)

    outputs = {
        "ratings.csv": _sorted_typed(ratings, ["user_id", "movie_id"]),
        "users.csv": _sorted_typed(users, ["user_id"]),
        "movies.csv": _sorted_typed(movies, ["movie_id"]),
    }
    stats = {
        "app_ratings": len(app),
        "app_users": len(app_users),
        "tmdb_movies_rated": len(extra_movies),
        "tmdb_movies_without_metadata": missing_metadata,
    }
    return outputs, stats


def _sorted_typed(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    frame = frame.copy()
    for column in frame.columns:
        if column in {"user_id", "movie_id", "rating", "timestamp", "age_code", "occupation_code"}:
            frame[column] = frame[column].astype("Int64")
        else:
            frame[column] = frame[column].astype("string")
    return frame.sort_values(keys, kind="stable").reset_index(drop=True)


def snapshot_bytes(app: pd.DataFrame) -> bytes:
    """Canonical, pseudonymous form of the app snapshot, used for its manifest checksum."""
    columns = ["user_id", "movie_id", "rating", "timestamp"]
    return to_csv_bytes(app[columns].sort_values(["user_id", "movie_id"], kind="stable"))


# --------------------------------------------------------------------------- versions
def published_versions(client, bucket: str, root: str) -> tuple[dict[int, str], int]:
    """Return ``{version: manifest key}`` for complete releases and the highest used number."""
    pattern = re.compile(rf"{re.escape(root)}v([1-9][0-9]*)/(.+)")
    complete, highest = {}, 0
    request = {"Bucket": bucket, "Prefix": root}
    while True:
        page = client.list_objects_v2(**request)
        for entry in page.get("Contents", []):
            if match := pattern.fullmatch(entry["Key"]):
                version = int(match[1])
                highest = max(highest, version)
                if match[2] == MANIFEST_NAME:
                    complete[version] = entry["Key"]
        if not page.get("IsTruncated"):
            break
        request["ContinuationToken"] = page["NextContinuationToken"]
    return complete, highest


def matches_latest(client, bucket: str, complete: Mapping[int, str], encoded: Mapping) -> bool:
    """True when every output equals the same file in the latest complete release."""
    if not complete:
        return False
    latest_key = complete[max(complete)]
    prefix = latest_key.removesuffix(MANIFEST_NAME)
    manifest = json.loads(download(client, bucket, latest_key).decode("utf-8"))
    published = {entry["key"]: entry["sha256"] for entry in manifest["outputs"]}
    return all(
        published.get(f"{prefix}{name}") == sha256_hex(data) for name, data in encoded.items()
    )


# --------------------------------------------------------------------------- export
def export(
    client,
    bucket: str,
    db_path: Path,
    output_dir: Path,
    *,
    root: str = DATASET_ROOT,
    raw_prefix: str = RAW_PREFIX,
    publish: bool = False,
    version: str | None = None,
) -> dict:
    root = normalize_prefix(root)
    raw_sources, raw_keys = load_sources_from_storage(client, bucket, raw_prefix)
    base = build_outputs(raw_sources)

    additions_ref = latest_additions_key(client, bucket)
    additions_bytes = download(client, bucket, additions_ref[1]) if additions_ref else None
    additions = decode_additions(additions_bytes) if additions_bytes else []

    app = pseudonymize(read_app_ratings(db_path))
    frames, stats = build_dataset(base, app, additions)

    encoded = {name: to_csv_bytes(frames[name]) for name in OUTPUT_FILES}
    for name, data in encoded.items():
        check_readback(name, data, frames[name])

    complete, highest = published_versions(client, bucket, root)
    summary = {"bucket": bucket, **stats}
    if matches_latest(client, bucket, complete, encoded):
        latest = max(complete)
        return {**summary, "status": "unchanged", "latest_version": f"v{latest}"}

    prefix = f"{root}v{highest + 1}/"
    manifest = build_manifest(
        raw_sources,
        raw_keys,
        {name: (encoded[name], frames[name]) for name in OUTPUT_FILES},
        prefix,
        bucket,
        version or pipeline_version(),
    )
    snapshot = snapshot_bytes(app)
    manifest["sources"].append(
        {
            "key": APP_SNAPSHOT_KEY,
            "size_bytes": len(snapshot),
            "sha256": sha256_hex(snapshot),
            "row_count": len(app),
        }
    )
    if additions_ref:
        manifest["sources"].append(
            {
                "key": additions_ref[1],
                "size_bytes": len(additions_bytes),
                "sha256": sha256_hex(additions_bytes),
            }
        )
    manifest["app_ratings"] = {**stats, "user_id_offset": APP_USER_ID_OFFSET}
    raw_manifest = manifest_bytes(manifest)

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, data in encoded.items():
        (output_dir / name).write_bytes(data)
    (output_dir / MANIFEST_NAME).write_bytes(raw_manifest)

    if not publish:
        return {**summary, "status": "dry_run", "next_prefix": prefix}

    for name, data in encoded.items():
        upload_verified(client, bucket, f"{prefix}{name}", data, "text/csv")
    upload_verified(client, bucket, f"{prefix}{MANIFEST_NAME}", raw_manifest, "application/json")
    return {**summary, "status": "published", **verify_published(client, bucket, prefix)}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, required=True, help="SQLite snapshot of the app DB.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/app-export"))
    parser.add_argument(
        "--root",
        default=DATASET_ROOT,
        help="Versioned dataset root (use a test/ prefix for trial runs).",
    )
    parser.add_argument("--raw-prefix", default=RAW_PREFIX)
    parser.add_argument("--bucket", help="Defaults to B2_BUCKET.")
    parser.add_argument("--publish", action="store_true", help="Publish when ratings changed.")
    args = parser.parse_args(argv)

    settings = StorageSettings.from_env(bucket=args.bucket)
    result = export(
        make_client(settings),
        settings.bucket,
        args.db,
        args.output_dir,
        root=args.root,
        raw_prefix=args.raw_prefix,
        publish=args.publish,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
