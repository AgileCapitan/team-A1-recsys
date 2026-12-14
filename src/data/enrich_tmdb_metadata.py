"""Incrementally enrich matched catalog movies with TMDB credits, keywords, runtime, and overview."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

import requests

from src.data.ingest_tmdb_movies import latest_additions_key
from src.data.storage import (
    StorageSettings,
    download,
    head,
    make_client,
    sha256_hex,
    upload_verified,
)
from src.data.tmdb_posters import DEFAULT_CATALOG_KEY, mapping_key
from src.serving.catalog_additions import decode_additions
from src.serving.movie_metadata import (
    MAX_CAST,
    MAX_DIRECTORS,
    MAX_KEYWORDS,
    MAX_OVERVIEW_CHARS,
    MAX_RUNTIME_MINUTES,
    decode_metadata,
)
from src.serving.posters import decode_mapping

METADATA_PREFIX = "catalog/tmdb-metadata/"
METADATA_VERSION_RE = re.compile(rf"{re.escape(METADATA_PREFIX)}v([1-9][0-9]*)\.json")


def truncate_overview(text: str | None, max_chars: int = MAX_OVERVIEW_CHARS) -> str | None:
    if not text:
        return None
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return None
    if len(cleaned) <= max_chars:
        return cleaned
    clipped = cleaned[: max_chars - 3].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return f"{clipped or cleaned[: max_chars - 3]}..."


def parse_tmdb_movie_details(movie_id: int, tmdb_id: int, raw: dict[str, Any]) -> dict[str, Any]:
    """Extract compact, validated metadata fields from a TMDB movie detail payload."""
    credits = raw.get("credits") if isinstance(raw.get("credits"), dict) else {}
    crew = credits.get("crew") if isinstance(credits.get("crew"), list) else []
    cast_raw = credits.get("cast") if isinstance(credits.get("cast"), list) else []

    directors: list[str] = []
    seen_directors: set[str] = set()
    for member in crew:
        if not isinstance(member, dict):
            continue
        if member.get("job") != "Director":
            continue
        name = str(member.get("name") or "").strip()
        if name and name.casefold() not in seen_directors:
            seen_directors.add(name.casefold())
            directors.append(name)
            if len(directors) >= MAX_DIRECTORS:
                break

    sorted_cast = sorted(
        (m for m in cast_raw if isinstance(m, dict)),
        key=lambda m: int(m.get("order")) if isinstance(m.get("order"), int) else 9999,
    )
    cast: list[str] = []
    seen_cast: set[str] = set()
    for member in sorted_cast:
        name = str(member.get("name") or "").strip()
        if name and name.casefold() not in seen_cast:
            seen_cast.add(name.casefold())
            cast.append(name)
            if len(cast) >= MAX_CAST:
                break

    raw_runtime = raw.get("runtime")
    runtime_minutes = (
        raw_runtime
        if type(raw_runtime) is int and 1 <= raw_runtime <= MAX_RUNTIME_MINUTES
        else None
    )

    overview = truncate_overview(
        raw.get("overview") if isinstance(raw.get("overview"), str) else None
    )

    keywords_container = raw.get("keywords")
    kw_list: list[Any] = []
    if isinstance(keywords_container, dict):
        if isinstance(keywords_container.get("keywords"), list):
            kw_list = keywords_container["keywords"]
        elif isinstance(keywords_container.get("results"), list):
            kw_list = keywords_container["results"]
    elif isinstance(keywords_container, list):
        kw_list = keywords_container

    keywords: list[str] = []
    seen_kw: set[str] = set()
    for item in kw_list:
        raw_name = item.get("name") if isinstance(item, dict) else item
        if not isinstance(raw_name, str):
            continue
        name = raw_name.strip()
        if name and name.casefold() not in seen_kw:
            seen_kw.add(name.casefold())
            keywords.append(name)
            if len(keywords) >= MAX_KEYWORDS:
                break

    return {
        "movie_id": int(movie_id),
        "tmdb_id": int(tmdb_id),
        "directors": directors,
        "cast": cast,
        "runtime_minutes": runtime_minutes,
        "overview": overview,
        "keywords": keywords,
    }


class TMDBMetadataClient:
    """Rate-limited TMDB client fetching movie details, credits, and keywords in one call."""

    def __init__(self, token: str, session=None, sleep=time.sleep):
        if not token.strip():
            raise ValueError("Set the TMDB_READ_TOKEN Actions secret before enriching metadata.")
        self.session = session or requests.Session()
        self.headers = {"Authorization": f"Bearer {token.strip()}", "accept": "application/json"}
        self.sleep = sleep

    def get_movie_details(self, tmdb_id: int) -> dict[str, Any] | None:
        url = f"https://api.themoviedb.org/3/movie/{int(tmdb_id)}"
        for attempt in range(4):
            self.sleep(0.2)
            response = self.session.get(
                url,
                headers=self.headers,
                params={"append_to_response": "credits,keywords", "language": "en-US"},
                timeout=20,
            )
            if response.status_code == 404:
                return None
            if response.status_code == 429 or response.status_code >= 500:
                if attempt < 3:
                    retry_after = response.headers.get("Retry-After", "")
                    delay = min(float(retry_after), 30) if retry_after.isdigit() else 2**attempt
                    self.sleep(delay)
                    continue
            response.raise_for_status()
            return response.json()
        raise RuntimeError("TMDB retry limit reached.")  # pragma: no cover


def encode_metadata(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def latest_metadata_key(client, bucket: str) -> tuple[int, str] | None:
    """Return ``(version, key)`` for the highest published TMDB metadata sidecar, or ``None``."""
    versions: list[tuple[int, str]] = []
    request: dict[str, Any] = {"Bucket": bucket, "Prefix": METADATA_PREFIX}
    while True:
        page = client.list_objects_v2(**request)
        for entry in page.get("Contents", []):
            key = entry["Key"]
            match = METADATA_VERSION_RE.fullmatch(key)
            if match:
                versions.append((int(match.group(1)), key))
        if not page.get("IsTruncated"):
            break
        request["ContinuationToken"] = page["NextContinuationToken"]
    if not versions:
        return None
    return max(versions)


def _load_verified_base_catalog(client, bucket: str, catalog_key: str) -> bytes:
    catalog = download(client, bucket, catalog_key)
    manifest_key = str(PurePosixPath(catalog_key).with_name("manifest.json"))
    manifest = json.loads(download(client, bucket, manifest_key))
    entry = next((item for item in manifest["outputs"] if item["key"] == catalog_key), None)
    if (
        entry is None
        or entry["sha256"] != sha256_hex(catalog)
        or entry["size_bytes"] != len(catalog)
    ):
        raise ValueError("Base movie catalog does not match its versioned release manifest.")
    return catalog


def _collect_source_tmdb_pairs(
    client,
    bucket: str,
    catalog_key: str,
    base_catalog: bytes,
) -> dict[int, int]:
    """Collect movie_id -> tmdb_id from posters.json and the latest TMDB additions sidecar."""
    pairs: dict[int, int] = {}

    poster_key = mapping_key(catalog_key)
    if head(client, bucket, poster_key) is not None:
        poster_bytes = download(client, bucket, poster_key)
        decode_mapping(poster_bytes, base_catalog)
        poster_payload = json.loads(poster_bytes)
        for row in poster_payload.get("posters", []):
            pairs[int(row["movie_id"])] = int(row["tmdb_id"])

    latest_add = latest_additions_key(client, bucket)
    if latest_add is not None:
        additions = decode_additions(download(client, bucket, latest_add[1]))
        for item in additions:
            pairs[int(item["movie_id"])] = int(item["tmdb_id"])

    return pairs


def enrich_missing_movies(
    source_pairs: dict[int, int],
    *,
    tmdb: TMDBMetadataClient,
    base_catalog_key: str,
    existing_metadata: dict[int, dict[str, Any]] | None = None,
    limit: int | None = None,
    now: datetime | None = None,
) -> tuple[dict[str, Any], int]:
    """Fetch TMDB metadata only for movie_ids not yet present in existing_metadata."""
    merged: dict[int, dict[str, Any]] = {
        int(mid): dict(entry) for mid, entry in (existing_metadata or {}).items()
    }
    stats: Counter[str] = Counter()
    added = 0

    missing_ids = sorted(mid for mid in source_pairs if mid not in merged)
    if limit is not None:
        missing_ids = missing_ids[: max(0, int(limit))]

    for movie_id in missing_ids:
        tmdb_id = source_pairs[movie_id]
        raw = tmdb.get_movie_details(tmdb_id)
        if raw is None:
            stats["not_found"] += 1
            continue
        merged[movie_id] = parse_tmdb_movie_details(movie_id, tmdb_id, raw)
        added += 1

    ordered_movies = [merged[mid] for mid in sorted(merged)]
    stats["added"] = added
    stats["total"] = len(ordered_movies)
    stats["remaining_unenriched"] = max(
        0, sum(1 for mid in source_pairs if mid not in merged) - stats["not_found"]
    )

    timestamp = (now or datetime.now(UTC)).astimezone(UTC).isoformat(timespec="seconds")
    payload = {
        "schema_version": 1,
        "base_catalog_key": base_catalog_key,
        "updated_at_utc": timestamp,
        "movies": ordered_movies,
        "counts": dict(sorted(stats.items())),
    }
    decode_metadata(encode_metadata(payload))
    return payload, added


def publish(
    client,
    bucket: str,
    tmdb: TMDBMetadataClient,
    *,
    catalog_key: str = DEFAULT_CATALOG_KEY,
    limit: int | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Incrementally enrich missing TMDB metadata and publish the next immutable version to B2."""
    current_time = (now or datetime.now(UTC)).astimezone(UTC)
    base_catalog = _load_verified_base_catalog(client, bucket, catalog_key)
    source_pairs = _collect_source_tmdb_pairs(client, bucket, catalog_key, base_catalog)

    latest = latest_metadata_key(client, bucket)
    existing_metadata: dict[int, dict[str, Any]] = {}
    next_version = 1
    if latest is not None:
        latest_ver, latest_key = latest
        existing_metadata = decode_metadata(download(client, bucket, latest_key))
        next_version = latest_ver + 1

    payload, added = enrich_missing_movies(
        source_pairs,
        tmdb=tmdb,
        base_catalog_key=catalog_key,
        existing_metadata=existing_metadata,
        limit=limit,
        now=current_time,
    )

    if added == 0 and latest is not None:
        return {
            "published": False,
            "skipped": True,
            "latest_key": latest[1],
            "counts": payload["counts"],
        }

    output_key = f"{METADATA_PREFIX}v{next_version}.json"
    data = encode_metadata(payload)
    upload_result = upload_verified(client, bucket, output_key, data, "application/json")
    return {
        "published": True,
        "skipped": False,
        "metadata": upload_result,
        "counts": payload["counts"],
    }


def stage(
    client,
    bucket: str,
    output: Path,
    *,
    metadata_key: str | None = None,
    catalog_key: str = DEFAULT_CATALOG_KEY,
) -> dict[str, Any]:
    """Download and validate the latest (or pinned) TMDB metadata sidecar for Oracle staging."""
    resolved_key = metadata_key.strip() if metadata_key and metadata_key.strip() else None
    if resolved_key is None:
        latest = latest_metadata_key(client, bucket)
        resolved_key = latest[1] if latest is not None else None

    if resolved_key is None or head(client, bucket, resolved_key) is None:
        if metadata_key and metadata_key.strip():
            raise FileNotFoundError(f"Requested metadata key not found in B2: {metadata_key}")
        data = encode_metadata(
            {
                "schema_version": 1,
                "base_catalog_key": catalog_key,
                "updated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                "movies": [],
                "counts": {"added": 0, "total": 0},
            }
        )
        available = False
        movie_count = 0
    else:
        data = download(client, bucket, resolved_key)
        movies = decode_metadata(data)
        available = True
        movie_count = len(movies)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(data)
    return {
        "metadata_key": resolved_key,
        "available": available,
        "movie_count": movie_count,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    pub = subparsers.add_parser("publish", help="Enrich missing TMDB metadata and publish to B2.")
    pub.add_argument("--catalog-key", default=DEFAULT_CATALOG_KEY)
    pub.add_argument("--limit", type=int, default=None)

    stg = subparsers.add_parser("stage", help="Download and validate TMDB metadata for staging.")
    stg.add_argument("--metadata-key", default="")
    stg.add_argument("--catalog-key", default=DEFAULT_CATALOG_KEY)
    stg.add_argument("--output", type=Path, default=Path("artifacts/movie-metadata.json"))

    args = parser.parse_args(argv)
    settings = StorageSettings.from_env()
    client = make_client(settings)

    if args.command == "publish":
        tmdb = TMDBMetadataClient(os.getenv("TMDB_READ_TOKEN", ""))
        result = publish(
            client,
            settings.bucket,
            tmdb,
            catalog_key=args.catalog_key,
            limit=args.limit,
        )
    else:
        result = stage(
            client,
            settings.bucket,
            args.output,
            metadata_key=args.metadata_key,
            catalog_key=args.catalog_key,
        )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
