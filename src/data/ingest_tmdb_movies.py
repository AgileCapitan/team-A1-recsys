"""Curated post-2000 backfill and weekly TMDB movie ingestion into Backblaze B2."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import time
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import Any

import requests

from src.data.storage import (
    StorageSettings,
    download,
    head,
    make_client,
    sha256_hex,
    upload_verified,
)
from src.data.tmdb_posters import (
    DEFAULT_CATALOG_KEY,
    mapping_key,
    normalize_title,
    title_and_year,
)
from src.serving.catalog_additions import (
    TMDB_MOVIE_ID_OFFSET,
    decode_additions,
    tmdb_to_movie_id,
)
from src.serving.posters import decode_mapping, valid_poster_url

ADDITIONS_PREFIX = "catalog/tmdb-additions/"
ADDITIONS_VERSION_RE = re.compile(rf"{re.escape(ADDITIONS_PREFIX)}v([1-9][0-9]*)\.json")

DEFAULT_BACKFILL_MIN_YEAR = 2001
DEFAULT_BACKFILL_LIMIT = 1000
DEFAULT_BACKFILL_MIN_VOTES = 500
DEFAULT_INCREMENTAL_LIMIT = 30
DEFAULT_INCREMENTAL_MIN_VOTES = 100
DEFAULT_INCREMENTAL_LOOKBACK_DAYS = 30
DEFAULT_MAX_TOTAL_ADDITIONS = 2500

# Maps standard TMDB movie genre IDs to the MovieLens 1M genre vocabulary.
TMDB_GENRE_ID_TO_MOVIELENS: dict[int, str] = {
    28: "Action",
    12: "Adventure",
    16: "Animation",
    35: "Comedy",
    80: "Crime",
    99: "Documentary",
    18: "Drama",
    10751: "Children's",
    14: "Fantasy",
    36: "Drama",
    27: "Horror",
    10402: "Musical",
    9648: "Mystery",
    10749: "Romance",
    878: "Sci-Fi",
    53: "Thriller",
    10752: "War",
    37: "Western",
}

TMDB_GENRE_NAME_TO_MOVIELENS: dict[str, str] = {
    "action": "Action",
    "adventure": "Adventure",
    "animation": "Animation",
    "comedy": "Comedy",
    "crime": "Crime",
    "documentary": "Documentary",
    "drama": "Drama",
    "family": "Children's",
    "fantasy": "Fantasy",
    "history": "Drama",
    "horror": "Horror",
    "music": "Musical",
    "mystery": "Mystery",
    "romance": "Romance",
    "science fiction": "Sci-Fi",
    "thriller": "Thriller",
    "war": "War",
    "western": "Western",
}


def map_tmdb_genres(
    genre_ids: list[int] | None,
    *,
    genre_lookup: dict[int, str] | None = None,
) -> list[str]:
    """Map TMDB genre IDs to deduplicated MovieLens genre names."""
    if not genre_ids:
        return []
    mapped: list[str] = []
    seen: set[str] = set()
    for raw_id in genre_ids:
        if type(raw_id) is not int:
            continue
        ml_genre: str | None = None
        if genre_lookup and raw_id in genre_lookup:
            ml_genre = TMDB_GENRE_NAME_TO_MOVIELENS.get(genre_lookup[raw_id].strip().casefold())
        if ml_genre is None:
            ml_genre = TMDB_GENRE_ID_TO_MOVIELENS.get(raw_id)
        if ml_genre and ml_genre not in seen:
            seen.add(ml_genre)
            mapped.append(ml_genre)
    return mapped


def format_catalog_title(title: str, year: int) -> str:
    clean = title.strip()
    if re.search(rf"\({year}\)\s*$", clean):
        return clean
    return f"{clean} ({year})"


class TMDBDiscoverClient:
    """Rate-limited TMDB client for curated movie discovery."""

    def __init__(self, token: str, session=None, sleep=time.sleep):
        if not token.strip():
            raise ValueError("Set the TMDB_READ_TOKEN Actions secret before ingesting TMDB movies.")
        self.session = session or requests.Session()
        self.headers = {"Authorization": f"Bearer {token.strip()}", "accept": "application/json"}
        self.sleep = sleep

    def _get_json(self, url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        for attempt in range(4):
            self.sleep(0.2)
            response = self.session.get(
                url,
                headers=self.headers,
                params=params,
                timeout=20,
            )
            if response.status_code == 429 or response.status_code >= 500:
                if attempt < 3:
                    retry_after = response.headers.get("Retry-After", "")
                    delay = min(float(retry_after), 30) if retry_after.isdigit() else 2**attempt
                    self.sleep(delay)
                    continue
            response.raise_for_status()
            return response.json()
        raise RuntimeError("TMDB retry limit reached.")  # pragma: no cover

    def get_genres(self) -> dict[int, str]:
        payload = self._get_json(
            "https://api.themoviedb.org/3/genre/movie/list",
            params={"language": "en-US"},
        )
        return {
            int(item["id"]): str(item["name"])
            for item in payload.get("genres", [])
            if isinstance(item, dict) and "id" in item and "name" in item
        }

    def discover_movies(
        self,
        *,
        release_date_gte: str,
        release_date_lte: str,
        min_votes: int,
        sort_by: str,
        max_results: int,
        max_pages: int | None = None,
    ) -> list[dict[str, Any]]:
        if max_results <= 0:
            return []
        # Fetch enough pages to allow headroom for deduplication while staying bounded.
        page_cap = min(max_pages or max(5, (max_results // 20) * 3 + 2), 500)
        collected: list[dict[str, Any]] = []
        for page in range(1, page_cap + 1):
            payload = self._get_json(
                "https://api.themoviedb.org/3/discover/movie",
                params={
                    "include_adult": "false",
                    "include_video": "false",
                    "language": "en-US",
                    "primary_release_date.gte": release_date_gte,
                    "primary_release_date.lte": release_date_lte,
                    "vote_count.gte": int(min_votes),
                    "sort_by": sort_by,
                    "page": page,
                },
            )
            results = payload.get("results", [])
            if not results:
                break
            collected.extend(results)
            total_pages = int(payload.get("total_pages", page))
            if page >= total_pages or len(collected) >= max_results * 2:
                break
        return collected


def encode_additions(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _extract_base_signatures(base_catalog: bytes) -> set[tuple[str, int]]:
    signatures: set[tuple[str, int]] = set()
    for row in csv.DictReader(io.StringIO(base_catalog.decode("utf-8"))):
        titles, year = title_and_year(row)
        if year is None:
            continue
        for title in titles:
            norm = normalize_title(title)
            if norm:
                signatures.add((norm, year))
    return signatures


def _extract_existing_poster_tmdb_ids(
    poster_mapping_bytes: bytes | None, base_catalog: bytes
) -> set[int]:
    if not poster_mapping_bytes:
        return set()
    decode_mapping(poster_mapping_bytes, base_catalog)
    payload = json.loads(poster_mapping_bytes)
    return {int(row["tmdb_id"]) for row in payload.get("posters", [])}


def merge_discovered_movies(
    candidates: list[dict[str, Any]],
    *,
    base_catalog: bytes,
    base_catalog_key: str,
    existing_additions: list[dict[str, Any]] | None = None,
    existing_poster_tmdb_ids: set[int] | None = None,
    genre_lookup: dict[int, str] | None = None,
    limit: int = DEFAULT_INCREMENTAL_LIMIT,
    max_total: int = DEFAULT_MAX_TOTAL_ADDITIONS,
    now: datetime | None = None,
) -> tuple[dict[str, Any], int]:
    """Filter, map, deduplicate, and merge TMDB candidates into the additions payload."""
    prior = list(existing_additions or [])
    known_tmdb_ids = set(existing_poster_tmdb_ids or set())
    known_signatures = _extract_base_signatures(base_catalog)

    merged: list[dict[str, Any]] = []
    for item in prior:
        tmdb_id = int(item["tmdb_id"])
        known_tmdb_ids.add(tmdb_id)
        titles, year = title_and_year(
            {"title": item["title"], "release_year": str(item["release_year"])}
        )
        if year is not None:
            for title in titles:
                norm = normalize_title(title)
                if norm:
                    known_signatures.add((norm, year))
        merged.append(
            {
                "movie_id": int(item["movie_id"]),
                "tmdb_id": tmdb_id,
                "title": str(item["title"]),
                "genres": list(item["genres"]),
                "release_year": int(item["release_year"]),
                "poster_url": item.get("poster_url"),
                "vote_count": int(item.get("vote_count", 0)),
                "popularity": float(item.get("popularity", 0.0)),
            }
        )

    stats: Counter[str] = Counter()
    added = 0
    remaining_capacity = max(0, max_total - len(merged))
    add_cap = min(max(0, limit), remaining_capacity)

    for raw in candidates:
        if added >= add_cap:
            break
        if raw.get("adult") is True:
            stats["skipped_adult"] += 1
            continue

        tmdb_id = raw.get("id")
        if type(tmdb_id) is not int or tmdb_id <= 0:
            stats["invalid_id"] += 1
            continue
        if tmdb_id in known_tmdb_ids:
            stats["duplicate_tmdb_id"] += 1
            continue

        release_date = str(raw.get("release_date") or "").strip()
        year_match = re.fullmatch(r"(\d{4})-\d{2}-\d{2}", release_date)
        if not year_match:
            stats["missing_year"] += 1
            continue
        year = int(year_match.group(1))

        raw_title = str(raw.get("title") or "").strip()
        raw_original = str(raw.get("original_title") or "").strip()
        if not raw_title:
            stats["missing_title"] += 1
            continue

        candidate_norms = {
            normalize_title(name) for name in (raw_title, raw_original) if normalize_title(name)
        }
        if any((norm, year) in known_signatures for norm in candidate_norms):
            stats["duplicate_title_year"] += 1
            continue

        genres = map_tmdb_genres(raw.get("genre_ids"), genre_lookup=genre_lookup)
        if not genres:
            stats["unmapped_genres"] += 1
            continue

        poster_path = str(raw.get("poster_path") or "").strip()
        candidate_poster = f"https://image.tmdb.org/t/p/w185{poster_path}" if poster_path else None
        poster_url = (
            candidate_poster if candidate_poster and valid_poster_url(candidate_poster) else None
        )
        if poster_url is None:
            stats["without_poster"] += 1

        vote_count = int(raw.get("vote_count") or 0)
        popularity = round(float(raw.get("popularity") or 0.0), 4)
        movie_id = tmdb_to_movie_id(tmdb_id)
        if movie_id < TMDB_MOVIE_ID_OFFSET:
            raise ValueError("Computed movie_id below offset.")

        merged.append(
            {
                "movie_id": movie_id,
                "tmdb_id": tmdb_id,
                "title": format_catalog_title(raw_title, year),
                "genres": genres,
                "release_year": year,
                "poster_url": poster_url,
                "vote_count": max(0, vote_count),
                "popularity": max(0.0, popularity),
            }
        )
        known_tmdb_ids.add(tmdb_id)
        for norm in candidate_norms:
            known_signatures.add((norm, year))
        added += 1

    merged.sort(key=lambda item: item["movie_id"])
    stats["added"] = added
    stats["total"] = len(merged)

    timestamp = (now or datetime.now(UTC)).astimezone(UTC).isoformat(timespec="seconds")
    payload = {
        "schema_version": 1,
        "base_catalog_key": base_catalog_key,
        "base_catalog_sha256": sha256_hex(base_catalog),
        "updated_at_utc": timestamp,
        "movies": merged,
        "counts": dict(sorted(stats.items())),
    }
    # Validate round-trip before publishing.
    decode_additions(encode_additions(payload))
    return payload, added


def latest_additions_key(client, bucket: str) -> tuple[int, str] | None:
    """Return ``(version, key)`` for the highest published TMDB additions sidecar, or ``None``."""
    versions: list[tuple[int, str]] = []
    request: dict[str, Any] = {"Bucket": bucket, "Prefix": ADDITIONS_PREFIX}
    while True:
        page = client.list_objects_v2(**request)
        for entry in page.get("Contents", []):
            key = entry["Key"]
            match = ADDITIONS_VERSION_RE.fullmatch(key)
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


def publish(
    client,
    bucket: str,
    tmdb: TMDBDiscoverClient,
    *,
    mode: str = "incremental",
    catalog_key: str = DEFAULT_CATALOG_KEY,
    limit: int | None = None,
    min_votes: int | None = None,
    min_year: int = DEFAULT_BACKFILL_MIN_YEAR,
    lookback_days: int = DEFAULT_INCREMENTAL_LOOKBACK_DAYS,
    max_total: int = DEFAULT_MAX_TOTAL_ADDITIONS,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Fetch curated TMDB movies and publish the next immutable additions version to B2."""
    if mode not in {"backfill", "incremental"}:
        raise ValueError(f"Unsupported mode: {mode!r}")

    current_time = (now or datetime.now(UTC)).astimezone(UTC)
    today = current_time.date()
    base_catalog = _load_verified_base_catalog(client, bucket, catalog_key)

    poster_key = mapping_key(catalog_key)
    poster_bytes = (
        download(client, bucket, poster_key) if head(client, bucket, poster_key) else None
    )
    existing_poster_tmdb_ids = _extract_existing_poster_tmdb_ids(poster_bytes, base_catalog)

    latest = latest_additions_key(client, bucket)
    existing_additions: list[dict[str, Any]] = []
    next_version = 1
    if latest is not None:
        latest_ver, latest_key = latest
        existing_additions = decode_additions(download(client, bucket, latest_key))
        next_version = latest_ver + 1

    if mode == "backfill":
        resolved_limit = limit if limit is not None else DEFAULT_BACKFILL_LIMIT
        resolved_min_votes = min_votes if min_votes is not None else DEFAULT_BACKFILL_MIN_VOTES
        date_gte = f"{min_year}-01-01"
        date_lte = today.isoformat()
        sort_by = "vote_count.desc"
    else:
        resolved_limit = limit if limit is not None else DEFAULT_INCREMENTAL_LIMIT
        resolved_min_votes = min_votes if min_votes is not None else DEFAULT_INCREMENTAL_MIN_VOTES
        date_gte = (today - timedelta(days=lookback_days)).isoformat()
        date_lte = today.isoformat()
        sort_by = "popularity.desc"

    genre_lookup = tmdb.get_genres()
    candidates = tmdb.discover_movies(
        release_date_gte=date_gte,
        release_date_lte=date_lte,
        min_votes=resolved_min_votes,
        sort_by=sort_by,
        max_results=resolved_limit,
    )

    payload, added = merge_discovered_movies(
        candidates,
        base_catalog=base_catalog,
        base_catalog_key=catalog_key,
        existing_additions=existing_additions,
        existing_poster_tmdb_ids=existing_poster_tmdb_ids,
        genre_lookup=genre_lookup,
        limit=resolved_limit,
        max_total=max_total,
        now=current_time,
    )

    if added == 0 and latest is not None:
        return {
            "published": False,
            "skipped": True,
            "mode": mode,
            "latest_key": latest[1],
            "counts": payload["counts"],
        }

    output_key = f"{ADDITIONS_PREFIX}v{next_version}.json"
    data = encode_additions(payload)
    upload_result = upload_verified(client, bucket, output_key, data, "application/json")
    return {
        "published": True,
        "skipped": False,
        "mode": mode,
        "additions": upload_result,
        "counts": payload["counts"],
    }


def stage(
    client,
    bucket: str,
    output: Path,
    *,
    additions_key: str | None = None,
    catalog_key: str = DEFAULT_CATALOG_KEY,
    catalog_path: Path | None = None,
) -> dict[str, Any]:
    """Download and validate the latest (or pinned) TMDB additions file for Oracle staging."""
    resolved_key = additions_key.strip() if additions_key and additions_key.strip() else None
    if resolved_key is None:
        latest = latest_additions_key(client, bucket)
        resolved_key = latest[1] if latest is not None else None

    if resolved_key is None or head(client, bucket, resolved_key) is None:
        if additions_key and additions_key.strip():
            raise FileNotFoundError(f"Requested additions key not found in B2: {additions_key}")
        catalog_sha = (
            sha256_hex(catalog_path.read_bytes()) if catalog_path and catalog_path.is_file() else ""
        )
        data = encode_additions(
            {
                "schema_version": 1,
                "base_catalog_key": catalog_key,
                "base_catalog_sha256": catalog_sha,
                "updated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                "movies": [],
                "counts": {"added": 0, "total": 0},
            }
        )
        available = False
        movie_count = 0
    else:
        data = download(client, bucket, resolved_key)
        movies = decode_additions(data)
        available = True
        movie_count = len(movies)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(data)
    return {
        "additions_key": resolved_key,
        "available": available,
        "movie_count": movie_count,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    pub = subparsers.add_parser("publish", help="Fetch curated TMDB movies and publish to B2.")
    pub.add_argument("--mode", choices=["incremental", "backfill"], default="incremental")
    pub.add_argument("--catalog-key", default=DEFAULT_CATALOG_KEY)
    pub.add_argument("--limit", type=int, default=None)
    pub.add_argument("--min-votes", type=int, default=None)
    pub.add_argument("--min-year", type=int, default=DEFAULT_BACKFILL_MIN_YEAR)
    pub.add_argument("--lookback-days", type=int, default=DEFAULT_INCREMENTAL_LOOKBACK_DAYS)
    pub.add_argument("--max-total", type=int, default=DEFAULT_MAX_TOTAL_ADDITIONS)

    stg = subparsers.add_parser("stage", help="Download and validate TMDB additions for staging.")
    stg.add_argument("--additions-key", default="")
    stg.add_argument("--catalog-key", default=DEFAULT_CATALOG_KEY)
    stg.add_argument("--catalog", type=Path, default=None)
    stg.add_argument("--output", type=Path, default=Path("artifacts/tmdb-additions.json"))

    args = parser.parse_args(argv)
    settings = StorageSettings.from_env()
    client = make_client(settings)

    if args.command == "publish":
        tmdb = TMDBDiscoverClient(os.getenv("TMDB_READ_TOKEN", ""))
        result = publish(
            client,
            settings.bucket,
            tmdb,
            mode=args.mode,
            catalog_key=args.catalog_key,
            limit=args.limit,
            min_votes=args.min_votes,
            min_year=args.min_year,
            lookback_days=args.lookback_days,
            max_total=args.max_total,
        )
    else:
        result = stage(
            client,
            settings.bucket,
            args.output,
            additions_key=args.additions_key,
            catalog_key=args.catalog_key,
            catalog_path=args.catalog,
        )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
