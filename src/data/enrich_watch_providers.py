"""Weekly TMDB watch-provider (JustWatch) enrichment CLI and B2 staging."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

from src.data.enrich_tmdb_metadata import _collect_source_tmdb_pairs, _load_verified_base_catalog
from src.data.storage import StorageSettings, download, head, make_client, upload_verified
from src.data.tmdb_posters import DEFAULT_CATALOG_KEY
from src.serving.watch_providers import (
    MAX_PROVIDERS_PER_BUCKET,
    SUPPORTED_REGIONS,
    decode_watch_providers,
    sanitize_watch_link,
)

WATCH_PROVIDERS_PREFIX = "catalog/watch-providers/"
WATCH_PROVIDERS_VERSION_RE = re.compile(rf"{re.escape(WATCH_PROVIDERS_PREFIX)}v([1-9][0-9]*)\.json")


def _extract_provider_bucket(items: object) -> list[str]:
    if not isinstance(items, list):
        return []
    ordered = sorted(
        (item for item in items if isinstance(item, dict)),
        key=lambda item: (
            int(item["display_priority"])
            if isinstance(item.get("display_priority"), int)
            else 9999,
            str(item.get("provider_name") or "").casefold(),
        ),
    )
    names: list[str] = []
    seen: set[str] = set()
    for item in ordered:
        name = str(item.get("provider_name") or "").strip()
        if name and name.casefold() not in seen:
            seen.add(name.casefold())
            names.append(name)
            if len(names) >= MAX_PROVIDERS_PER_BUCKET:
                break
    return names


def parse_tmdb_watch_providers(
    movie_id: int,
    tmdb_id: int,
    raw: dict[str, Any],
    *,
    regions: tuple[str, ...] = SUPPORTED_REGIONS,
) -> dict[str, Any]:
    """Extract compact per-region JustWatch availability from TMDB watch/providers payload."""
    results = raw.get("results") if isinstance(raw.get("results"), dict) else {}
    extracted_regions: dict[str, dict[str, Any]] = {}

    for region in regions:
        region_raw = results.get(region)
        if not isinstance(region_raw, dict):
            continue
        flatrate = _extract_provider_bucket(region_raw.get("flatrate"))
        free_items: list[Any] = []
        if isinstance(region_raw.get("free"), list):
            free_items.extend(region_raw["free"])
        if isinstance(region_raw.get("ads"), list):
            free_items.extend(region_raw["ads"])
        free = _extract_provider_bucket(free_items)
        rent = _extract_provider_bucket(region_raw.get("rent"))
        buy = _extract_provider_bucket(region_raw.get("buy"))
        link = sanitize_watch_link(region_raw.get("link"))
        if flatrate or free or rent or buy or link:
            extracted_regions[region] = {
                "flatrate": flatrate,
                "free": free,
                "rent": rent,
                "buy": buy,
                "link": link,
            }

    return {
        "movie_id": int(movie_id),
        "tmdb_id": int(tmdb_id),
        "regions": extracted_regions,
    }


class TMDBWatchProvidersClient:
    """Rate-limited TMDB client fetching JustWatch watch/providers data per tmdb_id."""

    def __init__(self, token: str, session=None, sleep=time.sleep):
        if not token.strip():
            raise ValueError(
                "Set the TMDB_READ_TOKEN Actions secret before enriching watch providers."
            )
        self.session = session or requests.Session()
        self.headers = {"Authorization": f"Bearer {token.strip()}", "accept": "application/json"}
        self.sleep = sleep

    def get_watch_providers(self, tmdb_id: int) -> dict[str, Any] | None:
        url = f"https://api.themoviedb.org/3/movie/{int(tmdb_id)}/watch/providers"
        for attempt in range(4):
            self.sleep(0.2)
            response = self.session.get(url, headers=self.headers, timeout=20)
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
        raise RuntimeError("TMDB watch-providers retry limit reached.")  # pragma: no cover


def encode_watch_providers(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def latest_watch_providers_key(client, bucket: str) -> tuple[int, str] | None:
    """Return ``(version, key)`` for the highest published watch-providers sidecar, or ``None``."""
    versions: list[tuple[int, str]] = []
    request: dict[str, Any] = {"Bucket": bucket, "Prefix": WATCH_PROVIDERS_PREFIX}
    while True:
        page = client.list_objects_v2(**request)
        for entry in page.get("Contents", []):
            key = entry["Key"]
            match = WATCH_PROVIDERS_VERSION_RE.fullmatch(key)
            if match:
                versions.append((int(match.group(1)), key))
        if not page.get("IsTruncated"):
            break
        request["ContinuationToken"] = page["NextContinuationToken"]
    if not versions:
        return None
    return max(versions)


def enrich_watch_providers(
    source_pairs: dict[int, int],
    *,
    tmdb: TMDBWatchProvidersClient,
    base_catalog_key: str,
    existing_providers: dict[int, dict[str, dict[str, Any]]] | None = None,
    limit: int | None = None,
    only_missing: bool = False,
    now: datetime | None = None,
) -> tuple[dict[str, Any], bool]:
    """Fetch JustWatch availability for catalog movies and return (payload, changed)."""
    existing = existing_providers or {}
    merged: dict[int, dict[str, Any]] = {
        int(mid): {
            "movie_id": int(mid),
            "tmdb_id": int(source_pairs[int(mid)]),
            "regions": dict(regions),
        }
        for mid, regions in existing.items()
        if int(mid) in source_pairs
    }
    stats: Counter[str] = Counter()

    if only_missing:
        target_ids = sorted(mid for mid in source_pairs if mid not in merged)
    else:
        target_ids = sorted(source_pairs)

    if limit is not None:
        target_ids = target_ids[: max(0, int(limit))]

    for movie_id in target_ids:
        tmdb_id = source_pairs[movie_id]
        raw = tmdb.get_watch_providers(tmdb_id)
        if raw is None:
            stats["not_found"] += 1
            continue
        parsed = parse_tmdb_watch_providers(movie_id, tmdb_id, raw)
        merged[movie_id] = parsed
        stats["fetched"] += 1

    ordered_movies = [merged[mid] for mid in sorted(merged)]
    stats["total"] = len(ordered_movies)
    stats["with_regions"] = sum(1 for item in ordered_movies if item["regions"])

    normalized_existing = {
        int(mid): regions for mid, regions in sorted(existing.items()) if int(mid) in source_pairs
    }
    normalized_next = {item["movie_id"]: item["regions"] for item in ordered_movies}
    changed = normalized_next != normalized_existing

    timestamp = (now or datetime.now(UTC)).astimezone(UTC).isoformat(timespec="seconds")
    payload = {
        "schema_version": 1,
        "base_catalog_key": base_catalog_key,
        "regions": list(SUPPORTED_REGIONS),
        "updated_at_utc": timestamp,
        "movies": ordered_movies,
        "counts": dict(sorted(stats.items())),
    }
    decode_watch_providers(encode_watch_providers(payload))
    return payload, changed


def publish(
    client,
    bucket: str,
    tmdb: TMDBWatchProvidersClient,
    *,
    catalog_key: str = DEFAULT_CATALOG_KEY,
    limit: int | None = None,
    only_missing: bool = False,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Fetch TMDB watch providers and publish the next immutable version to B2 if changed."""
    current_time = (now or datetime.now(UTC)).astimezone(UTC)
    base_catalog = _load_verified_base_catalog(client, bucket, catalog_key)
    source_pairs = _collect_source_tmdb_pairs(client, bucket, catalog_key, base_catalog)

    latest = latest_watch_providers_key(client, bucket)
    existing_providers: dict[int, dict[str, dict[str, Any]]] = {}
    next_version = 1
    if latest is not None:
        latest_ver, latest_key = latest
        existing_providers = decode_watch_providers(download(client, bucket, latest_key))
        next_version = latest_ver + 1

    payload, changed = enrich_watch_providers(
        source_pairs,
        tmdb=tmdb,
        base_catalog_key=catalog_key,
        existing_providers=existing_providers,
        limit=limit,
        only_missing=only_missing,
        now=current_time,
    )

    if not changed and latest is not None:
        return {
            "published": False,
            "skipped": True,
            "latest_key": latest[1],
            "counts": payload["counts"],
        }

    output_key = f"{WATCH_PROVIDERS_PREFIX}v{next_version}.json"
    data = encode_watch_providers(payload)
    upload_result = upload_verified(client, bucket, output_key, data, "application/json")
    return {
        "published": True,
        "skipped": False,
        "watch_providers": upload_result,
        "counts": payload["counts"],
    }


def stage(
    client,
    bucket: str,
    output: Path,
    *,
    providers_key: str | None = None,
    catalog_key: str = DEFAULT_CATALOG_KEY,
) -> dict[str, Any]:
    """Download and validate the latest (or pinned) watch-providers sidecar for Oracle staging."""
    resolved_key = providers_key.strip() if providers_key and providers_key.strip() else None
    if resolved_key is None:
        latest = latest_watch_providers_key(client, bucket)
        resolved_key = latest[1] if latest is not None else None

    if resolved_key is None or head(client, bucket, resolved_key) is None:
        if providers_key and providers_key.strip():
            raise FileNotFoundError(
                f"Requested watch-providers key not found in B2: {providers_key}"
            )
        data = encode_watch_providers(
            {
                "schema_version": 1,
                "base_catalog_key": catalog_key,
                "regions": list(SUPPORTED_REGIONS),
                "updated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                "movies": [],
                "counts": {"total": 0, "with_regions": 0},
            }
        )
        available = False
        movie_count = 0
    else:
        data = download(client, bucket, resolved_key)
        movies = decode_watch_providers(data)
        available = True
        movie_count = len(movies)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(data)
    return {
        "providers_key": resolved_key,
        "available": available,
        "movie_count": movie_count,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    pub = subparsers.add_parser("publish", help="Fetch TMDB watch providers and publish to B2.")
    pub.add_argument("--catalog-key", default=DEFAULT_CATALOG_KEY)
    pub.add_argument("--limit", type=int, default=None)
    pub.add_argument("--only-missing", action="store_true")

    stg = subparsers.add_parser("stage", help="Download and validate watch providers for staging.")
    stg.add_argument("--providers-key", default="")
    stg.add_argument("--catalog-key", default=DEFAULT_CATALOG_KEY)
    stg.add_argument("--output", type=Path, default=Path("artifacts/watch-providers.json"))

    args = parser.parse_args(argv)
    settings = StorageSettings.from_env()
    client = make_client(settings)

    if args.command == "publish":
        tmdb = TMDBWatchProvidersClient(os.getenv("TMDB_READ_TOKEN", ""))
        result = publish(
            client,
            settings.bucket,
            tmdb,
            catalog_key=args.catalog_key,
            limit=args.limit,
            only_missing=args.only_missing,
        )
    else:
        result = stage(
            client,
            settings.bucket,
            args.output,
            providers_key=args.providers_key,
            catalog_key=args.catalog_key,
        )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
