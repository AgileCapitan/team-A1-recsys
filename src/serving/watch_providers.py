"""Credential-free validation, caching, and region filtering for TMDB watch providers."""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

SUPPORTED_REGIONS: tuple[str, ...] = ("DE", "AT", "CH", "US", "GB", "FR", "ES")
DEFAULT_REGION = "DE"
MAX_PROVIDERS_PER_BUCKET = 20
ALLOWED_WATCH_LINK_PREFIX = "https://www.themoviedb.org/movie/"

logger = logging.getLogger(__name__)


def normalize_region(region: str | None, *, default: str = DEFAULT_REGION) -> str:
    """Normalize an ISO region code and validate it against SUPPORTED_REGIONS."""
    if region is None or not str(region).strip():
        return default
    code = str(region).strip().upper()
    if code not in SUPPORTED_REGIONS:
        supported = ", ".join(SUPPORTED_REGIONS)
        raise ValueError(f"Unsupported region {region!r}. Choose one of: {supported}.")
    return code


def sanitize_watch_link(link: object) -> str | None:
    """Allow only official TMDB movie watch-provider URLs."""
    if not isinstance(link, str):
        return None
    cleaned = link.strip()
    if not cleaned.startswith(ALLOWED_WATCH_LINK_PREFIX):
        return None
    return cleaned


def _clean_provider_names(values: object, *, field_name: str) -> list[str]:
    if values is None:
        return []
    if not isinstance(values, list):
        raise ValueError(f"{field_name} must be a list of strings.")
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in values:
        if not isinstance(item, str):
            raise ValueError(f"{field_name} entries must be strings.")
        value = item.strip()
        if value and value.casefold() not in seen:
            seen.add(value.casefold())
            cleaned.append(value)
            if len(cleaned) >= MAX_PROVIDERS_PER_BUCKET:
                break
    return cleaned


def decode_watch_providers(data: bytes) -> dict[int, dict[str, dict[str, Any]]]:
    """Validate and decode a watch-providers sidecar into a movie_id -> region map."""
    payload = json.loads(data)
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("Unsupported watch-providers schema.")

    raw_movies = payload.get("movies")
    if not isinstance(raw_movies, list):
        raise ValueError("Watch-providers payload must contain a movies list.")

    providers_by_movie: dict[int, dict[str, dict[str, Any]]] = {}
    for entry in raw_movies:
        if not isinstance(entry, dict):
            raise ValueError("Each watch-providers entry must be a JSON object.")

        movie_id = entry.get("movie_id")
        tmdb_id = entry.get("tmdb_id")
        if type(movie_id) is not int or movie_id <= 0 or movie_id in providers_by_movie:
            raise ValueError(f"Invalid or duplicate movie_id in watch providers: {movie_id!r}")
        if type(tmdb_id) is not int or tmdb_id <= 0:
            raise ValueError(f"Invalid tmdb_id in watch providers for movie_id {movie_id}.")

        raw_regions = entry.get("regions", {})
        if not isinstance(raw_regions, dict):
            raise ValueError(f"Invalid regions mapping for movie_id {movie_id}.")

        regions: dict[str, dict[str, Any]] = {}
        for region_key, region_entry in raw_regions.items():
            if not isinstance(region_key, str):
                raise ValueError(f"Region key must be a string for movie_id {movie_id}.")
            code = region_key.strip().upper()
            if code not in SUPPORTED_REGIONS:
                continue
            if not isinstance(region_entry, dict):
                raise ValueError(
                    f"Region entry must be a JSON object for movie_id {movie_id}, region {code}."
                )

            flatrate = _clean_provider_names(
                region_entry.get("flatrate", []), field_name="flatrate"
            )
            free = _clean_provider_names(region_entry.get("free", []), field_name="free")
            rent = _clean_provider_names(region_entry.get("rent", []), field_name="rent")
            buy = _clean_provider_names(region_entry.get("buy", []), field_name="buy")
            raw_link = region_entry.get("link")
            if raw_link is not None and not isinstance(raw_link, str):
                raise ValueError(f"Invalid link for movie_id {movie_id}, region {code}.")
            link = sanitize_watch_link(raw_link)

            if flatrate or free or rent or buy or link:
                regions[code] = {
                    "flatrate": flatrate,
                    "free": free,
                    "rent": rent,
                    "buy": buy,
                    "link": link,
                }

        providers_by_movie[movie_id] = regions

    return providers_by_movie


@lru_cache(maxsize=8)
def _load_cached(path: Path, stamp: tuple[int, int, int]) -> dict[int, dict[str, dict[str, Any]]]:
    try:
        return decode_watch_providers(path.read_bytes())
    except (OSError, ValueError, KeyError, TypeError):
        logger.warning(
            "Watch providers unavailable or invalid at %s; continuing without streaming filter.",
            path,
        )
        return {}


def load_watch_providers(path: Path | str | None) -> dict[int, dict[str, dict[str, Any]]]:
    """Load and validate staged watch providers, reloading when replaced on disk."""
    if path is None:
        return {}
    resolved = Path(path)
    try:
        stat = resolved.stat()
    except OSError:
        return {}
    stamp = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
    return _load_cached(resolved, stamp)


def list_region_providers(
    providers_by_movie: dict[int, dict[str, dict[str, Any]]],
    region: str = DEFAULT_REGION,
) -> list[str]:
    """Return sorted unique subscription/free streaming provider names available in a region."""
    code = normalize_region(region)
    canonical_by_key: dict[str, str] = {}
    for regions in providers_by_movie.values():
        region_entry = regions.get(code)
        if not region_entry:
            continue
        for bucket in ("flatrate", "free"):
            for name in region_entry.get(bucket, ()):
                key = name.casefold()
                canonical_by_key.setdefault(key, name)
    return sorted(canonical_by_key.values(), key=str.casefold)


def movie_matches_providers(
    movie_regions: dict[str, dict[str, Any]] | None,
    region: str,
    selected_providers: set[str],
) -> bool:
    """Return True if the movie streams (flatrate or free) on any selected provider in region."""
    if not selected_providers:
        return True
    if not movie_regions:
        return False
    code = normalize_region(region)
    region_entry = movie_regions.get(code)
    if not region_entry:
        return False
    normalized_selected = {name.strip().casefold() for name in selected_providers if name.strip()}
    if not normalized_selected:
        return True
    available = {
        name.casefold() for bucket in ("flatrate", "free") for name in region_entry.get(bucket, ())
    }
    return not normalized_selected.isdisjoint(available)


def format_movie_watch_providers(
    movie_regions: dict[str, dict[str, Any]] | None,
    region: str = DEFAULT_REGION,
) -> dict[str, Any] | None:
    """Format region-specific watch provider availability for API responses."""
    if not movie_regions:
        return None
    code = normalize_region(region)
    entry = movie_regions.get(code)
    if not entry:
        return None
    flatrate = list(entry.get("flatrate", []))
    free = list(entry.get("free", []))
    rent = list(entry.get("rent", []))
    buy = list(entry.get("buy", []))
    link = entry.get("link")
    if not (flatrate or free or rent or buy or link):
        return None
    return {
        "region": code,
        "flatrate": flatrate,
        "free": free,
        "rent": rent,
        "buy": buy,
        "link": link,
    }
