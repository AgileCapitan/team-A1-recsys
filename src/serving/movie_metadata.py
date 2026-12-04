"""Credential-free validation, cached loading, and search for TMDB movie metadata."""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any

MAX_DIRECTORS = 5
MAX_CAST = 8
MAX_KEYWORDS = 10
MAX_OVERVIEW_CHARS = 400
MAX_RUNTIME_MINUTES = 1500

logger = logging.getLogger(__name__)


def normalize_search_text(text: str) -> str:
    """Fold case, strip accents, and collapse punctuation/whitespace for forgiving search."""
    folded = unicodedata.normalize("NFKD", text.casefold())
    cleaned = "".join(
        char if (char.isalnum() or char.isspace()) else " "
        for char in folded
        if not unicodedata.combining(char)
    )
    return re.sub(r"\s+", " ", cleaned).strip()


def _clean_string_list(values: object, *, field_name: str, limit: int) -> list[str]:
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
            if len(cleaned) >= limit:
                break
    return cleaned


def decode_metadata(data: bytes) -> dict[int, dict[str, Any]]:
    """Validate and decode a TMDB movie metadata sidecar into a movie_id-indexed map."""
    payload = json.loads(data)
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("Unsupported movie metadata schema.")

    raw_movies = payload.get("movies")
    if not isinstance(raw_movies, list):
        raise ValueError("Movie metadata payload must contain a movies list.")

    metadata: dict[int, dict[str, Any]] = {}
    for entry in raw_movies:
        if not isinstance(entry, dict):
            raise ValueError("Each movie metadata entry must be a JSON object.")

        movie_id = entry.get("movie_id")
        tmdb_id = entry.get("tmdb_id")
        if type(movie_id) is not int or movie_id <= 0 or movie_id in metadata:
            raise ValueError(f"Invalid or duplicate movie_id in metadata: {movie_id!r}")
        if type(tmdb_id) is not int or tmdb_id <= 0:
            raise ValueError(f"Invalid tmdb_id in metadata for movie_id {movie_id}.")

        directors = _clean_string_list(
            entry.get("directors", []), field_name="directors", limit=MAX_DIRECTORS
        )
        cast = _clean_string_list(entry.get("cast", []), field_name="cast", limit=MAX_CAST)
        keywords = _clean_string_list(
            entry.get("keywords", []), field_name="keywords", limit=MAX_KEYWORDS
        )

        runtime_minutes = entry.get("runtime_minutes")
        if runtime_minutes is not None:
            if type(runtime_minutes) is not int or not 1 <= runtime_minutes <= MAX_RUNTIME_MINUTES:
                raise ValueError(
                    f"Invalid runtime_minutes {runtime_minutes!r} for movie_id {movie_id}."
                )

        raw_overview = entry.get("overview")
        if raw_overview is not None and not isinstance(raw_overview, str):
            raise ValueError(f"Invalid overview for movie_id {movie_id}.")
        overview = raw_overview.strip() if isinstance(raw_overview, str) else None
        if overview == "":
            overview = None

        metadata[movie_id] = {
            "movie_id": movie_id,
            "tmdb_id": tmdb_id,
            "directors": directors,
            "cast": cast,
            "runtime_minutes": runtime_minutes,
            "overview": overview,
            "keywords": keywords,
        }

    return metadata


@lru_cache(maxsize=8)
def _load_cached(path: Path, stamp: tuple[int, int, int]) -> dict[int, dict[str, Any]]:
    try:
        return decode_metadata(path.read_bytes())
    except (OSError, ValueError, KeyError, TypeError):
        logger.warning(
            "Movie metadata unavailable or invalid at %s; continuing without enriched metadata.",
            path,
        )
        return {}


def load_movie_metadata(path: Path | str | None) -> dict[int, dict[str, Any]]:
    """Load and validate staged TMDB movie metadata, reloading on artifact replacement."""
    if path is None:
        return {}
    resolved = Path(path)
    try:
        stat = resolved.stat()
    except OSError:
        return {}
    stamp = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
    return _load_cached(resolved, stamp)


def search_catalog_movies(
    catalog_movies: list[dict[str, Any]],
    metadata_by_id: dict[int, dict[str, Any]],
    query: str,
    *,
    limit: int = 20,
    popularity_rank: dict[int, int] | None = None,
) -> list[dict[str, Any]]:
    """Search catalog movies across title, directors, cast, genres, keywords, and release year."""
    norm_query = normalize_search_text(query)
    if not norm_query or limit < 1:
        return []

    tokens = norm_query.split()
    ranks = popularity_rank or {}
    scored: list[tuple[float, int, str, int, dict[str, Any]]] = []

    for movie in catalog_movies:
        movie_id = int(movie["movie_id"])
        meta = metadata_by_id.get(movie_id, {})

        title = str(movie.get("title", ""))
        norm_title = normalize_search_text(title)
        title_without_year = re.sub(r"\s*\(\d{4}\)\s*$", "", title).strip()
        norm_title_clean = normalize_search_text(title_without_year)

        directors = list(meta.get("directors", []))
        cast = list(meta.get("cast", []))
        keywords = list(meta.get("keywords", []))
        genres = list(movie.get("genres", []))
        release_year = movie.get("release_year")
        year_str = str(release_year) if release_year is not None else ""

        norm_directors = [normalize_search_text(d) for d in directors]
        norm_cast = [normalize_search_text(c) for c in cast]
        norm_keywords = [normalize_search_text(k) for k in keywords]
        norm_genres = [normalize_search_text(g) for g in genres]

        haystack = " ".join(
            part
            for part in [
                norm_title,
                *norm_directors,
                *norm_cast,
                *norm_genres,
                *norm_keywords,
                year_str,
            ]
            if part
        )
        if not all(token in haystack for token in tokens):
            continue

        score = 0.0
        if norm_query in {norm_title, norm_title_clean}:
            score += 100.0
        elif norm_title_clean.startswith(norm_query) or norm_title.startswith(norm_query):
            score += 75.0
        elif norm_query in norm_title:
            score += 55.0

        if any(norm_query == d for d in norm_directors):
            score += 65.0
        elif any(norm_query in d for d in norm_directors):
            score += 50.0

        for idx, actor in enumerate(norm_cast):
            if norm_query == actor:
                score += 60.0 - min(idx, 5) * 1.5
                break
            if norm_query in actor:
                score += 45.0 - min(idx, 5) * 1.5
                break

        if any(norm_query == kw for kw in norm_keywords):
            score += 35.0
        elif any(norm_query in kw for kw in norm_keywords):
            score += 25.0

        if any(norm_query == g for g in norm_genres):
            score += 30.0
        elif any(norm_query in g for g in norm_genres):
            score += 20.0

        if year_str and norm_query == year_str:
            score += 25.0

        # Reward multi-token matches across distinct fields (e.g. "nolan 2010", "dicaprio sci fi").
        for token in tokens:
            if token in norm_title:
                score += 8.0
            if any(token in d for d in norm_directors):
                score += 7.0
            if any(token in c for c in norm_cast):
                score += 6.0
            if any(token in kw for kw in norm_keywords):
                score += 4.0
            if any(token in g for g in norm_genres):
                score += 3.0
            if year_str and token == year_str:
                score += 4.0

        pop_order = ranks.get(movie_id, 10_000_000)
        scored.append((-score, pop_order, title.casefold(), movie_id, movie))

    scored.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    return [item[4] for item in scored[:limit]]
