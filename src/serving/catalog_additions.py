"""Credential-free validation and loading of curated TMDB catalog additions."""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

from src.serving.posters import valid_poster_url

TMDB_MOVIE_ID_OFFSET = 1_000_000
MIN_RELEASE_YEAR = 1880
MAX_RELEASE_YEAR = 2100

logger = logging.getLogger(__name__)


def tmdb_to_movie_id(tmdb_id: int) -> int:
    """Map a positive TMDB ID to a deterministic, non-colliding catalog movie_id."""
    if type(tmdb_id) is not int or tmdb_id <= 0:
        raise ValueError(f"Invalid tmdb_id: {tmdb_id!r}")
    return TMDB_MOVIE_ID_OFFSET + tmdb_id


def decode_additions(data: bytes) -> list[dict[str, Any]]:
    """Validate and decode an immutable TMDB catalog additions JSON sidecar."""
    payload = json.loads(data)
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("Unsupported catalog additions schema.")

    raw_movies = payload.get("movies")
    if not isinstance(raw_movies, list):
        raise ValueError("Catalog additions payload must contain a movies list.")

    seen_movie_ids: set[int] = set()
    seen_tmdb_ids: set[int] = set()
    movies: list[dict[str, Any]] = []

    for entry in raw_movies:
        if not isinstance(entry, dict):
            raise ValueError("Each catalog addition must be a JSON object.")

        tmdb_id = entry.get("tmdb_id")
        movie_id = entry.get("movie_id")
        if type(tmdb_id) is not int or tmdb_id <= 0:
            raise ValueError("Invalid tmdb_id in catalog additions.")
        if type(movie_id) is not int or movie_id != tmdb_to_movie_id(tmdb_id):
            raise ValueError(
                f"movie_id {movie_id!r} must equal {tmdb_to_movie_id(tmdb_id)} for tmdb_id {tmdb_id}."
            )
        if movie_id in seen_movie_ids or tmdb_id in seen_tmdb_ids:
            raise ValueError(f"Duplicate movie_id or tmdb_id in catalog additions: {movie_id}.")

        title = entry.get("title")
        if not isinstance(title, str) or not title.strip():
            raise ValueError(f"Missing title for movie_id {movie_id}.")

        raw_genres = entry.get("genres")
        if not isinstance(raw_genres, list) or not raw_genres:
            raise ValueError(f"Movie {movie_id} must specify at least one genre.")
        genres = tuple(
            dict.fromkeys(
                genre.strip() for genre in raw_genres if isinstance(genre, str) and genre.strip()
            )
        )
        if not genres:
            raise ValueError(f"Movie {movie_id} has no valid genre names.")

        release_year = entry.get("release_year")
        if (
            type(release_year) is not int
            or not MIN_RELEASE_YEAR <= release_year <= MAX_RELEASE_YEAR
        ):
            raise ValueError(f"Invalid release_year {release_year!r} for movie_id {movie_id}.")

        poster_url = entry.get("poster_url")
        if poster_url is not None and not valid_poster_url(poster_url):
            raise ValueError(f"Invalid TMDB poster URL for movie_id {movie_id}.")

        vote_count = entry.get("vote_count", 0)
        if type(vote_count) is not int or vote_count < 0:
            raise ValueError(f"Invalid vote_count for movie_id {movie_id}.")

        popularity = entry.get("popularity", 0.0)
        if isinstance(popularity, bool) or not isinstance(popularity, (int, float)):
            raise ValueError(f"Invalid popularity for movie_id {movie_id}.")

        seen_movie_ids.add(movie_id)
        seen_tmdb_ids.add(tmdb_id)
        movies.append(
            {
                "movie_id": movie_id,
                "tmdb_id": tmdb_id,
                "title": title.strip(),
                "genres": genres,
                "release_year": release_year,
                "poster_url": poster_url,
                "vote_count": vote_count,
                "popularity": float(popularity),
            }
        )

    return movies


@lru_cache(maxsize=8)
def _load_cached(path: Path, stamp: tuple[int, int, int]) -> tuple[dict[str, Any], ...]:
    try:
        return tuple(decode_additions(path.read_bytes()))
    except (OSError, ValueError, KeyError, TypeError):
        logger.warning(
            "Catalog additions unavailable or invalid at %s; serving base catalog only.",
            path,
        )
        return ()


def load_catalog_additions(path: Path | str | None) -> list[dict[str, Any]]:
    """Load and validate staged TMDB additions, reloading on file replacement."""
    if path is None:
        return []
    resolved = Path(path)
    try:
        stat = resolved.stat()
    except OSError:
        return []
    stamp = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
    return [dict(movie) for movie in _load_cached(resolved, stamp)]


def load_addition_poster_urls(path: Path | str | None) -> dict[int, str]:
    """Return movie_id -> poster_url for all validated imported TMDB movies with posters."""
    return {
        int(movie["movie_id"]): str(movie["poster_url"])
        for movie in load_catalog_additions(path)
        if movie.get("poster_url")
    }
