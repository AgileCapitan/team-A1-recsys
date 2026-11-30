"""Credential-free validation and loading of catalog-bound TMDB poster mappings."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import re
from functools import lru_cache
from pathlib import Path

POSTER_URL = re.compile(r"https://image\.tmdb\.org/t/p/w185/[A-Za-z0-9]+\.(?:jpg|png)")
logger = logging.getLogger(__name__)


def valid_poster_url(url: object) -> bool:
    return isinstance(url, str) and POSTER_URL.fullmatch(url) is not None


def decode_mapping(data: bytes, catalog: bytes) -> dict[int, str]:
    """Reject stale catalogs, duplicate IDs and URLs outside the TMDB image CDN."""
    payload = json.loads(data)
    if payload["schema_version"] != 1:
        raise ValueError("Unsupported poster mapping schema.")
    if payload["catalog_sha256"] != hashlib.sha256(catalog).hexdigest():
        raise ValueError("Poster mapping does not match the movie catalog.")
    catalog_ids = {
        int(row["movie_id"]) for row in csv.DictReader(io.StringIO(catalog.decode("utf-8")))
    }
    posters = {}
    for row in payload["posters"]:
        movie_id = row["movie_id"]
        if type(movie_id) is not int or movie_id not in catalog_ids or movie_id in posters:
            raise ValueError("Invalid or duplicate poster movie_id.")
        if type(row["tmdb_id"]) is not int or row["tmdb_id"] <= 0:
            raise ValueError("Invalid tmdb_id.")
        if not valid_poster_url(row["poster_url"]):
            raise ValueError("Invalid TMDB poster URL.")
        posters[movie_id] = row["poster_url"]
    return posters


@lru_cache(maxsize=8)
def _load(
    mapping: Path, catalog: Path, mapping_stamp: tuple, catalog_stamp: tuple
) -> dict[int, str]:
    try:
        return decode_mapping(mapping.read_bytes(), catalog.read_bytes())
    except (OSError, ValueError, KeyError, TypeError):
        logger.warning(
            "Poster mapping unavailable or invalid; serving movies without TMDB posters."
        )
        return {}


def load_poster_urls(mapping: Path, catalog: Path) -> dict[int, str]:
    """Cache by file identity, reloading on artifact replacement; absent mapping is optional."""
    try:
        stats = [path.stat() for path in (mapping, catalog)]
    except OSError:
        return {}
    stamps = [(stat.st_ino, stat.st_mtime_ns, stat.st_size) for stat in stats]
    return _load(mapping, catalog, *stamps)
