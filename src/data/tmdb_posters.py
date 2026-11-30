"""Match a versioned MovieLens catalog to TMDB and publish an immutable poster sidecar."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path, PurePosixPath

import requests

from src.data.storage import (
    PROCESSED_PREFIX,
    StorageSettings,
    download,
    head,
    make_client,
    sha256_hex,
    upload_verified,
    verify_object,
)
from src.serving.posters import decode_mapping, valid_poster_url

DEFAULT_CATALOG_KEY = f"{PROCESSED_PREFIX}movies.csv"


def mapping_key(catalog_key: str) -> str:
    return str(PurePosixPath(catalog_key).with_name("posters.json"))


def normalize_title(title: str) -> str:
    # MovieLens moves articles to the end: "American President, The".
    article = re.fullmatch(r"(.+),\s*(The|A|An|Le|La|Les|El|Los|Las|Il|Der|Die|Das)", title, re.I)
    if article:
        title = f"{article[2]} {article[1]}"
    title = unicodedata.normalize("NFKD", title.casefold())
    return "".join(char for char in title if char.isalnum() and not unicodedata.combining(char))


def title_and_year(row: dict) -> tuple[list[str], int | None]:
    title = row["title"].strip()
    year_match = re.search(r"\s*\((\d{4})\)\s*$", title)
    year = int(year_match[1]) if year_match else None
    explicit_year = row.get("release_year", "").strip()
    if explicit_year:
        if not re.fullmatch(r"\d{4}", explicit_year) or (year and int(explicit_year) != year):
            return [], None
        year = int(explicit_year)
    if year is None:
        return [], None
    title = title[: year_match.start()].strip() if year_match else title
    # Search both known titles, including MovieLens parenthetical translations/aka titles.
    alternates = re.findall(r"\(([^()]+)\)", title)
    primary = re.sub(r"\s*\([^()]+\)", "", title).strip()
    variants = [primary] + [re.sub(r"^a\.k\.a\.\s*", "", value, flags=re.I) for value in alternates]
    return list(dict.fromkeys(value for value in variants if value)), year


class TMDBClient:
    def __init__(self, token: str, session=None, sleep=time.sleep):
        if not token.strip():
            raise ValueError("Set the TMDB_READ_TOKEN Actions secret before publishing posters.")
        self.session = session or requests.Session()
        self.headers = {"Authorization": f"Bearer {token.strip()}", "accept": "application/json"}
        self.sleep = sleep

    def _page(self, title: str, year: int, page: int) -> dict:
        for attempt in range(4):
            self.sleep(0.2)
            response = self.session.get(
                "https://api.themoviedb.org/3/search/movie",
                headers=self.headers,
                params={
                    "query": title,
                    "primary_release_year": year,
                    "page": page,
                    "include_adult": "false",
                },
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

    def search(self, title: str, year: int) -> list[dict]:
        first = self._page(title, year, 1)
        pages = int(first["total_pages"])
        if pages > 500:
            raise ValueError("TMDB result set too large to disambiguate safely.")
        results = list(first["results"])
        for page in range(2, pages + 1):
            results.extend(self._page(title, year, page)["results"])
        return results


def build_mapping(catalog: bytes, catalog_key: str, tmdb: TMDBClient) -> dict:
    rows = list(csv.DictReader(io.StringIO(catalog.decode("utf-8"))))
    if not rows or not {"movie_id", "title"}.issubset(rows[0]):
        raise ValueError("Catalog must contain movie_id and title.")
    ids = [int(row["movie_id"]) for row in rows]
    if len(ids) != len(set(ids)) or any(movie_id <= 0 for movie_id in ids):
        raise ValueError("Catalog movie IDs must be unique positive integers.")
    posters = []
    stats = Counter()
    cache = {}
    for row in sorted(rows, key=lambda row: int(row["movie_id"])):
        titles, year = title_and_year(row)
        if not titles or year is None:
            stats["missing_year_or_title"] += 1
            continue
        normalized = {normalize_title(title) for title in titles}
        candidates = {}
        for title in titles:
            query = (title, year)
            if query not in cache:
                cache[query] = tmdb.search(title, year)
            for movie in cache[query]:
                if not re.fullmatch(rf"{year}-\d{{2}}-\d{{2}}", movie.get("release_date") or ""):
                    continue
                names = [movie.get("title") or "", movie.get("original_title") or ""]
                if any(normalize_title(name) in normalized for name in names):
                    candidates[movie["id"]] = movie
        if len(candidates) != 1:
            stats["ambiguous" if candidates else "unmatched"] += 1
            continue
        movie = next(iter(candidates.values()))
        url = f"https://image.tmdb.org/t/p/w185{movie.get('poster_path') or ''}"
        if not valid_poster_url(url):
            stats["missing_poster"] += 1
            continue
        posters.append(
            {"movie_id": int(row["movie_id"]), "tmdb_id": movie["id"], "poster_url": url}
        )
        stats["matched"] += 1
    payload = {
        "schema_version": 1,
        "catalog_key": catalog_key,
        "catalog_sha256": sha256_hex(catalog),
        "posters": posters,
        "counts": dict(sorted(stats.items())),
    }
    decode_mapping(encode_mapping(payload), catalog)
    return payload


def encode_mapping(payload: dict) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def publish(
    client, bucket: str, catalog_key: str, tmdb: TMDBClient, output_key: str | None = None
) -> dict:
    catalog = download(client, bucket, catalog_key)
    manifest = json.loads(
        download(client, bucket, str(PurePosixPath(catalog_key).with_name("manifest.json")))
    )
    entry = next((entry for entry in manifest["outputs"] if entry["key"] == catalog_key), None)
    if (
        entry is None
        or entry["sha256"] != sha256_hex(catalog)
        or entry["size_bytes"] != len(catalog)
    ):
        raise ValueError("Movie catalog does not match its versioned release manifest.")
    payload = build_mapping(catalog, catalog_key, tmdb)
    data = encode_mapping(payload)
    key = output_key or mapping_key(catalog_key)
    if (
        str(PurePosixPath(key).parent) != str(PurePosixPath(catalog_key).parent)
        or key == catalog_key
        or key.endswith("/manifest.json")
    ):
        raise ValueError("Publish the mapping alongside the catalog, using a separate object key.")
    if head(client, bucket, key) is not None:
        result = verify_object(client, bucket, key, sha256_hex(data), len(data))
    else:
        result = upload_verified(client, bucket, key, data, "application/json")
    return {"mapping": result, "counts": payload["counts"]}


def stage(
    client, bucket: str, catalog_key: str, catalog_path: Path, output: Path, key: str | None = None
) -> dict:
    key = key or mapping_key(catalog_key)
    catalog = catalog_path.read_bytes()
    if head(client, bucket, key) is None:
        # Replace any previous sidecar with an empty mapping bound to the new catalog.
        data = encode_mapping(
            {
                "schema_version": 1,
                "catalog_key": catalog_key,
                "catalog_sha256": sha256_hex(catalog),
                "posters": [],
            }
        )
        available = False
    else:
        data = download(client, bucket, key)
        decode_mapping(data, catalog)
        available = True
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(data)
    return {"mapping_key": key, "available": available}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["publish", "stage"])
    parser.add_argument("--catalog-key", default=DEFAULT_CATALOG_KEY)
    parser.add_argument("--mapping-key", help="Default: posters.json beside the versioned catalog.")
    parser.add_argument("--catalog", type=Path, help="Downloaded catalog (stage only).")
    parser.add_argument("--output", type=Path, default=Path("artifacts/movie-posters.json"))
    args = parser.parse_args(argv)
    if args.command == "stage" and args.catalog is None:
        parser.error("stage requires --catalog")
    tmdb = TMDBClient(os.getenv("TMDB_READ_TOKEN", "")) if args.command == "publish" else None
    settings = StorageSettings.from_env()
    client = make_client(settings)
    if args.command == "publish":
        result = publish(client, settings.bucket, args.catalog_key, tmdb, args.mapping_key)
    else:
        result = stage(
            client, settings.bucket, args.catalog_key, args.catalog, args.output, args.mapping_key
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
