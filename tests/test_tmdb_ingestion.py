from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests
from fastapi.testclient import TestClient

from api.auth_db import UserStore
from api.main import app, get_predictor, get_user_store
from src.data.ingest_tmdb_movies import (
    TMDBDiscoverClient,
    encode_additions,
    latest_additions_key,
    map_tmdb_genres,
    merge_discovered_movies,
    publish,
    stage,
)
from src.data.storage import sha256_hex
from src.models.batch_recommend import train_and_save
from src.serving.catalog_additions import (
    decode_additions,
    load_catalog_additions,
    tmdb_to_movie_id,
)
from src.serving.predictor import ModelPredictor

CATALOG_KEY = "processed/movielens-1m/v1/movies.csv"


def _tmdb_movie(
    tmdb_id: int,
    title: str,
    release_date: str = "2024-06-15",
    *,
    genre_ids: list[int] | None = None,
    poster_path: str | None = "/modern1.jpg",
    vote_count: int = 800,
    popularity: float = 95.0,
    original_title: str | None = None,
    adult: bool = False,
) -> dict:
    return {
        "id": tmdb_id,
        "title": title,
        "original_title": original_title or title,
        "release_date": release_date,
        "genre_ids": [28, 878] if genre_ids is None else genre_ids,
        "poster_path": poster_path,
        "vote_count": vote_count,
        "popularity": popularity,
        "adult": adult,
    }


def _http_response(status: int = 200, payload: dict | None = None, headers: dict | None = None):
    resp = Mock(status_code=status, headers=headers or {})
    resp.json.return_value = payload
    if status >= 400:
        resp.raise_for_status.side_effect = requests.HTTPError(str(status))
    return resp


def _seed_base_catalog(s3) -> bytes:
    catalog = (
        b"movie_id,title,genres,release_year\n"
        b"10,Toy Action (1995),Action|Adventure,1995\n"
        b"20,Comedy Night (1998),Comedy,1998\n"
        b"30,Space Quest (2001),Action|Sci-Fi,2001\n"
        b"40,Action Hero (1999),Action,1999\n"
        b"50,Funny Sci-Fi (2002),Comedy|Sci-Fi,2002\n"
        b"60,Drama Story (1994),Drama,1994\n"
    )
    s3.put_object(Bucket="bucket", Key=CATALOG_KEY, Body=catalog)
    manifest = {
        "outputs": [{"key": CATALOG_KEY, "sha256": sha256_hex(catalog), "size_bytes": len(catalog)}]
    }
    s3.put_object(
        Bucket="bucket",
        Key=CATALOG_KEY.replace("movies.csv", "manifest.json"),
        Body=json.dumps(manifest).encode("utf-8"),
    )
    return catalog


def _build_fixture_artifacts(tmp_path: Path, *, extra_ratings: list[str] | None = None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    ratings_lines = [
        "user_id,movie_id,rating,title",
        "1,10,5,Toy Action (1995)",
        "1,20,4,Comedy Night (1998)",
        "2,10,4,Toy Action (1995)",
        "2,30,5,Space Quest (2001)",
        "3,20,5,Comedy Night (1998)",
        "3,40,4,Action Hero (1999)",
        "4,30,4,Space Quest (2001)",
        "4,50,5,Funny Sci-Fi (2002)",
        "5,40,3,Action Hero (1999)",
        "5,60,5,Drama Story (1994)",
    ]
    if extra_ratings:
        ratings_lines.extend(extra_ratings)

    ratings_csv = tmp_path / "ratings.csv"
    ratings_csv.write_text("\n".join(ratings_lines) + "\n", encoding="utf-8")
    model_path = tmp_path / "model.joblib"
    train_and_save(ratings_csv, model_path)

    catalog_path = tmp_path / "movie-catalog.csv"
    rows = [
        ("10", "Toy Action (1995)", "Action|Adventure", "1995"),
        ("20", "Comedy Night (1998)", "Comedy", "1998"),
        ("30", "Space Quest (2001)", "Action|Sci-Fi", "2001"),
        ("40", "Action Hero (1999)", "Action", "1999"),
        ("50", "Funny Sci-Fi (2002)", "Comedy|Sci-Fi", "2002"),
        ("60", "Drama Story (1994)", "Drama", "1994"),
    ]
    if extra_ratings:
        rows.append(("1027205", "Inception (2010)", "Action|Sci-Fi", "2010"))

    with catalog_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["movie_id", "title", "genres", "release_year"])
        writer.writerows(rows)

    return model_path, catalog_path


def test_genre_mapping_and_deterministic_ids():
    assert map_tmdb_genres([878, 10751, 10402, 36, 10770, 878]) == [
        "Sci-Fi",
        "Children's",
        "Musical",
        "Drama",
    ]
    assert map_tmdb_genres([9999], genre_lookup={9999: "Science Fiction"}) == ["Sci-Fi"]
    assert map_tmdb_genres([10770]) == []

    assert tmdb_to_movie_id(27205) == 1_027_205
    with pytest.raises(ValueError):
        tmdb_to_movie_id(0)


def test_tmdb_discover_client_auth_pagination_and_retries():
    session = Mock()
    session.get.side_effect = [
        _http_response(429, headers={"Retry-After": "90"}),
        _http_response(payload={"genres": [{"id": 28, "name": "Action"}]}),
        _http_response(payload={"total_pages": 2, "results": [_tmdb_movie(101, "Alpha")]}),
        _http_response(payload={"total_pages": 2, "results": [_tmdb_movie(102, "Beta")]}),
    ]
    sleep = Mock()
    client = TMDBDiscoverClient("secret-token", session=session, sleep=sleep)

    assert client.get_genres() == {28: "Action"}
    results = client.discover_movies(
        release_date_gte="2020-01-01",
        release_date_lte="2026-12-01",
        min_votes=100,
        sort_by="popularity.desc",
        max_results=25,
    )
    assert [item["id"] for item in results] == [101, 102]
    assert session.get.call_args.kwargs["headers"]["Authorization"] == "Bearer secret-token"
    assert (30,) in [call.args for call in sleep.call_args_list]

    with pytest.raises(ValueError, match="TMDB_READ_TOKEN"):
        TMDBDiscoverClient("")


def test_merge_deduplicates_filters_and_enforces_caps(s3):
    base_catalog = _seed_base_catalog(s3)
    candidates = [
        _tmdb_movie(27205, "Inception", "2010-07-16", genre_ids=[28, 878], poster_path="/inc.jpg"),
        # Duplicate of base catalog movie 30 ("Space Quest (2001)") by title + year.
        _tmdb_movie(300, "Space Quest", "2001-05-01", genre_ids=[28]),
        # Duplicate by tmdb_id already in posters.json.
        _tmdb_movie(9001, "Already Matched", "2015-01-01", genre_ids=[28]),
        # Unmapped genres only (TV Movie).
        _tmdb_movie(400, "TV Only", "2022-03-01", genre_ids=[10770]),
        # Missing release date.
        _tmdb_movie(401, "No Date", "", genre_ids=[28]),
        # Adult flag skipped.
        _tmdb_movie(402, "Adult Film", "2023-01-01", genre_ids=[18], adult=True),
        # Valid without poster.
        _tmdb_movie(157336, "Interstellar", "2014-11-05", genre_ids=[18, 878], poster_path=None),
        # Valid third movie — should be cut off by limit=2.
        _tmdb_movie(438631, "Dune", "2021-10-22", genre_ids=[12, 878], poster_path="/dune.jpg"),
    ]

    payload, added = merge_discovered_movies(
        candidates,
        base_catalog=base_catalog,
        base_catalog_key=CATALOG_KEY,
        existing_poster_tmdb_ids={9001},
        limit=2,
        max_total=10,
        now=datetime(2026, 12, 2, 6, 0, tzinfo=UTC),
    )

    assert added == 2
    assert [m["movie_id"] for m in payload["movies"]] == [1_027_205, 1_157_336]
    assert payload["movies"][0]["title"] == "Inception (2010)"
    assert payload["movies"][0]["poster_url"] == "https://image.tmdb.org/t/p/w185/inc.jpg"
    assert payload["movies"][1]["poster_url"] is None
    assert payload["counts"]["duplicate_title_year"] == 1
    assert payload["counts"]["duplicate_tmdb_id"] == 1
    assert payload["counts"]["unmapped_genres"] == 1
    assert payload["counts"]["missing_year"] == 1
    assert payload["counts"]["skipped_adult"] == 1


def test_immutable_publish_chaining_noop_skip_and_stage(s3, tmp_path):
    _seed_base_catalog(s3)
    tmdb = Mock()
    tmdb.get_genres.return_value = {28: "Action", 878: "Science Fiction", 18: "Drama"}
    tmdb.discover_movies.return_value = [
        _tmdb_movie(27205, "Inception", "2010-07-16", genre_ids=[28, 878], poster_path="/inc.jpg"),
    ]

    # Initial backfill -> v1.json.
    r1 = publish(
        s3,
        "bucket",
        tmdb,
        mode="backfill",
        catalog_key=CATALOG_KEY,
        limit=10,
        min_votes=500,
        now=datetime(2026, 12, 1, 6, 0, tzinfo=UTC),
    )
    assert r1["published"] is True
    assert r1["additions"]["key"] == "catalog/tmdb-additions/v1.json"
    assert r1["counts"]["added"] == 1

    # Re-run with same candidates -> skipped, no v2 written.
    r_noop = publish(
        s3,
        "bucket",
        tmdb,
        mode="incremental",
        catalog_key=CATALOG_KEY,
        now=datetime(2026, 12, 2, 6, 0, tzinfo=UTC),
    )
    assert r_noop["published"] is False
    assert r_noop["skipped"] is True
    assert latest_additions_key(s3, "bucket") == (1, "catalog/tmdb-additions/v1.json")

    # Next weekly run with a new movie -> publishes v2.json preserving v1 movie + adding v2 movie.
    tmdb.discover_movies.return_value = [
        _tmdb_movie(27205, "Inception", "2010-07-16", genre_ids=[28, 878], poster_path="/inc.jpg"),
        _tmdb_movie(438631, "Dune", "2021-10-22", genre_ids=[28, 878], poster_path="/dune.jpg"),
    ]
    r2 = publish(
        s3,
        "bucket",
        tmdb,
        mode="incremental",
        catalog_key=CATALOG_KEY,
        now=datetime(2026, 12, 8, 6, 0, tzinfo=UTC),
    )
    assert r2["published"] is True
    assert r2["additions"]["key"] == "catalog/tmdb-additions/v2.json"
    assert r2["counts"]["added"] == 1
    assert r2["counts"]["total"] == 2

    # Stage downloads latest v2.json and validates it.
    staged = tmp_path / "tmdb-additions.json"
    stage_res = stage(s3, "bucket", staged)
    assert stage_res["available"] is True
    assert stage_res["additions_key"] == "catalog/tmdb-additions/v2.json"
    assert stage_res["movie_count"] == 2
    assert len(load_catalog_additions(staged)) == 2

    # Missing pinned additions key fails closed.
    with pytest.raises(FileNotFoundError):
        stage(s3, "bucket", staged, additions_key="catalog/tmdb-additions/v99.json")

    # When no additions exist in B2 at all, stage writes a valid empty sidecar.
    del s3.objects[("bucket", "catalog/tmdb-additions/v1.json")]
    del s3.objects[("bucket", "catalog/tmdb-additions/v2.json")]
    empty_res = stage(s3, "bucket", staged)
    assert empty_res["available"] is False
    assert empty_res["movie_count"] == 0
    assert load_catalog_additions(staged) == []


@pytest.mark.parametrize(
    "mutation",
    [
        "wrong_schema",
        "mismatched_movie_id",
        "duplicate_id",
        "external_poster_url",
        "empty_genres",
        "bad_year",
        "corrupt_json",
    ],
)
def test_invalid_additions_sidecar_is_rejected_and_degrades_gracefully(mutation, tmp_path):
    payload = {
        "schema_version": 1,
        "movies": [
            {
                "movie_id": 1_027_205,
                "tmdb_id": 27205,
                "title": "Inception (2010)",
                "genres": ["Action", "Sci-Fi"],
                "release_year": 2010,
                "poster_url": "https://image.tmdb.org/t/p/w185/inc.jpg",
                "vote_count": 35000,
                "popularity": 100.0,
            }
        ],
    }
    if mutation == "wrong_schema":
        payload["schema_version"] = 2
    elif mutation == "mismatched_movie_id":
        payload["movies"][0]["movie_id"] = 999
    elif mutation == "duplicate_id":
        payload["movies"].append(dict(payload["movies"][0]))
    elif mutation == "external_poster_url":
        payload["movies"][0]["poster_url"] = "https://example.com/evil.jpg"
    elif mutation == "empty_genres":
        payload["movies"][0]["genres"] = []
    elif mutation == "bad_year":
        payload["movies"][0]["release_year"] = 1700

    raw = b"{not-json" if mutation == "corrupt_json" else json.dumps(payload).encode("utf-8")
    with pytest.raises(ValueError):
        decode_additions(raw)

    path = tmp_path / "tmdb-additions.json"
    path.write_bytes(raw)
    assert load_catalog_additions(path) == []


def test_genre_centroid_cold_start_slot_cap_rating_and_graduation(tmp_path):
    model_path, catalog_path = _build_fixture_artifacts(tmp_path)
    additions_path = tmp_path / "tmdb-additions.json"
    additions_payload = {
        "schema_version": 1,
        "movies": [
            {
                "movie_id": 1_027_205,
                "tmdb_id": 27205,
                "title": "Inception (2010)",
                "genres": ["Action", "Sci-Fi"],
                "release_year": 2010,
                "poster_url": "https://image.tmdb.org/t/p/w185/inc.jpg",
                "vote_count": 35000,
                "popularity": 120.0,
            },
            {
                "movie_id": 1_157_336,
                "tmdb_id": 157336,
                "title": "Interstellar (2014)",
                "genres": ["Action", "Sci-Fi"],
                "release_year": 2014,
                "poster_url": "https://image.tmdb.org/t/p/w185/inter.jpg",
                "vote_count": 32000,
                "popularity": 115.0,
            },
            {
                "movie_id": 1_438_631,
                "tmdb_id": 438631,
                "title": "Dune (2021)",
                "genres": ["Action", "Sci-Fi"],
                "release_year": 2021,
                "poster_url": "https://image.tmdb.org/t/p/w185/dune.jpg",
                "vote_count": 20000,
                "popularity": 100.0,
            },
        ],
    }
    additions_path.write_bytes(encode_additions(additions_payload))

    predictor = ModelPredictor(
        model_path=model_path,
        catalog_path=catalog_path,
        additions_path=additions_path,
        max_cold_start_slots=1,
    )
    assert predictor.additions_count == 3
    assert predictor.titles[1_027_205] == "Inception (2010)"

    # Imported movies appear in rating options for matching genres.
    options = predictor.rating_options(genres=["Action"], per_genre=10)
    option_ids = {item["movie_id"] for item in options}
    assert 1_027_205 in option_ids
    assert any(item["movie_id"] == 1_027_205 and item["is_new_release"] for item in options)

    # Boost genre-centroid bias slightly so cold-start movies compete for Top-K,
    # and verify max_cold_start_slots=1 caps cold-start entries to 1 when trained movies exist.
    nu = predictor.new_user_recommender
    assert nu is not None
    for mid in nu.cold_start_ids:
        nu._cold_start_vectors[mid] = nu._cold_start_vectors[mid].copy()
        nu._cold_start_vectors[mid][0] += 3.0

    recs = predictor.recommend_new_user(
        genres=["Action", "Comedy", "Drama"],
        ratings={10: 5, 20: 4, 40: 5},
        top_k=4,
    )
    assert len(recs) == 4
    cold_recs = [r for r in recs if r["is_new_release"]]
    assert len(cold_recs) == 1
    assert cold_recs[0]["movie_id"] == 1_027_205  # Highest vote_count tie-break.
    assert all(1.0 <= r["score"] <= 5.0 for r in recs)

    # Users can rate imported cold-start movies directly (even 3 cold-start movies!)
    # and rated cold-start movies are excluded immediately.
    rated_cold_recs = predictor.recommend_new_user(
        genres=["Action", "Sci-Fi"],
        ratings={1_027_205: 5, 1_157_336: 4, 1_438_631: 5},
        top_k=3,
    )
    assert rated_cold_recs
    assert all(r["movie_id"] not in {1_027_205, 1_157_336, 1_438_631} for r in rated_cold_recs)
    assert all(1.0 <= r["score"] <= 5.0 for r in rated_cold_recs)

    # Automatic graduation: once Inception (1027205) appears in trained ratings, it graduates
    # to a trained MF item (is_new_release=False) while retaining its poster URL.
    grad_model_path, grad_catalog_path = _build_fixture_artifacts(
        tmp_path / "graduated",
        extra_ratings=[
            "1,1027205,5,Inception (2010)",
            "2,1027205,5,Inception (2010)",
        ],
    )
    grad_predictor = ModelPredictor(
        model_path=grad_model_path,
        catalog_path=grad_catalog_path,
        additions_path=additions_path,
    )
    assert grad_predictor.additions_count == 2  # Inception graduated out of cold-start!
    assert 1_027_205 not in grad_predictor.new_user_recommender.cold_start_ids
    assert grad_predictor.new_user_recommender.catalog[1_027_205]["is_new_release"] is False
    assert grad_predictor.addition_poster_urls[1_027_205].endswith("/inc.jpg")


def test_api_serves_imported_tmdb_movies_posters_and_ratings_flow(tmp_path):
    model_path, catalog_path = _build_fixture_artifacts(tmp_path)
    additions_path = tmp_path / "tmdb-additions.json"
    additions_path.write_bytes(
        encode_additions(
            {
                "schema_version": 1,
                "movies": [
                    {
                        "movie_id": 1_027_205,
                        "tmdb_id": 27205,
                        "title": "Inception (2010)",
                        "genres": ["Action", "Sci-Fi"],
                        "release_year": 2010,
                        "poster_url": "https://image.tmdb.org/t/p/w185/inc.jpg",
                        "vote_count": 35000,
                        "popularity": 120.0,
                    }
                ],
            }
        )
    )
    predictor = ModelPredictor(
        model_path=model_path,
        catalog_path=catalog_path,
        additions_path=additions_path,
    )
    # Give Inception a strong centroid score so it appears in top-5 recommendations.
    predictor.new_user_recommender._cold_start_vectors[1_027_205][0] += 2.0

    store = UserStore(tmp_path / "users.sqlite3")
    app.dependency_overrides[get_predictor] = lambda: predictor
    app.dependency_overrides[get_user_store] = lambda: store
    try:
        client = TestClient(app)

        # Catalog options include imported movie with TMDB poster URL and is_new_release flag.
        options = client.get("/catalog/options", params={"genres": "Action"}).json()["movies"]
        inception = next(m for m in options if m["movie_id"] == 1_027_205)
        assert inception["poster_url"] == "https://image.tmdb.org/t/p/w185/inc.jpg"
        assert inception["has_poster"] is True
        assert inception["is_new_release"] is True

        token = client.post(
            "/auth/register",
            json={"username": "alice", "password": "alice-secret-password"},
        ).json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        client.put("/auth/me/genres", json={"genres": ["Action", "Sci-Fi"]}, headers=headers)
        for mid in (10, 30, 40):
            client.post("/ratings", json={"movie_id": mid, "rating": 5}, headers=headers)

        # GET /recommend/me surfaces Inception with poster & clamped score.
        recs = client.get("/recommend/me?top_k=5", headers=headers).json()["recommendations"]
        rec_inception = next(r for r in recs if r["movie_id"] == 1_027_205)
        assert rec_inception["is_new_release"] is True
        assert rec_inception["scoring_method"] == "genre_estimate"
        assert rec_inception["training_rating_count"] == 0
        assert rec_inception["poster_url"] == "https://image.tmdb.org/t/p/w185/inc.jpg"
        assert 1.0 <= rec_inception["score"] <= 5.0

        # Rating Inception via POST /ratings auto-resolves title and excludes it next call.
        saved = client.post(
            "/ratings",
            json={"movie_id": 1_027_205, "rating": 5, "predicted_rating": rec_inception["score"]},
            headers=headers,
        )
        assert saved.status_code == 201
        assert saved.json()["title"] == "Inception (2010)"

        recs_after = client.get("/recommend/me?top_k=5", headers=headers).json()["recommendations"]
        assert all(r["movie_id"] != 1_027_205 for r in recs_after)
    finally:
        app.dependency_overrides.clear()
