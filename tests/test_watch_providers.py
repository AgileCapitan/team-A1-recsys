from __future__ import annotations

import csv
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import requests
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from api.auth_db import UserStore
from api.main import app, get_predictor, get_user_store
from app import main as app_main
from app import onboarding_auth
from app.api_client import RecommenderAPIClient
from src.data.enrich_watch_providers import (
    TMDBWatchProvidersClient,
    encode_watch_providers,
    latest_watch_providers_key,
    parse_tmdb_watch_providers,
    publish,
    stage,
)
from src.data.ingest_tmdb_movies import encode_additions
from src.data.storage import sha256_hex
from src.data.tmdb_posters import encode_mapping, mapping_key
from src.models.batch_recommend import train_and_save
from src.serving.predictor import ModelPredictor
from src.serving.watch_providers import (
    SUPPORTED_REGIONS,
    decode_watch_providers,
    list_region_providers,
    load_watch_providers,
    movie_matches_providers,
)

CATALOG_KEY = "processed/movielens-1m/v1/movies.csv"


class _FastAPISessionAdapter:
    def __init__(self, test_client: TestClient) -> None:
        self._client = test_client

    def request(self, method: str, url: str, json=None, params=None, headers=None, timeout=None):
        path = url.split("://", 1)[-1].split("/", 1)[-1]
        return self._client.request(
            method,
            f"/{path}",
            json=json,
            params=params,
            headers=headers,
        )


def _http_response(status: int = 200, payload: dict | None = None, headers: dict | None = None):
    resp = Mock(spec=requests.Response)
    resp.status_code = status
    resp.headers = headers or {}
    resp.json.return_value = payload if payload is not None else {}
    if status >= 400:
        resp.raise_for_status.side_effect = requests.HTTPError(f"HTTP {status}")
    else:
        resp.raise_for_status.return_value = None
    return resp


def _tmdb_providers_payload(
    *,
    de_flatrate: list[tuple[str, int]] | None = None,
    de_free: list[tuple[str, int]] | None = None,
    de_ads: list[tuple[str, int]] | None = None,
    de_rent: list[tuple[str, int]] | None = None,
    de_buy: list[tuple[str, int]] | None = None,
    us_flatrate: list[tuple[str, int]] | None = None,
    tmdb_id: int = 27205,
    de_link: str | None = None,
) -> dict:
    def _entries(items: list[tuple[str, int]] | None) -> list[dict]:
        return [{"provider_name": name, "display_priority": prio} for name, prio in (items or [])]

    results: dict[str, dict] = {}
    if any([de_flatrate, de_free, de_ads, de_rent, de_buy, de_link]):
        results["DE"] = {
            "link": de_link or f"https://www.themoviedb.org/movie/{tmdb_id}/watch?locale=DE",
            "flatrate": _entries(de_flatrate),
            "free": _entries(de_free),
            "ads": _entries(de_ads),
            "rent": _entries(de_rent),
            "buy": _entries(de_buy),
        }
    if us_flatrate:
        results["US"] = {
            "link": f"https://www.themoviedb.org/movie/{tmdb_id}/watch?locale=US",
            "flatrate": _entries(us_flatrate),
        }
    results["JP"] = {
        "link": f"https://www.themoviedb.org/movie/{tmdb_id}/watch?locale=JP",
        "flatrate": _entries([("U-NEXT", 1)]),
    }
    return {"id": tmdb_id, "results": results}


def _seed_b2_sources(s3) -> bytes:
    catalog = (
        b"movie_id,title,genres,release_year\n"
        b"10,Toy Action (1995),Action|Adventure,1995\n"
        b"20,Comedy Night (1998),Comedy,1998\n"
        b"30,Space Quest (2001),Action|Sci-Fi,2001\n"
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
    poster_payload = {
        "schema_version": 1,
        "catalog_key": CATALOG_KEY,
        "catalog_sha256": sha256_hex(catalog),
        "posters": [
            {
                "movie_id": 10,
                "tmdb_id": 862,
                "poster_url": "https://image.tmdb.org/t/p/w185/toy10.jpg",
            }
        ],
    }
    s3.put_object(
        Bucket="bucket",
        Key=mapping_key(CATALOG_KEY),
        Body=encode_mapping(poster_payload),
    )
    additions_payload = {
        "schema_version": 1,
        "base_catalog_key": CATALOG_KEY,
        "base_catalog_sha256": sha256_hex(catalog),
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
    s3.put_object(
        Bucket="bucket",
        Key="catalog/tmdb-additions/v1.json",
        Body=encode_additions(additions_payload),
    )
    return catalog


def _build_fixture_predictor(tmp_path: Path) -> ModelPredictor:
    tmp_path.mkdir(parents=True, exist_ok=True)
    ratings_csv = tmp_path / "ratings.csv"
    ratings_csv.write_text(
        "user_id,movie_id,rating,title\n"
        "1,10,5,Movie Ten (1995)\n"
        "1,20,5,Movie Twenty (1996)\n"
        "1,30,5,Movie Thirty (1997)\n"
        "2,10,5,Movie Ten (1995)\n"
        "2,40,4,Movie Forty (1998)\n"
        "2,50,4,Movie Fifty (1999)\n"
        "3,60,4,Movie Sixty (2000)\n"
        "3,70,4,Movie Seventy (2001)\n"
        "3,80,3,Movie Eighty (2002)\n"
        "4,90,3,Movie Ninety (2003)\n"
        "4,100,2,Movie Hundred (2004)\n",
        encoding="utf-8",
    )
    model_path = tmp_path / "model.joblib"
    train_and_save(ratings_csv, model_path)

    catalog_path = tmp_path / "movie-catalog.csv"
    with catalog_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["movie_id", "title", "genres", "release_year"])
        writer.writerows(
            [
                ("10", "Movie Ten (1995)", "Action", "1995"),
                ("20", "Movie Twenty (1996)", "Action", "1996"),
                ("30", "Movie Thirty (1997)", "Action", "1997"),
                ("40", "Movie Forty (1998)", "Action", "1998"),
                ("50", "Movie Fifty (1999)", "Action", "1999"),
                ("60", "Movie Sixty (2000)", "Action", "2000"),
                ("70", "Movie Seventy (2001)", "Action", "2001"),
                ("80", "Movie Eighty (2002)", "Action", "2002"),
                ("90", "Movie Ninety (2003)", "Action", "2003"),
                ("100", "Movie Hundred (2004)", "Action", "2004"),
            ]
        )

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
                        "genres": ["Action"],
                        "release_year": 2010,
                        "poster_url": "https://image.tmdb.org/t/p/w185/inc.jpg",
                        "vote_count": 35000,
                        "popularity": 120.0,
                    }
                ],
            }
        )
    )

    providers_path = tmp_path / "watch-providers.json"
    providers_path.write_bytes(
        encode_watch_providers(
            {
                "schema_version": 1,
                "base_catalog_key": CATALOG_KEY,
                "regions": list(SUPPORTED_REGIONS),
                "updated_at_utc": "2026-12-14T10:00:00+00:00",
                "movies": [
                    {
                        "movie_id": 40,
                        "tmdb_id": 400,
                        "regions": {
                            "DE": {
                                "flatrate": ["Disney+"],
                                "free": [],
                                "rent": ["Apple TV"],
                                "buy": [],
                                "link": "https://www.themoviedb.org/movie/400/watch?locale=DE",
                            }
                        },
                    },
                    {
                        "movie_id": 50,
                        "tmdb_id": 500,
                        "regions": {
                            "DE": {
                                "flatrate": ["Netflix"],
                                "free": [],
                                "rent": ["Amazon Video"],
                                "buy": ["Amazon Video"],
                                "link": "https://www.themoviedb.org/movie/500/watch?locale=DE",
                            },
                            "US": {
                                "flatrate": ["Hulu"],
                                "free": [],
                                "rent": [],
                                "buy": [],
                                "link": "https://www.themoviedb.org/movie/500/watch?locale=US",
                            },
                        },
                    },
                    {
                        "movie_id": 70,
                        "tmdb_id": 700,
                        "regions": {
                            "DE": {
                                "flatrate": [],
                                "free": ["Netflix"],
                                "rent": [],
                                "buy": [],
                                "link": "https://www.themoviedb.org/movie/700/watch?locale=DE",
                            }
                        },
                    },
                    {
                        "movie_id": 90,
                        "tmdb_id": 900,
                        "regions": {
                            "DE": {
                                "flatrate": ["Netflix", "Amazon Prime Video"],
                                "free": [],
                                "rent": ["Apple TV"],
                                "buy": ["Apple TV"],
                                "link": "https://www.themoviedb.org/movie/900/watch?locale=DE",
                            }
                        },
                    },
                    {
                        "movie_id": 1_027_205,
                        "tmdb_id": 27205,
                        "regions": {
                            "DE": {
                                "flatrate": ["Amazon Prime Video"],
                                "free": [],
                                "rent": ["Apple TV"],
                                "buy": ["Google Play Movies"],
                                "link": "https://www.themoviedb.org/movie/27205/watch?locale=DE",
                            },
                            "US": {
                                "flatrate": ["Netflix"],
                                "free": [],
                                "rent": [],
                                "buy": [],
                                "link": "https://www.themoviedb.org/movie/27205/watch?locale=US",
                            },
                        },
                    },
                ],
            }
        )
    )

    return ModelPredictor(
        model_path=model_path,
        catalog_path=catalog_path,
        additions_path=additions_path,
        watch_providers_path=providers_path,
    )


def test_parse_tmdb_watch_providers_and_link_sanitization():
    raw = _tmdb_providers_payload(
        tmdb_id=27205,
        de_flatrate=[("Disney+", 10), ("Netflix", 1), ("netflix", 2)],
        de_free=[("ARD Mediathek", 5)],
        de_ads=[("Joyn", 2), ("ARD Mediathek", 9)],
        de_rent=[("Apple TV", 3), ("Amazon Video", 1)],
        de_buy=[("Google Play Movies", 2)],
        us_flatrate=[("Max", 1)],
    )
    parsed = parse_tmdb_watch_providers(1_027_205, 27205, raw)
    assert set(parsed["regions"]) == {"DE", "US"}
    assert "JP" not in parsed["regions"]
    de = parsed["regions"]["DE"]
    assert de["flatrate"] == ["Netflix", "Disney+"]
    assert de["free"] == ["Joyn", "ARD Mediathek"]
    assert de["rent"] == ["Amazon Video", "Apple TV"]
    assert de["buy"] == ["Google Play Movies"]
    assert de["link"] == "https://www.themoviedb.org/movie/27205/watch?locale=DE"

    # Untrusted link is stripped cleanly.
    bad_link = parse_tmdb_watch_providers(
        10,
        862,
        _tmdb_providers_payload(
            tmdb_id=862,
            de_flatrate=[("Netflix", 1)],
            de_link="https://evil.example/phish",
        ),
    )
    assert bad_link["regions"]["DE"]["link"] is None


def test_tmdb_watch_providers_client_auth_404_and_retries():
    session = Mock()
    session.get.side_effect = [
        _http_response(429, headers={"Retry-After": "1"}),
        _http_response(503),
        _http_response(200, _tmdb_providers_payload(de_flatrate=[("Netflix", 1)])),
        _http_response(404),
    ]
    sleeps: list[float] = []
    client = TMDBWatchProvidersClient("tok-secret", session=session, sleep=sleeps.append)

    data = client.get_watch_providers(27205)
    assert data is not None
    assert "DE" in data["results"]
    assert client.get_watch_providers(999999) is None
    assert sleeps == [0.2, 1.0, 0.2, 2.0, 0.2, 0.2]
    assert session.get.call_args_list[0].kwargs["headers"]["Authorization"] == "Bearer tok-secret"


def test_publish_versioning_noop_skip_and_stage(s3, tmp_path):
    _seed_b2_sources(s3)
    now = datetime(2026, 12, 14, 10, 0, tzinfo=UTC)

    # Empty sidecar staged cleanly before first publish.
    empty_out = tmp_path / "empty.json"
    empty_stage = stage(s3, "bucket", empty_out)
    assert empty_stage["available"] is False
    assert empty_stage["movie_count"] == 0
    assert decode_watch_providers(empty_out.read_bytes()) == {}

    tmdb = Mock()
    tmdb.get_watch_providers.side_effect = lambda tid: (
        _tmdb_providers_payload(tmdb_id=tid, de_flatrate=[("Disney+", 1)])
        if tid == 862
        else _tmdb_providers_payload(tmdb_id=tid, de_flatrate=[("Netflix", 1)])
    )

    first = publish(s3, "bucket", tmdb, catalog_key=CATALOG_KEY, now=now)
    assert first["published"] is True
    assert first["watch_providers"]["key"] == "catalog/watch-providers/v1.json"
    assert first["counts"]["total"] == 2
    assert first["counts"]["with_regions"] == 2

    # Identical rerun skips publication.
    second = publish(s3, "bucket", tmdb, catalog_key=CATALOG_KEY, now=now)
    assert second["published"] is False
    assert second["skipped"] is True
    assert second["latest_key"] == "catalog/watch-providers/v1.json"

    # Changed provider availability publishes immutable v2.json.
    tmdb_v2 = Mock()
    tmdb_v2.get_watch_providers.side_effect = lambda tid: (
        _tmdb_providers_payload(tmdb_id=tid, de_flatrate=[("Disney+", 1)])
        if tid == 862
        else _tmdb_providers_payload(tmdb_id=tid, de_flatrate=[("Amazon Prime Video", 1)])
    )
    third = publish(s3, "bucket", tmdb_v2, catalog_key=CATALOG_KEY, now=now)
    assert third["published"] is True
    assert third["watch_providers"]["key"] == "catalog/watch-providers/v2.json"
    assert latest_watch_providers_key(s3, "bucket") == (2, "catalog/watch-providers/v2.json")

    staged_out = tmp_path / "staged.json"
    staged_res = stage(s3, "bucket", staged_out)
    assert staged_res["available"] is True
    assert staged_res["providers_key"] == "catalog/watch-providers/v2.json"
    loaded = load_watch_providers(staged_out)
    assert loaded[1_027_205]["DE"]["flatrate"] == ["Amazon Prime Video"]

    with pytest.raises(FileNotFoundError):
        stage(
            s3, "bucket", tmp_path / "missing.json", providers_key="catalog/watch-providers/v9.json"
        )


@pytest.mark.parametrize(
    "mutation",
    ["missing", "invalid_json", "bad_schema", "bad_movies_type", "duplicate_movie"],
)
def test_invalid_watch_providers_sidecar_degrades_gracefully(mutation, tmp_path):
    path = tmp_path / "watch-providers.json"
    if mutation == "invalid_json":
        path.write_text("{not-json", encoding="utf-8")
    elif mutation == "bad_schema":
        path.write_text('{"schema_version": 99, "movies": []}', encoding="utf-8")
    elif mutation == "bad_movies_type":
        path.write_text('{"schema_version": 1, "movies": {}}', encoding="utf-8")
    elif mutation == "duplicate_movie":
        path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "movies": [
                        {"movie_id": 10, "tmdb_id": 862, "regions": {}},
                        {"movie_id": 10, "tmdb_id": 862, "regions": {}},
                    ],
                }
            ),
            encoding="utf-8",
        )

    assert load_watch_providers(path) == {}


def test_pre_topk_subscription_filtering_and_multiregion(tmp_path):
    predictor = _build_fixture_predictor(tmp_path)

    # Providers available in DE vs US.
    assert predictor.list_providers("DE") == ["Amazon Prime Video", "Disney+", "Netflix"]
    assert predictor.list_providers("US") == ["Hulu", "Netflix"]

    # Pre-Top-K filtering returns up to top_k=3 Netflix movies in DE (50, 70, 90)
    # even when non-Netflix movies (40, 60, 80, 1027205) would otherwise rank above them.
    ratings = {10: 5, 20: 5, 30: 5}
    netflix_de = predictor.recommend_new_user(
        genres=["Action"],
        ratings=ratings,
        top_k=3,
        region="DE",
        providers=["Netflix"],
    )
    assert len(netflix_de) == 3
    assert {rec["movie_id"] for rec in netflix_de} == {50, 70, 90}

    # In US, only 50 (Hulu) and 1027205 (Netflix) have streaming availability.
    netflix_us = predictor.recommend_new_user(
        genres=["Action"],
        ratings=ratings,
        top_k=3,
        region="US",
        providers=["Netflix"],
    )
    assert [rec["movie_id"] for rec in netflix_us] == [1_027_205]

    # Legacy user predict() also supports pre-Top-K subscription filtering.
    mf_netflix_de = predictor.predict(user_id=1, top_k=3, region="DE", providers=["Netflix"])
    assert len(mf_netflix_de) == 3
    assert {rec["movie_id"] for rec in mf_netflix_de} == {50, 70, 90}

    # Unsupported region raises ValueError.
    with pytest.raises(ValueError, match="Unsupported region"):
        predictor.recommend_new_user(genres=["Action"], ratings=ratings, top_k=3, region="XX")


def test_fastapi_watch_providers_and_streaming_persistence(tmp_path):
    predictor = _build_fixture_predictor(tmp_path)

    # Seed a pre-existing SQLite DB without streaming columns to verify migration.
    db_path = tmp_path / "users.sqlite3"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                salt BLOB NOT NULL,
                password_hash BLOB NOT NULL,
                genres_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL
            )
            """
        )
    store = UserStore(db_path)
    store.ensure_schema()

    app.dependency_overrides[get_predictor] = lambda: predictor
    app.dependency_overrides[get_user_store] = lambda: store
    try:
        client = TestClient(app)

        # GET /catalog/providers
        de_prov = client.get("/catalog/providers", params={"region": "de"})
        assert de_prov.status_code == 200
        assert de_prov.json()["region"] == "DE"
        assert de_prov.json()["providers"] == ["Amazon Prime Video", "Disney+", "Netflix"]
        assert client.get("/catalog/providers", params={"region": "ZZ"}).status_code == 422

        # Register user and verify default streaming preferences in /auth/me.
        reg = client.post(
            "/auth/register",
            json={"username": "streamfan", "password": "stream-secret-password"},
        )
        assert reg.status_code == 201
        token = reg.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        assert reg.json()["user"]["streaming_region"] == "DE"
        assert reg.json()["user"]["streaming_providers"] == []

        # Persist streaming preferences via PUT /auth/me/streaming.
        client.put("/auth/me/genres", json={"genres": ["Action"]}, headers=headers)
        for mid in (10, 20, 30):
            client.post("/ratings", json={"movie_id": mid, "rating": 5}, headers=headers)

        upd = client.put(
            "/auth/me/streaming",
            json={"region": "de", "providers": ["Netflix", "netflix"]},
            headers=headers,
        )
        assert upd.status_code == 200
        assert upd.json() == {"region": "DE", "providers": ["Netflix"]}
        assert (
            client.put(
                "/auth/me/streaming",
                json={"region": "INVALID", "providers": []},
                headers=headers,
            ).status_code
            == 422
        )

        me = client.get("/auth/me", headers=headers).json()
        assert me["streaming_region"] == "DE"
        assert me["streaming_providers"] == ["Netflix"]

        # /recommend/me uses saved region + providers by default and attaches watch_providers.
        recs_me = client.get("/recommend/me", params={"top_k": 3}, headers=headers)
        assert recs_me.status_code == 200
        recs = recs_me.json()["recommendations"]
        assert len(recs) == 3
        assert {r["movie_id"] for r in recs} == {50, 70, 90}
        rec_90 = next(r for r in recs if r["movie_id"] == 90)
        assert rec_90["watch_providers"]["region"] == "DE"
        assert rec_90["watch_providers"]["flatrate"] == ["Netflix", "Amazon Prime Video"]

        # Explicit region/providers override saved preferences.
        recs_us = client.get(
            "/recommend/me",
            params=[("top_k", 3), ("region", "US"), ("providers", "Netflix")],
            headers=headers,
        ).json()["recommendations"]
        assert [r["movie_id"] for r in recs_us] == [1_027_205]
        assert recs_us[0]["watch_providers"]["region"] == "US"
        assert recs_us[0]["watch_providers"]["flatrate"] == ["Netflix"]

        # /recommend/new-user and /recommend also filter pre-Top-K and attach watch_providers.
        nu = client.post(
            "/recommend/new-user",
            json={
                "genres": ["Action"],
                "ratings": {"10": 5, "20": 5, "30": 5},
                "top_k": 3,
                "region": "DE",
                "providers": ["Netflix"],
            },
        )
        assert nu.status_code == 200
        assert {r["movie_id"] for r in nu.json()["recommendations"]} == {50, 70, 90}

        rec_post = client.post(
            "/recommend",
            json={"user_id": 1, "top_k": 3, "region": "DE", "providers": ["Netflix"]},
        )
        assert rec_post.status_code == 200
        assert {r["movie_id"] for r in rec_post.json()["recommendations"]} == {50, 70, 90}

        # /catalog/movies attaches watch_providers for requested region.
        cm = client.get(
            "/catalog/movies",
            params=[("movie_ids", 50), ("region", "US")],
        ).json()["movies"]
        assert cm[0]["watch_providers"]["region"] == "US"
        assert cm[0]["watch_providers"]["flatrate"] == ["Hulu"]
    finally:
        app.dependency_overrides.clear()


def _run_recommendations_and_credits() -> None:
    import streamlit as st

    from app.main import render_credits, render_dashboard
    from app.onboarding_auth import GENRES_KEY, RATINGS_KEY, get_api_client

    with st.sidebar:
        render_credits()
    render_dashboard(
        get_api_client(),
        st.session_state.get(GENRES_KEY, []),
        st.session_state.get(RATINGS_KEY, {}),
    )


def test_streamlit_streaming_filter_card_display_and_justwatch_credits(tmp_path, monkeypatch):
    predictor = _build_fixture_predictor(tmp_path)
    store = UserStore(tmp_path / "ui_users.sqlite3")
    token, profile = store.register_user("uiwatcher", "ui-secret-password")
    store.update_genres(profile["id"], ["Action"])
    for mid in (10, 20, 30):
        store.save_rating(profile["id"], mid, 5, f"Movie {mid}")

    app.dependency_overrides[get_predictor] = lambda: predictor
    app.dependency_overrides[get_user_store] = lambda: store
    app_main.available_providers.clear()
    app_main.community_metadata.clear()
    try:
        adapter = _FastAPISessionAdapter(TestClient(app))
        monkeypatch.setattr(
            onboarding_auth,
            "get_api_client",
            lambda *, base_url=None, token=None: RecommenderAPIClient(
                "http://backend:8000",
                session=adapter,
                token=token
                if token is not None
                else onboarding_auth.st.session_state.get(onboarding_auth.AUTH_TOKEN_KEY),
            ),
        )
        # Exercise Streamlit fallback card rendering so watch_providers + Credits render inline.
        monkeypatch.setattr(app_main, "load_recommendation_grid", lambda: None)
        monkeypatch.setattr(app_main, "fetch_poster", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(app_main, "alternate_poster", lambda *_args, **_kwargs: None)

        at = AppTest.from_function(_run_recommendations_and_credits)
        at.session_state[onboarding_auth.AUTH_KEY] = "uiwatcher"
        at.session_state[onboarding_auth.AUTH_TOKEN_KEY] = token
        at.session_state[onboarding_auth.GENRES_KEY] = ["Action"]
        at.session_state[onboarding_auth.STREAMING_REGION_KEY] = "DE"
        at.session_state[onboarding_auth.STREAMING_PROVIDERS_KEY] = []
        at.session_state[onboarding_auth.RATINGS_KEY] = {
            10: {"title": "Movie Ten (1995)", "rating": 5},
            20: {"title": "Movie Twenty (1996)", "rating": 5},
            30: {"title": "Movie Thirty (1997)", "rating": 5},
        }
        at.run()
        assert not at.exception

        # JustWatch attribution is present in Credits alongside TMDB.
        assert any("JustWatch" in md.value for md in at.markdown)
        assert any("not endorsed or certified by TMDB" in text.value for text in at.markdown)

        # Select Netflix in My streaming services -> filters cards and persists to SQLite.
        services_ms = next(ms for ms in at.multiselect if ms.key == app_main.PROVIDERS_INPUT_KEY)
        services_ms.select("Netflix").run()
        assert not at.exception
        assert any("Stream on:" in md.value and "Netflix" in md.value for md in at.markdown)
        assert any("Watch options" in md.value for md in at.markdown)

        _, account = store.login_user("uiwatcher", "ui-secret-password")
        assert account["streaming_region"] == "DE"
        assert account["streaming_providers"] == ["Netflix"]

        # Switch region to US -> only Inception matches Netflix US.
        region_box = next(sb for sb in at.selectbox if sb.key == app_main.REGION_INPUT_KEY)
        region_box.select("US").run()
        assert not at.exception
        assert any("Inception (2010)" in sh.value for sh in at.subheader)

        # Empty-match message when selecting Hulu + Netflix in DE? Wait: select Disney+ in US (no US match).
        services_ms = next(ms for ms in at.multiselect if ms.key == app_main.PROVIDERS_INPUT_KEY)
        # Switch back to DE and select a service with no Action match, e.g. via US + Disney+.
        services_ms.set_value(["Disney+"]).run()
        assert not at.exception
        assert any("No unrated recommendations match" in info.value for info in at.info)

        # Verify React grid payload also forwards watch_providers when grid component is active.
        captured: dict[str, dict] = {}
        monkeypatch.setattr(
            app_main,
            "load_recommendation_grid",
            lambda: (
                lambda *, key, data, on_rating_change: (
                    captured.setdefault(key, data) and SimpleNamespace(rating=None)
                )
            ),
        )
        api_client = RecommenderAPIClient("http://backend:8000", session=adapter, token=token)
        at.session_state[app_main.PROVIDERS_INPUT_KEY] = ["Netflix"]
        at.session_state[app_main.REGION_INPUT_KEY] = "DE"
        app_main.render_community_shelf(api_client, {}, region="DE")
        assert "community_ranking" in captured
        assert all("watch_providers" in card for card in captured["community_ranking"]["movies"])
    finally:
        app_main.available_providers.clear()
        app_main.community_metadata.clear()
        app.dependency_overrides.clear()


def test_list_region_providers_and_matching_helpers():
    by_movie = {
        1: {
            "DE": {
                "flatrate": ["Netflix"],
                "free": ["Joyn"],
                "rent": ["Apple TV"],
                "buy": [],
                "link": None,
            },
            "US": {"flatrate": ["Max"], "free": [], "rent": [], "buy": [], "link": None},
        }
    }
    assert list_region_providers(by_movie, "DE") == ["Joyn", "Netflix"]
    assert list_region_providers(by_movie, "US") == ["Max"]
    assert movie_matches_providers(by_movie[1], "DE", {"joyn"}) is True
    assert movie_matches_providers(by_movie[1], "DE", {"Apple TV"}) is False  # rent only
    assert movie_matches_providers(by_movie[1], "DE", set()) is True
