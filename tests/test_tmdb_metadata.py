from __future__ import annotations

import csv
import json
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
from app.api_client import APIError, RecommenderAPIClient
from src.data.enrich_tmdb_metadata import (
    TMDBMetadataClient,
    encode_metadata,
    latest_metadata_key,
    parse_tmdb_movie_details,
    publish,
    stage,
    truncate_overview,
)
from src.data.ingest_tmdb_movies import encode_additions
from src.data.storage import sha256_hex
from src.data.tmdb_posters import encode_mapping, mapping_key
from src.models.batch_recommend import train_and_save
from src.serving.movie_metadata import decode_metadata, load_movie_metadata
from src.serving.predictor import ModelPredictor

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
    resp = Mock(status_code=status, headers=headers or {})
    resp.json.return_value = payload
    if status >= 400:
        resp.raise_for_status.side_effect = requests.HTTPError(str(status))
    return resp


def _tmdb_details(
    *,
    directors: list[str] | None = None,
    cast: list[tuple[int, str]] | None = None,
    runtime: int | None = 148,
    overview: str = "A thief who steals secrets through dream-sharing technology.",
    keywords: list[str] | None = None,
) -> dict:
    crew = [{"job": "Director", "name": name} for name in (directors or ["Christopher Nolan"])]
    crew.append({"job": "Producer", "name": "Emma Thomas"})
    cast_entries = [
        {"order": order, "name": name}
        for order, name in (
            cast or [(1, "Joseph Gordon-Levitt"), (0, "Leonardo DiCaprio"), (2, "Elliot Page")]
        )
    ]
    return {
        "runtime": runtime,
        "overview": overview,
        "credits": {"crew": crew, "cast": cast_entries},
        "keywords": {"keywords": [{"name": kw} for kw in (keywords or ["heist", "dream"])]},
    }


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


def _build_fixture_predictor(tmp_path: Path, *, with_metadata: bool = True) -> ModelPredictor:
    tmp_path.mkdir(parents=True, exist_ok=True)
    ratings_csv = tmp_path / "ratings.csv"
    ratings_csv.write_text(
        "user_id,movie_id,rating,title\n"
        "1,10,5,Toy Action (1995)\n"
        "1,20,4,Comedy Night (1998)\n"
        "2,10,4,Toy Action (1995)\n"
        "2,30,5,Space Quest (2001)\n"
        "3,20,5,Comedy Night (1998)\n"
        "3,40,4,Action Hero (1999)\n"
        "4,30,4,Space Quest (2001)\n"
        "4,50,5,Funny Sci-Fi (2002)\n"
        "5,40,3,Action Hero (1999)\n"
        "5,60,5,Drama Story (1994)\n",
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
                ("10", "Toy Action (1995)", "Action|Adventure", "1995"),
                ("20", "Comedy Night (1998)", "Comedy", "1998"),
                ("30", "Space Quest (2001)", "Action|Sci-Fi", "2001"),
                ("40", "Action Hero (1999)", "Action", "1999"),
                ("50", "Funny Sci-Fi (2002)", "Comedy|Sci-Fi", "2002"),
                ("60", "Drama Story (1994)", "Drama", "1994"),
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

    metadata_path = tmp_path / "movie-metadata.json"
    if with_metadata:
        metadata_path.write_bytes(
            encode_metadata(
                {
                    "schema_version": 1,
                    "movies": [
                        {
                            "movie_id": 10,
                            "tmdb_id": 862,
                            "directors": ["John Lasseter"],
                            "cast": ["Tom Hanks", "Tim Allen"],
                            "runtime_minutes": 81,
                            "overview": "Toys come to life when humans leave the room.",
                            "keywords": ["friendship", "toys"],
                        },
                        {
                            "movie_id": 60,
                            "tmdb_id": 194,
                            "directors": ["Jean-Pierre Jeunet"],
                            "cast": ["Audrey Tautou"],
                            "runtime_minutes": 122,
                            "overview": "Amélie decides to help those around her.",
                            "keywords": ["paris", "whimsical"],
                        },
                        {
                            "movie_id": 1_027_205,
                            "tmdb_id": 27205,
                            "directors": ["Christopher Nolan"],
                            "cast": ["Leonardo DiCaprio", "Joseph Gordon-Levitt", "Elliot Page"],
                            "runtime_minutes": 148,
                            "overview": "A thief enters shared dreams to plant an idea.",
                            "keywords": ["heist", "dream", "subconscious"],
                        },
                    ],
                }
            )
        )

    return ModelPredictor(
        model_path=model_path,
        catalog_path=catalog_path,
        additions_path=additions_path,
        metadata_path=metadata_path if with_metadata else tmp_path / "missing-metadata.json",
    )


def test_parse_tmdb_movie_details_and_overview_truncation():
    long_overview = " ".join(["dream"] * 100)
    truncated = truncate_overview(long_overview, max_chars=50)
    assert truncated is not None
    assert len(truncated) <= 50
    assert truncated.endswith("...")

    parsed = parse_tmdb_movie_details(
        1_027_205,
        27205,
        _tmdb_details(
            directors=["Christopher Nolan", "Christopher Nolan"],
            cast=[(2, "Elliot Page"), (0, "Leonardo DiCaprio"), (1, "Joseph Gordon-Levitt")],
            runtime=148,
            overview=long_overview,
            keywords=["heist", "dream", "Heist"],
        ),
    )
    assert parsed["directors"] == ["Christopher Nolan"]
    assert parsed["cast"] == ["Leonardo DiCaprio", "Joseph Gordon-Levitt", "Elliot Page"]
    assert parsed["runtime_minutes"] == 148
    assert parsed["keywords"] == ["heist", "dream"]
    assert len(parsed["overview"]) <= 400


def test_tmdb_metadata_client_auth_404_and_retries():
    session = Mock()
    session.get.side_effect = [
        _http_response(429, headers={"Retry-After": "90"}),
        _http_response(payload=_tmdb_details()),
        _http_response(404),
    ]
    sleep = Mock()
    client = TMDBMetadataClient("secret-token", session=session, sleep=sleep)

    details = client.get_movie_details(27205)
    assert details is not None
    assert session.get.call_args.kwargs["headers"]["Authorization"] == "Bearer secret-token"
    assert session.get.call_args.kwargs["params"]["append_to_response"] == "credits,keywords"
    assert (30,) in [call.args for call in sleep.call_args_list]
    assert client.get_movie_details(999999) is None

    with pytest.raises(ValueError, match="TMDB_READ_TOKEN"):
        TMDBMetadataClient("")


def test_incremental_publish_chaining_noop_skip_and_stage(s3, tmp_path):
    _seed_b2_sources(s3)
    tmdb = Mock()
    tmdb.get_movie_details.side_effect = lambda tid: (
        _tmdb_details(directors=["John Lasseter"], runtime=81)
        if tid == 862
        else _tmdb_details(directors=["Christopher Nolan"], runtime=148)
    )

    # First run with limit=1 enriches movie 10 only -> v1.json.
    r1 = publish(
        s3,
        "bucket",
        tmdb,
        catalog_key=CATALOG_KEY,
        limit=1,
        now=datetime(2026, 12, 4, 7, 0, tzinfo=UTC),
    )
    assert r1["published"] is True
    assert r1["metadata"]["key"] == "catalog/tmdb-metadata/v1.json"
    assert r1["counts"]["added"] == 1
    assert r1["counts"]["remaining_unenriched"] == 1

    # Second run enriches only the remaining missing movie (1027205) -> v2.json.
    tmdb.get_movie_details.reset_mock()
    r2 = publish(
        s3,
        "bucket",
        tmdb,
        catalog_key=CATALOG_KEY,
        now=datetime(2026, 12, 5, 7, 0, tzinfo=UTC),
    )
    assert r2["published"] is True
    assert r2["metadata"]["key"] == "catalog/tmdb-metadata/v2.json"
    assert r2["counts"]["added"] == 1
    assert r2["counts"]["total"] == 2
    assert r2["counts"]["remaining_unenriched"] == 0
    tmdb.get_movie_details.assert_called_once_with(27205)

    # Third run finds no missing movies -> skips upload cleanly.
    tmdb.get_movie_details.reset_mock()
    r3 = publish(s3, "bucket", tmdb, catalog_key=CATALOG_KEY)
    assert r3["published"] is False
    assert r3["skipped"] is True
    assert latest_metadata_key(s3, "bucket") == (2, "catalog/tmdb-metadata/v2.json")
    tmdb.get_movie_details.assert_not_called()

    # Stage downloads and validates latest v2.json.
    output = tmp_path / "movie-metadata.json"
    staged = stage(s3, "bucket", output)
    assert staged["available"] is True
    assert staged["metadata_key"] == "catalog/tmdb-metadata/v2.json"
    assert staged["movie_count"] == 2
    loaded = load_movie_metadata(output)
    assert loaded[10]["directors"] == ["John Lasseter"]
    assert loaded[1_027_205]["directors"] == ["Christopher Nolan"]

    # Missing pinned metadata key fails closed.
    with pytest.raises(FileNotFoundError):
        stage(s3, "bucket", output, metadata_key="catalog/tmdb-metadata/v99.json")

    # No metadata in B2 yet -> stages valid empty v1 file.
    del s3.objects[("bucket", "catalog/tmdb-metadata/v1.json")]
    del s3.objects[("bucket", "catalog/tmdb-metadata/v2.json")]
    empty = stage(s3, "bucket", output)
    assert empty["available"] is False
    assert empty["movie_count"] == 0
    assert load_movie_metadata(output) == {}


@pytest.mark.parametrize(
    "mutation",
    ["wrong_schema", "duplicate_id", "bad_runtime", "non_list_cast", "corrupt_json"],
)
def test_invalid_metadata_sidecar_degrades_gracefully(mutation, tmp_path):
    payload = {
        "schema_version": 1,
        "movies": [
            {
                "movie_id": 10,
                "tmdb_id": 862,
                "directors": ["John Lasseter"],
                "cast": ["Tom Hanks"],
                "runtime_minutes": 81,
                "overview": "Toys come to life.",
                "keywords": ["toys"],
            }
        ],
    }
    if mutation == "wrong_schema":
        payload["schema_version"] = 2
    elif mutation == "duplicate_id":
        payload["movies"].append(dict(payload["movies"][0]))
    elif mutation == "bad_runtime":
        payload["movies"][0]["runtime_minutes"] = -5
    elif mutation == "non_list_cast":
        payload["movies"][0]["cast"] = "Tom Hanks"

    raw = b"{bad-json" if mutation == "corrupt_json" else json.dumps(payload).encode("utf-8")
    with pytest.raises(ValueError):
        decode_metadata(raw)

    path = tmp_path / "movie-metadata.json"
    path.write_bytes(raw)
    assert load_movie_metadata(path) == {}


def test_fastapi_search_and_enriched_metadata_payloads(tmp_path):
    predictor = _build_fixture_predictor(tmp_path, with_metadata=True)
    predictor.new_user_recommender._cold_start_vectors[1_027_205][0] += 2.0
    store = UserStore(tmp_path / "users.sqlite3")
    app.dependency_overrides[get_predictor] = lambda: predictor
    app.dependency_overrides[get_user_store] = lambda: store
    try:
        client = TestClient(app)

        # Search by director.
        by_director = client.get("/catalog/search", params={"q": "Christopher Nolan"})
        assert by_director.status_code == 200
        director_movies = by_director.json()["movies"]
        assert director_movies[0]["movie_id"] == 1_027_205
        assert director_movies[0]["directors"] == ["Christopher Nolan"]
        assert "Leonardo DiCaprio" in director_movies[0]["cast"]
        assert director_movies[0]["runtime_minutes"] == 148
        assert director_movies[0]["poster_url"].endswith("/inc.jpg")

        # Search by actor (partial, case-insensitive) and multi-token (director + year).
        by_actor = client.get("/catalog/search", params={"q": "dicaprio"}).json()["movies"]
        assert [m["movie_id"] for m in by_actor] == [1_027_205]

        by_multi = client.get("/catalog/search", params={"q": "nolan 2010"}).json()["movies"]
        assert [m["movie_id"] for m in by_multi] == [1_027_205]

        # Search by keyword.
        by_kw = client.get("/catalog/search", params={"q": "heist"}).json()["movies"]
        assert [m["movie_id"] for m in by_kw] == [1_027_205]

        # Search with accent folding.
        by_accent = client.get("/catalog/search", params={"q": "jeunet"}).json()["movies"]
        assert [m["movie_id"] for m in by_accent] == [60]

        # Blank query returns 422.
        assert client.get("/catalog/search", params={"q": "   "}).status_code == 422

        # Enriched metadata also flows into /recommend/me and /catalog/options.
        token = client.post(
            "/auth/register",
            json={"username": "alice", "password": "alice-secret-password"},
        ).json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        client.put("/auth/me/genres", json={"genres": ["Action", "Sci-Fi"]}, headers=headers)
        for mid in (10, 30, 40):
            client.post("/ratings", json={"movie_id": mid, "rating": 5}, headers=headers)

        recs = client.get("/recommend/me?top_k=5", headers=headers).json()["recommendations"]
        inc = next(r for r in recs if r["movie_id"] == 1_027_205)
        assert inc["directors"] == ["Christopher Nolan"]
        assert inc["runtime_minutes"] == 148
        assert inc["overview"]

        # Batch /catalog/movies lookup enriches specific movie IDs with metadata and posters.
        batch_resp = client.get(
            "/catalog/movies",
            params=[("movie_ids", 10), ("movie_ids", 1027205)],
        )
        assert batch_resp.status_code == 200
        batch_movies = {m["movie_id"]: m for m in batch_resp.json()["movies"]}
        assert batch_movies[10]["directors"] == ["John Lasseter"]
        assert batch_movies[10]["runtime_minutes"] == 81
        assert batch_movies[1_027_205]["directors"] == ["Christopher Nolan"]
        assert batch_movies[1_027_205]["overview"]
        assert batch_movies[1_027_205]["poster_url"].endswith("/inc.jpg")
        assert client.get("/catalog/movies", params={"movie_ids": 0}).status_code == 422

        # Graceful search without metadata still finds movies by title/genre.
        no_meta_predictor = _build_fixture_predictor(tmp_path / "no_meta", with_metadata=False)
        app.dependency_overrides[get_predictor] = lambda: no_meta_predictor
        title_search = client.get("/catalog/search", params={"q": "Space Quest"}).json()["movies"]
        assert [m["movie_id"] for m in title_search] == [30]
        assert title_search[0]["directors"] == []
    finally:
        app.dependency_overrides.clear()


def _run_search_and_card_ui() -> None:
    import streamlit as st

    from app.main import render_catalog_search, render_movie_card
    from app.onboarding_auth import RATINGS_KEY, get_api_client

    client = get_api_client()
    render_catalog_search(client, st.session_state.get(RATINGS_KEY, {}))
    if "card_movie" in st.session_state:
        render_movie_card(
            1,
            st.session_state["card_movie"],
            client,
            ["Action"],
            st.session_state.get(RATINGS_KEY, {}),
        )


def test_streamlit_search_by_director_inline_rate_and_card_metadata(tmp_path, monkeypatch):
    predictor = _build_fixture_predictor(tmp_path, with_metadata=True)
    store = UserStore(tmp_path / "users.sqlite3")
    token, _ = store.register_user("alice", "alice-secret-password")

    app.dependency_overrides[get_predictor] = lambda: predictor
    app.dependency_overrides[get_user_store] = lambda: store
    try:
        adapter = _FastAPISessionAdapter(TestClient(app))
        api_client = RecommenderAPIClient("http://backend:8000", session=adapter, token=token)
        assert api_client.search_catalog("Christopher Nolan")["movies"][0]["movie_id"] == 1_027_205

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
        # Avoid live network fetches for TMDB thumbnail bytes during UI test.
        monkeypatch.setattr("app.main.fetch_poster", lambda *_args, **_kwargs: None)

        at = AppTest.from_function(_run_search_and_card_ui)
        at.session_state[onboarding_auth.AUTH_KEY] = "alice"
        at.session_state[onboarding_auth.AUTH_TOKEN_KEY] = token
        at.session_state[onboarding_auth.RATINGS_KEY] = {}
        at.session_state["card_movie"] = {
            "movie_id": 10,
            "title": "Toy Action (1995)",
            "score": 4.75,
            "genres": ["Action", "Adventure"],
            "release_year": 1995,
            "directors": ["John Lasseter"],
            "cast": ["Tom Hanks", "Tim Allen"],
            "runtime_minutes": 81,
            "overview": "Toys come to life when humans leave the room.",
        }
        at.run()
        assert not at.exception
        assert not at.selectbox
        # Card metadata shows director, cast, runtime (without duplicate year), and collapsible Synopsis.
        assert any("John Lasseter" in md.value and "Tom Hanks" in md.value for md in at.markdown)
        card_meta_caps = [cap.value for cap in at.caption if "81 min" in cap.value]
        assert card_meta_caps
        assert all("1995" not in val for val in card_meta_caps)
        synopsis_expanders = [exp for exp in at.expander if exp.label == "Synopsis"]
        assert synopsis_expanders
        assert any(
            "Toys come to life" in md.value for exp in synopsis_expanders for md in exp.markdown
        )

        # Search by director -> Inception appears with credits -> rate inline -> persists to SQLite.
        at.text_input[0].input("Christopher Nolan").run()
        assert not at.exception
        assert not at.selectbox
        assert any("Inception (2010)" in md.value for md in at.markdown)
        assert any("Christopher Nolan" in md.value for md in at.markdown)
        search_meta_caps = [cap.value for cap in at.caption if "148 min" in cap.value]
        assert search_meta_caps
        assert all("2010" not in val for val in search_meta_caps)
        synopsis_expanders = [exp for exp in at.expander if exp.label == "Synopsis"]
        assert any("plant an idea" in md.value for exp in synopsis_expanders for md in exp.markdown)

        star_widget = next(fb for fb in at.feedback if fb.key == "onboarding_search_rating:1027205")
        star_widget.set_value(4).run()
        assert not at.exception

        assert 1_027_205 in at.session_state[onboarding_auth.RATINGS_KEY]
        assert at.session_state[onboarding_auth.RATINGS_KEY][1_027_205]["rating"] == 5
        assert any("Your rating: 5 / 5" in cap.value for cap in at.caption)

        _, account = store.login_user("alice", "alice-secret-password")
        saved_map = onboarding_auth.ratings_list_to_map(account["ratings"])
        assert saved_map[1_027_205]["rating"] == 5
        assert saved_map[1_027_205]["title"] == "Inception (2010)"

        # Editing the rating directly on the search card updates SQLite.
        star_widget = next(fb for fb in at.feedback if fb.key == "onboarding_search_rating:1027205")
        star_widget.set_value(2).run()
        assert not at.exception
        assert at.session_state[onboarding_auth.RATINGS_KEY][1_027_205]["rating"] == 3
        assert any("Your rating: 3 / 5" in cap.value for cap in at.caption)

        _, account = store.login_user("alice", "alice-secret-password")
        saved_map = onboarding_auth.ratings_list_to_map(account["ratings"])
        assert saved_map[1_027_205]["rating"] == 3
    finally:
        app.dependency_overrides.clear()


def test_dashboard_grid_payload_includes_enriched_metadata(monkeypatch):
    captured: dict[str, dict] = {}

    def fake_component(*, key, data, on_rating_change):
        captured[key] = data
        return SimpleNamespace(rating=None)

    monkeypatch.setattr(app_main, "load_recommendation_grid", lambda: fake_component)
    monkeypatch.setattr(app_main, "render_community_shelf", lambda client, ratings: None)
    monkeypatch.setattr(app_main, "render_metrics", lambda genres, ratings: None)
    monkeypatch.setattr(app_main, "alternate_poster", lambda movie: None)
    monkeypatch.setattr(app_main.st, "sidebar", Mock(__enter__=Mock(), __exit__=Mock()))
    monkeypatch.setattr(app_main.st, "slider", lambda *args, **kwargs: 5)

    client = Mock(base_url="http://backend", token="tok")
    client.recommend_for_me.return_value = {
        "model_version": "v1",
        "recommendations": [
            {
                "movie_id": 1_027_205,
                "title": "Inception (2010)",
                "score": 4.8,
                "genres": ["Action", "Sci-Fi"],
                "release_year": 2010,
                "directors": ["Christopher Nolan"],
                "cast": ["Leonardo DiCaprio", "Joseph Gordon-Levitt"],
                "runtime_minutes": 148,
                "overview": "A thief who steals corporate secrets through dream-sharing.",
                "is_new_release": True,
            },
        ],
    }

    ratings = {
        1: {"title": "One (1995)", "rating": 5},
        2: {"title": "Two (1996)", "rating": 4},
        3: {"title": "Three (1997)", "rating": 4},
    }

    app_main.render_dashboard(client, ["Action", "Sci-Fi"], ratings)

    cards = captured["onboarding_recommendation_grid"]["movies"]
    assert len(cards) == 1
    card = cards[0]
    assert card["directors"] == ["Christopher Nolan"]
    assert card["cast"] == ["Leonardo DiCaprio", "Joseph Gordon-Levitt"]
    assert card["runtime_minutes"] == 148
    assert card["overview"] == "A thief who steals corporate secrets through dream-sharing."
    assert card["is_new_release"] is True
    assert card["user_rating"] is None
    assert card["can_rate"] is True


def test_community_shelf_enriches_cards_with_metadata_and_handles_api_error(monkeypatch):
    captured: dict[str, dict] = {}

    def fake_component(*, key, data, on_rating_change):
        captured[key] = data
        return SimpleNamespace(rating=None)

    monkeypatch.setattr(app_main, "load_recommendation_grid", lambda: fake_component)
    monkeypatch.setattr(
        app_main,
        "community_ranking",
        lambda: {
            "minimum_votes": 500,
            "movies": [
                {
                    "rank": 1,
                    "movie_id": 318,
                    "title": "Shawshank Redemption, The (1994)",
                    "average": 4.5546,
                    "votes": 2227,
                    "genres": ["Drama"],
                    "release_year": 1994,
                },
            ],
        },
    )
    monkeypatch.setattr(app_main, "alternate_poster", lambda movie: None)

    app_main.community_metadata.clear()
    try:
        client = Mock(base_url="http://backend")
        client.get_catalog_movies.return_value = {
            "movies": [
                {
                    "movie_id": 318,
                    "title": "Shawshank Redemption, The (1994)",
                    "directors": ["Frank Darabont"],
                    "cast": ["Tim Robbins", "Morgan Freeman"],
                    "runtime_minutes": 142,
                    "overview": "Two imprisoned men bond over years.",
                    "poster_url": "https://image.tmdb.org/t/p/w185/abc123.jpg",
                    "has_poster": True,
                }
            ]
        }

        ratings = {318: {"title": "Shawshank Redemption, The (1994)", "rating": 5}}
        app_main.render_community_shelf(client, ratings)

        cards = captured["community_ranking"]["movies"]
        assert len(cards) == 1
        card = cards[0]
        assert card["directors"] == ["Frank Darabont"]
        assert card["cast"] == ["Tim Robbins", "Morgan Freeman"]
        assert card["runtime_minutes"] == 142
        assert card["overview"] == "Two imprisoned men bond over years."
        assert card["poster"] == "https://image.tmdb.org/t/p/w500/abc123.jpg"
        assert card["average"] == 4.5546
        assert card["votes"] == 2227
        assert card["user_rating"] == 5
        assert card["can_rate"] is True

        # Graceful degradation when backend lookup raises APIError.
        app_main.community_metadata.clear()
        client.get_catalog_movies.side_effect = APIError("backend down")
        app_main.render_community_shelf(client, ratings)

        fallback_card = captured["community_ranking"]["movies"][0]
        assert fallback_card["directors"] == []
        assert fallback_card["cast"] == []
        assert fallback_card["overview"] is None
        assert fallback_card["average"] == 4.5546
    finally:
        app_main.community_metadata.clear()
