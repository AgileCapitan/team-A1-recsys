from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from api.auth_db import UserStore
from api.main import app, get_predictor, get_user_store
from app import main as app_main
from app import onboarding_auth
from app.api_client import RecommenderAPIClient
from src.data.enrich_tmdb_metadata import encode_metadata
from src.data.enrich_watch_providers import encode_watch_providers
from src.data.ingest_tmdb_movies import encode_additions
from src.models.batch_recommend import train_and_save
from src.serving.predictor import ModelPredictor
from src.serving.watch_providers import SUPPORTED_REGIONS

GRID_DIR = Path(__file__).resolve().parents[1] / "app" / "recommendation_grid"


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


def _build_fixture_predictor(tmp_path: Path) -> ModelPredictor:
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
                        "keywords": ["toy", "friendship"],
                    },
                    {
                        "movie_id": 1_027_205,
                        "tmdb_id": 27205,
                        "directors": ["Christopher Nolan"],
                        "cast": ["Leonardo DiCaprio", "Joseph Gordon-Levitt"],
                        "runtime_minutes": 148,
                        "overview": "A thief enters shared dreams to plant an idea.",
                        "keywords": ["dream", "heist"],
                    },
                ],
            }
        )
    )

    providers_path = tmp_path / "watch-providers.json"
    providers_path.write_bytes(
        encode_watch_providers(
            {
                "schema_version": 1,
                "base_catalog_key": "processed/movielens-1m/v1/movies.csv",
                "regions": list(SUPPORTED_REGIONS),
                "updated_at_utc": "2026-12-15T09:00:00+00:00",
                "movies": [
                    {
                        "movie_id": 1_027_205,
                        "tmdb_id": 27205,
                        "regions": {
                            "DE": {
                                "flatrate": ["Netflix"],
                                "free": [],
                                "rent": ["Apple TV"],
                                "buy": [],
                                "link": "https://www.themoviedb.org/movie/27205/watch?locale=DE",
                            },
                            "US": {
                                "flatrate": ["Max"],
                                "free": [],
                                "rent": [],
                                "buy": [],
                                "link": "https://www.themoviedb.org/movie/27205/watch?locale=US",
                            },
                        },
                    }
                ],
            }
        )
    )

    return ModelPredictor(
        model_path=model_path,
        catalog_path=catalog_path,
        additions_path=additions_path,
        metadata_path=metadata_path,
        watch_providers_path=providers_path,
    )


def test_user_store_watchlist_crud_isolation_cascade_and_rating_cleanup(tmp_path):
    db_path = tmp_path / "watchlist.sqlite3"
    store = UserStore(db_path)
    _, alice = store.register_user("alice", "alice-secret-password")
    _, bob = store.register_user("bob", "bob-secret-password")

    # Add two movies; verify newest-first ordering and idempotency.
    first, created1 = store.add_to_watchlist(alice["id"], 10, "Toy Action (1995)")
    second, created2 = store.add_to_watchlist(alice["id"], 30, "Space Quest (2001)")
    dup, created_dup = store.add_to_watchlist(alice["id"], 10, "Different Title")
    assert created1 is True
    assert created2 is True
    assert created_dup is False
    assert dup["added_at"] == first["added_at"]
    assert dup["title"] == "Toy Action (1995)"

    # Bob's watchlist is strictly isolated from Alice's.
    store.add_to_watchlist(bob["id"], 40, "Action Hero (1999)")
    assert [item["movie_id"] for item in store.list_watchlist(bob["id"])] == [40]

    # Persistence across a brand-new UserStore instance.
    reopened = UserStore(db_path)
    alice_items = reopened.list_watchlist(alice["id"])
    assert [item["movie_id"] for item in alice_items] == [30, 10]
    assert alice_items[0]["added_at"] == second["added_at"]

    # Saving a rating for movie 30 automatically removes it from Alice's watchlist.
    reopened.save_rating(alice["id"], 30, 5, "Space Quest (2001)")
    assert [item["movie_id"] for item in reopened.list_watchlist(alice["id"])] == [10]

    # Re-adding movie 30 and updating its rating also removes it from Alice's watchlist.
    reopened.add_to_watchlist(alice["id"], 30, "Space Quest (2001)")
    reopened.update_rating(alice["id"], 30, 4)
    assert [item["movie_id"] for item in reopened.list_watchlist(alice["id"])] == [10]

    # Removing an existing vs missing item returns True then False.
    assert reopened.remove_from_watchlist(alice["id"], 10) is True
    assert reopened.remove_from_watchlist(alice["id"], 10) is False

    # Deleting a user cascades to their watchlist rows.
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("DELETE FROM users WHERE id = ?", (bob["id"],))
    assert reopened.list_watchlist(bob["id"]) == []


def test_fastapi_watchlist_endpoints_enrichment_and_auto_remove(tmp_path):
    predictor = _build_fixture_predictor(tmp_path)
    store = UserStore(tmp_path / "api_watchlist.sqlite3")
    app.dependency_overrides[get_predictor] = lambda: predictor
    app.dependency_overrides[get_user_store] = lambda: store
    try:
        client = TestClient(app)

        # Auth enforcement (401).
        assert client.get("/watchlist").status_code == 401
        assert client.post("/watchlist", json={"movie_id": 10}).status_code == 401
        assert client.delete("/watchlist/10").status_code == 401

        reg = client.post(
            "/auth/register",
            json={"username": "watcher", "password": "watcher-secret-password"},
        )
        assert reg.status_code == 201
        assert reg.json()["user"]["watchlist"] == []
        headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

        # POST /watchlist resolves title from catalog if omitted, returns 201 then 200 on duplicate.
        add_10 = client.post("/watchlist", json={"movie_id": 10}, headers=headers)
        assert add_10.status_code == 201
        assert add_10.json()["title"] == "Toy Action (1995)"
        assert add_10.json()["directors"] == ["John Lasseter"]

        dup_10 = client.post("/watchlist", json={"movie_id": 10}, headers=headers)
        assert dup_10.status_code == 200
        assert dup_10.json()["added_at"] == add_10.json()["added_at"]

        add_inc = client.post("/watchlist", json={"movie_id": 1_027_205}, headers=headers)
        assert add_inc.status_code == 201
        inc_body = add_inc.json()
        assert inc_body["title"] == "Inception (2010)"
        assert inc_body["poster_url"].endswith("/inc.jpg")
        assert inc_body["watch_providers"]["region"] == "DE"
        assert inc_body["watch_providers"]["flatrate"] == ["Netflix"]

        # GET /watchlist orders newest-first and honors region query override.
        wl_us = client.get("/watchlist", params={"region": "US"}, headers=headers)
        assert wl_us.status_code == 200
        assert wl_us.json()["count"] == 2
        assert [item["movie_id"] for item in wl_us.json()["items"]] == [1_027_205, 10]
        assert wl_us.json()["items"][0]["watch_providers"]["region"] == "US"
        assert wl_us.json()["items"][0]["watch_providers"]["flatrate"] == ["Max"]

        # Invalid region returns 422.
        assert client.get("/watchlist", params={"region": "ZZ"}, headers=headers).status_code == 422

        # /auth/me includes watchlist items newest-first.
        me = client.get("/auth/me", headers=headers).json()
        assert [item["movie_id"] for item in me["watchlist"]] == [1_027_205, 10]

        # Rating movie 10 via POST /ratings removes it from watchlist automatically.
        rate_10 = client.post("/ratings", json={"movie_id": 10, "rating": 5}, headers=headers)
        assert rate_10.status_code == 201
        wl_after_rate = client.get("/watchlist", headers=headers).json()
        assert [item["movie_id"] for item in wl_after_rate["items"]] == [1_027_205]

        # DELETE /watchlist/{movie_id} returns 204 then 404.
        assert client.delete("/watchlist/1027205", headers=headers).status_code == 204
        assert client.delete("/watchlist/1027205", headers=headers).status_code == 404
        assert client.get("/watchlist", headers=headers).json()["count"] == 0
    finally:
        app.dependency_overrides.clear()


def test_api_client_watchlist_methods(tmp_path):
    predictor = _build_fixture_predictor(tmp_path)
    store = UserStore(tmp_path / "client_watchlist.sqlite3")
    token, _ = store.register_user("clientuser", "client-secret-password")

    app.dependency_overrides[get_predictor] = lambda: predictor
    app.dependency_overrides[get_user_store] = lambda: store
    try:
        adapter = _FastAPISessionAdapter(TestClient(app))
        client = RecommenderAPIClient("http://backend:8000", session=adapter, token=token)

        added = client.add_to_watchlist(1_027_205, region="US")
        assert added["movie_id"] == 1_027_205
        assert added["watch_providers"]["flatrate"] == ["Max"]

        listing = client.get_watchlist(region="DE")
        assert listing["count"] == 1
        assert listing["items"][0]["watch_providers"]["flatrate"] == ["Netflix"]

        client.remove_from_watchlist(1_027_205)
        assert client.get_watchlist()["count"] == 0
    finally:
        app.dependency_overrides.clear()


def test_dashboard_and_community_grid_forward_in_watchlist_and_handle_triggers(monkeypatch):
    captured: dict[str, dict] = {}
    trigger_state = {"watchlist": {"movie_id": 30, "title": "Space Quest (2001)", "action": "add"}}

    def fake_component(*, key, data, on_rating_change, on_watchlist_change=None):
        captured[key] = data
        return SimpleNamespace(rating=None, watchlist=trigger_state["watchlist"])

    monkeypatch.setattr(app_main, "load_recommendation_grid", lambda: fake_component)
    monkeypatch.setattr(app_main, "render_metrics", lambda genres, ratings: None)
    monkeypatch.setattr(app_main, "alternate_poster", lambda movie: None)
    monkeypatch.setattr(app_main.st, "sidebar", Mock(__enter__=Mock(), __exit__=Mock()))
    monkeypatch.setattr(app_main.st, "slider", lambda *args, **kwargs: 5)
    rerun = Mock()
    monkeypatch.setattr(app_main.st, "rerun", rerun)

    added_calls: list[tuple] = []
    removed_calls: list[int] = []
    monkeypatch.setattr(
        app_main,
        "persist_watchlist_add",
        lambda movie_id, title, *, region=None, client=None: (
            added_calls.append((movie_id, title, region)) or True
        ),
    )
    monkeypatch.setattr(
        app_main,
        "persist_watchlist_remove",
        lambda movie_id, *, client=None: removed_calls.append(movie_id) or True,
    )
    monkeypatch.setattr(
        app_main,
        "community_ranking",
        lambda: {
            "minimum_votes": 500,
            "movies": [
                {
                    "rank": 1,
                    "movie_id": 10,
                    "title": "Toy Action (1995)",
                    "average": 4.5,
                    "votes": 2000,
                    "genres": ["Action"],
                    "release_year": 1995,
                }
            ],
        },
    )

    app_main.st.session_state[onboarding_auth.WATCHLIST_KEY] = {
        10: {"movie_id": 10, "title": "Toy Action (1995)", "added_at": "2026-12-15T09:00:00+00:00"}
    }
    try:
        client = Mock(base_url="http://backend", token="tok")
        client.get_providers.return_value = {"providers": []}
        client.get_catalog_movies.return_value = {"movies": []}
        client.recommend_for_me.return_value = {
            "model_version": "v1",
            "recommendations": [
                {
                    "movie_id": 30,
                    "title": "Space Quest (2001)",
                    "score": 4.7,
                    "genres": ["Action"],
                }
            ],
        }
        ratings = {
            1: {"title": "One (1995)", "rating": 5},
            2: {"title": "Two (1996)", "rating": 4},
            3: {"title": "Three (1997)", "rating": 4},
        }
        app_main.render_dashboard(client, ["Action"], ratings)

        rec_cards = captured["onboarding_recommendation_grid"]["movies"]
        assert rec_cards[0]["in_watchlist"] is False
        comm_cards = captured["community_ranking"]["movies"]
        assert comm_cards[0]["in_watchlist"] is True
        assert added_calls == [(30, "Space Quest (2001)", "DE")]
        assert rerun.call_count == 1

        # Remove trigger from community shelf when movie 10 is in watchlist.
        trigger_state["watchlist"] = {
            "movie_id": 10,
            "title": "Toy Action (1995)",
            "action": "remove",
        }
        app_main.render_community_shelf(client, ratings, region="DE")
        assert removed_calls == [10]
        assert rerun.call_count == 2
    finally:
        app_main.st.session_state.pop(onboarding_auth.WATCHLIST_KEY, None)


def _run_watchlist_page() -> None:
    import streamlit as st

    from app.main import render_watchlist
    from app.onboarding_auth import RATINGS_KEY, WATCHLIST_KEY, get_api_client

    render_watchlist(
        get_api_client(),
        st.session_state.get(RATINGS_KEY, {}),
        st.session_state.get(WATCHLIST_KEY, {}),
    )


def _run_search_page() -> None:
    import streamlit as st

    from app.main import render_catalog_search
    from app.onboarding_auth import RATINGS_KEY, get_api_client

    render_catalog_search(get_api_client(), st.session_state.get(RATINGS_KEY, {}))


def test_streamlit_watchlist_page_empty_remove_and_quick_rate(tmp_path, monkeypatch):
    predictor = _build_fixture_predictor(tmp_path)
    store = UserStore(tmp_path / "st_watchlist.sqlite3")
    token, profile = store.register_user("wluser", "watchlist-secret-password")

    app.dependency_overrides[get_predictor] = lambda: predictor
    app.dependency_overrides[get_user_store] = lambda: store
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
        monkeypatch.setattr(app_main, "fetch_poster", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(app_main, "alternate_poster", lambda *_args, **_kwargs: None)

        # 1. Empty state renders guidance and navigation buttons.
        at = AppTest.from_function(_run_watchlist_page)
        at.session_state[onboarding_auth.AUTH_KEY] = "wluser"
        at.session_state[onboarding_auth.AUTH_TOKEN_KEY] = token
        at.session_state[onboarding_auth.RATINGS_KEY] = {}
        at.session_state[onboarding_auth.WATCHLIST_KEY] = {}
        at.run()
        assert not at.exception
        assert any("watchlist is empty" in info.value.lower() for info in at.info)
        assert any(btn.label == "Rate movies" for btn in at.button)

        # 2. Seed two movies -> Watchlist shows metadata & streaming availability -> Remove works -> Quick-rate moves to My Ratings.
        store.add_to_watchlist(profile["id"], 10, "Toy Action (1995)")
        store.add_to_watchlist(profile["id"], 1_027_205, "Inception (2010)")

        at2 = AppTest.from_function(_run_watchlist_page)
        at2.session_state[onboarding_auth.AUTH_KEY] = "wluser"
        at2.session_state[onboarding_auth.AUTH_TOKEN_KEY] = token
        at2.session_state[onboarding_auth.RATINGS_KEY] = {}
        at2.session_state[onboarding_auth.WATCHLIST_KEY] = {}
        at2.session_state[onboarding_auth.STREAMING_REGION_KEY] = "DE"
        at2.run()
        assert not at2.exception
        assert any("Inception (2010)" in sh.value for sh in at2.subheader)
        assert any("Toy Action (1995)" in sh.value for sh in at2.subheader)
        assert any("Stream on:" in md.value and "Netflix" in md.value for md in at2.markdown)

        # Remove Toy Action (1995).
        next(btn for btn in at2.button if btn.key == "onboarding_watchlist_remove:10").click().run()
        assert not at2.exception
        assert [item["movie_id"] for item in store.list_watchlist(profile["id"])] == [1_027_205]

        # Quick-rate Inception (5 stars) -> saves rating and removes from watchlist.
        star_fb = next(fb for fb in at2.feedback if fb.key == "onboarding_watchlist_rating:1027205")
        star_fb.set_value(4).run()
        assert not at2.exception
        assert 1_027_205 in at2.session_state[onboarding_auth.RATINGS_KEY]
        assert at2.session_state[onboarding_auth.RATINGS_KEY][1_027_205]["rating"] == 5
        assert store.list_watchlist(profile["id"]) == []
        assert any(
            r["movie_id"] == 1_027_205 and r["rating"] == 5
            for r in store.list_ratings(profile["id"])
        )

        # 3. Rate Movies search card toggles + Watchlist / ✓ In Watchlist.
        at_search = AppTest.from_function(_run_search_page)
        at_search.session_state[onboarding_auth.AUTH_KEY] = "wluser"
        at_search.session_state[onboarding_auth.AUTH_TOKEN_KEY] = token
        at_search.session_state[onboarding_auth.RATINGS_KEY] = {}
        at_search.session_state[onboarding_auth.WATCHLIST_KEY] = {}
        at_search.run()
        at_search.text_input[0].input("Toy Action").run()
        toggle = next(
            btn for btn in at_search.button if btn.key == "onboarding_search_watchlist:10"
        )
        assert toggle.label == "+ Watchlist"
        toggle.click().run()
        assert not at_search.exception
        assert [item["movie_id"] for item in store.list_watchlist(profile["id"])] == [10]
        toggle_after = next(
            btn for btn in at_search.button if btn.key == "onboarding_search_watchlist:10"
        )
        assert toggle_after.label == "✓ In Watchlist"
    finally:
        app.dependency_overrides.clear()


def test_grid_jsx_and_css_watchlist_contracts():
    jsx = (GRID_DIR / "grid.jsx").read_text(encoding="utf-8")
    css = (GRID_DIR / "grid.css").read_text(encoding="utf-8")

    assert "WatchlistToggle" in jsx
    assert "in_watchlist" in jsx
    assert 'setTriggerValue("watchlist"' in jsx
    assert "+ Watchlist" in jsx
    assert "✓ In Watchlist" in jsx
    assert ".watchlist-button" in css
    assert ".watchlist-button.is-saved" in css
    assert json.loads((GRID_DIR / "package.json").read_text(encoding="utf-8"))["scripts"]["build"]


def test_recommend_for_me_excludes_watchlisted_movies_and_restores_on_remove(tmp_path):
    predictor = _build_fixture_predictor(tmp_path)
    store = UserStore(tmp_path / "rec_exclude_watchlist.sqlite3")
    token, profile = store.register_user("wlrecuser", "watchlist-secret-password")
    store.update_genres(profile["id"], ["Action", "Comedy", "Sci-Fi", "Drama"])
    store.save_rating(profile["id"], 10, 5, "Toy Action (1995)")
    store.save_rating(profile["id"], 20, 4, "Comedy Night (1998)")
    store.save_rating(profile["id"], 30, 5, "Space Quest (2001)")

    app.dependency_overrides[get_predictor] = lambda: predictor
    app.dependency_overrides[get_user_store] = lambda: store
    try:
        client = TestClient(app)
        headers = {"Authorization": f"Bearer {token}"}

        before = client.get("/recommend/me", params={"top_k": 5}, headers=headers)
        assert before.status_code == 200
        before_ids = [rec["movie_id"] for rec in before.json()["recommendations"]]
        assert before_ids, "Expected at least one recommendation before adding to watchlist"
        target_id = before_ids[0]

        # Adding the top recommendation to Watchlist removes it from /recommend/me.
        add_resp = client.post("/watchlist", json={"movie_id": target_id}, headers=headers)
        assert add_resp.status_code == 201

        after_add = client.get("/recommend/me", params={"top_k": 5}, headers=headers)
        assert after_add.status_code == 200
        after_add_ids = [rec["movie_id"] for rec in after_add.json()["recommendations"]]
        assert target_id not in after_add_ids

        # Removing it from Watchlist makes it eligible to return in /recommend/me again.
        del_resp = client.delete(f"/watchlist/{target_id}", headers=headers)
        assert del_resp.status_code == 204

        after_remove = client.get("/recommend/me", params={"top_k": 5}, headers=headers)
        assert after_remove.status_code == 200
        after_remove_ids = [rec["movie_id"] for rec in after_remove.json()["recommendations"]]
        assert target_id in after_remove_ids
    finally:
        app.dependency_overrides.clear()
