from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from api.auth_db import UserStore
from api.main import app, get_user_store
from app import main as app_main
from app import onboarding_auth
from app.api_client import RecommenderAPIClient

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


def _seed_user(
    store: UserStore,
    username: str,
    password: str,
    genres: list[str],
    ratings: dict[int, dict],
) -> str:
    token, profile = store.register_user(username, password)
    user_id = profile["id"]
    store.update_genres(user_id, genres)
    for movie_id, entry in ratings.items():
        store.save_rating(
            user_id=user_id,
            movie_id=movie_id,
            rating=int(entry["rating"]),
            title=str(entry["title"]),
            predicted_rating=entry.get("predicted_rating"),
        )
    return token


def _patch_api_client(monkeypatch, adapter: _FastAPISessionAdapter) -> None:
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


def test_community_shelf_passes_user_rating_and_supports_editing(monkeypatch):
    captured: dict[str, dict] = {}
    trigger_event = {"rating": None}
    saved_calls: list[dict] = []
    updated_calls: list[dict] = []

    def fake_component(*, key, data, on_rating_change):
        captured[key] = data
        return SimpleNamespace(rating=trigger_event["rating"])

    monkeypatch.setattr(app_main, "load_recommendation_grid", lambda: fake_component)
    monkeypatch.setattr(
        app_main,
        "community_ranking",
        lambda: {
            "minimum_votes": 500,
            "movies": [
                {
                    "rank": 1,
                    "movie_id": 10,
                    "title": "Rated Classic (1994)",
                    "average": 4.5,
                    "votes": 2000,
                    "genres": ["Drama"],
                    "release_year": 1994,
                },
                {
                    "rank": 2,
                    "movie_id": 20,
                    "title": "Unrated Gem (1997)",
                    "average": 4.3,
                    "votes": 1500,
                    "genres": ["Comedy"],
                    "release_year": 1997,
                },
            ],
        },
    )
    monkeypatch.setattr(app_main, "alternate_poster", lambda movie: None)
    monkeypatch.setattr(
        app_main,
        "persist_new_ratings",
        lambda payload, *, client=None: saved_calls.append(payload) or True,
    )
    monkeypatch.setattr(
        app_main,
        "persist_rating_updates",
        lambda payload, *, client=None: updated_calls.append(payload) or True,
    )
    rerun = Mock()
    monkeypatch.setattr(app_main.st, "rerun", rerun)

    ratings = {10: {"title": "Rated Classic (1994)", "rating": 4}}

    # Re-clicking the same rating (4) is a no-op.
    trigger_event["rating"] = {"movie_id": 10, "rating": 4}
    app_main.render_community_shelf(Mock(base_url="http://backend"), ratings)

    cards = {card["movie_id"]: card for card in captured["community_ranking"]["movies"]}
    assert cards[10]["user_rating"] == 4
    assert cards[10]["can_rate"] is True
    assert cards[20]["user_rating"] is None
    assert cards[20]["can_rate"] is True
    assert saved_calls == []
    assert updated_calls == []
    rerun.assert_not_called()

    # Clicking a new score (2) on already-rated movie 10 updates the rating and reruns.
    trigger_event["rating"] = {"movie_id": 10, "rating": 2}
    app_main.render_community_shelf(Mock(base_url="http://backend"), ratings)
    assert updated_calls == [{10: {"title": "Rated Classic (1994)", "rating": 2}}]
    assert saved_calls == []
    assert rerun.call_count == 1

    # Clicking 5 on unrated movie 20 persists a new rating and reruns.
    trigger_event["rating"] = {"movie_id": 20, "rating": 5}
    app_main.render_community_shelf(Mock(base_url="http://backend"), ratings)
    assert saved_calls == [{20: {"title": "Unrated Gem (1997)", "rating": 5}}]
    assert rerun.call_count == 2


def test_dashboard_passes_user_rating_and_persists_or_updates_star_trigger(monkeypatch):
    captured: dict[str, dict] = {}
    trigger_event = {"rating": {"movie_id": 30, "rating": 5}}
    saved_calls: list[dict] = []
    updated_calls: list[dict] = []

    def fake_component(*, key, data, on_rating_change):
        captured[key] = data
        return SimpleNamespace(rating=trigger_event["rating"])

    monkeypatch.setattr(app_main, "load_recommendation_grid", lambda: fake_component)
    monkeypatch.setattr(app_main, "render_community_shelf", lambda client, ratings: None)
    monkeypatch.setattr(app_main, "render_metrics", lambda genres, ratings: None)
    monkeypatch.setattr(app_main, "alternate_poster", lambda movie: None)
    monkeypatch.setattr(
        app_main,
        "persist_new_ratings",
        lambda payload, *, client=None: saved_calls.append(payload) or True,
    )
    monkeypatch.setattr(
        app_main,
        "persist_rating_updates",
        lambda payload, *, client=None: updated_calls.append(payload) or True,
    )
    monkeypatch.setattr(app_main.st, "sidebar", Mock(__enter__=Mock(), __exit__=Mock()))
    monkeypatch.setattr(app_main.st, "slider", lambda *args, **kwargs: 5)
    rerun = Mock()
    monkeypatch.setattr(app_main.st, "rerun", rerun)

    client = Mock(base_url="http://backend", token="tok")
    client.recommend_for_me.return_value = {
        "model_version": "v1",
        "recommendations": [
            {
                "movie_id": 30,
                "title": "Recommended Pick (2001)",
                "score": 4.4,
                "genres": ["Action"],
                "release_year": 2001,
            },
            {
                "movie_id": 10,
                "title": "Already Rated Pick (1999)",
                "score": 4.1,
                "genres": ["Drama"],
                "release_year": 1999,
            },
        ],
    }

    ratings = {
        10: {"title": "Already Rated Pick (1999)", "rating": 3, "predicted_rating": 4.1},
        11: {"title": "Two (1995)", "rating": 4},
        12: {"title": "Three (1996)", "rating": 5},
    }

    caption = Mock()
    monkeypatch.setattr(app_main.st, "caption", caption)
    app_main.render_dashboard(client, ["Action"], ratings)
    caption.assert_any_call(
        "The more movies you rate—whether good or bad—the better your recommendations become."
    )

    cards = {
        card["movie_id"]: card for card in captured["onboarding_recommendation_grid"]["movies"]
    }
    assert cards[30]["user_rating"] is None
    assert cards[30]["can_rate"] is True
    assert cards[10]["user_rating"] == 3
    assert cards[10]["can_rate"] is True
    assert saved_calls == [
        {30: {"title": "Recommended Pick (2001)", "rating": 5, "predicted_rating": 4.4}}
    ]
    assert updated_calls == []
    assert rerun.call_count == 1

    # Editing an already-rated card updates its score while preserving predicted_rating.
    trigger_event["rating"] = {"movie_id": 10, "rating": 5}
    app_main.render_dashboard(client, ["Action"], ratings)
    assert updated_calls == [
        {10: {"title": "Already Rated Pick (1999)", "rating": 5, "predicted_rating": 4.1}}
    ]
    assert rerun.call_count == 2


def _run_onboarding_page() -> None:
    import streamlit as st

    from app.main import render_onboarding
    from app.onboarding_auth import GENRES_KEY, RATINGS_KEY, get_api_client

    render_onboarding(
        get_api_client(),
        st.session_state.get(GENRES_KEY, []),
        st.session_state.get(RATINGS_KEY, {}),
    )


def test_onboarding_uses_star_feedback_instead_of_selectbox(tmp_path, monkeypatch):
    store = UserStore(tmp_path / "onboarding.sqlite3")
    app.dependency_overrides[get_user_store] = lambda: store
    app_main.catalog_for_rating.clear()
    try:
        token = _seed_user(store, "alice", "alice-secret-password", ["Action"], {})
        adapter = _FastAPISessionAdapter(TestClient(app))
        _patch_api_client(monkeypatch, adapter)

        monkeypatch.setattr(
            RecommenderAPIClient,
            "get_genres",
            lambda self: {"genres": ["Action", "Comedy"], "model_version": "v-test"},
        )
        monkeypatch.setattr(
            RecommenderAPIClient,
            "get_rating_options",
            lambda self, genres, per_genre=200: {
                "movies": [
                    {"movie_id": 101, "title": "Star Film One (1999)", "genres": ["Action"]},
                    {"movie_id": 102, "title": "Star Film Two (2000)", "genres": ["Comedy"]},
                ]
            },
        )
        monkeypatch.setattr(app_main, "alternate_poster", lambda movie: None)

        at = AppTest.from_function(_run_onboarding_page)
        at.session_state[onboarding_auth.AUTH_KEY] = "alice"
        at.session_state[onboarding_auth.AUTH_TOKEN_KEY] = token
        at.session_state[onboarding_auth.GENRES_KEY] = ["Action"]
        at.session_state[onboarding_auth.RATINGS_KEY] = {}
        at.run()

        assert not at.exception
        assert not at.selectbox

        movie_picker = next(ms for ms in at.multiselect if ms.key == "onboarding_movies:0:Action")
        movie_picker.select(101).run()
        assert not at.exception
        assert not at.selectbox

        # Submitting without selecting a star warns and does not save.
        next(btn for btn in at.button if btn.label == "Save ratings").click().run()
        assert any("Enter a rating for every selected movie." in w.value for w in at.warning)

        # Selecting 4th star (index 3) saves rating 4.
        star_widget = next(fb for fb in at.feedback if fb.key == "onboarding_rating:0:Action:101")
        star_widget.set_value(3)
        next(btn for btn in at.button if btn.label == "Save ratings").click().run()
        assert not at.exception

        _, profile = store.login_user("alice", "alice-secret-password")
        saved = onboarding_auth.ratings_list_to_map(profile["ratings"])
        assert saved[101] == {"title": "Star Film One (1999)", "rating": 4}
    finally:
        app_main.catalog_for_rating.clear()
        app.dependency_overrides.clear()


def test_recommendation_grid_css_and_jsx_star_contracts():
    css = (GRID_DIR / "grid.css").read_text(encoding="utf-8")
    jsx = (GRID_DIR / "grid.jsx").read_text(encoding="utf-8")

    # Card height alignment contracts
    assert "align-items:stretch" in css
    assert "flex:1" in css
    assert ".rail .card-rating" in css
    assert "margin-top:auto" in css

    # Dropdown removal & always-editable 5-star accessibility contracts
    assert "<select" not in jsx
    assert 'role="radiogroup"' in jsx
    assert 'role="radio"' in jsx
    assert "user_rating" in jsx
    assert "star-button is-filled" in jsx
    assert "star-slot" not in jsx
    assert "star-slot" not in css
    assert "Your rating for" in jsx
