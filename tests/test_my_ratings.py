from __future__ import annotations

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from api.auth_db import UserStore
from api.main import app, get_user_store
from app import main as app_main
from app import onboarding_auth
from app.api_client import APIError, RecommenderAPIClient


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


def _seed_user_ratings(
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


def _load_saved_ratings(store: UserStore, username: str, password: str) -> dict[int, dict]:
    _, profile = store.login_user(username, password)
    return onboarding_auth.ratings_list_to_map(profile["ratings"])


def test_delete_rating_persists_via_api_and_isolates_users(tmp_path):
    store = UserStore(tmp_path / "onboarding.sqlite3")
    app.dependency_overrides[get_user_store] = lambda: store
    try:
        alice_token = _seed_user_ratings(
            store,
            "alice",
            "alice-secret-password",
            ["Action", "Comedy"],
            {
                10: {"title": "Toy Action (1995)", "rating": 5},
                20: {"title": "Comedy Night (1998)", "rating": 4, "predicted_rating": 4.25},
                30: {"title": "Space Quest (2001)", "rating": 3},
            },
        )
        _seed_user_ratings(
            store,
            "bob",
            "bob-secret-password",
            ["Comedy"],
            {
                20: {"title": "Comedy Night (1998)", "rating": 5},
                40: {"title": "Action Hero (1999)", "rating": 2},
            },
        )

        adapter = _FastAPISessionAdapter(TestClient(app))
        alice_client = RecommenderAPIClient(
            "http://backend:8000", session=adapter, token=alice_token
        )

        remaining = onboarding_auth.delete_rating(20, client=alice_client)

        expected_alice = {
            10: {"title": "Toy Action (1995)", "rating": 5},
            30: {"title": "Space Quest (2001)", "rating": 3},
        }
        assert remaining == expected_alice
        assert _load_saved_ratings(store, "alice", "alice-secret-password") == expected_alice

        bob_ratings = _load_saved_ratings(store, "bob", "bob-secret-password")
        assert 20 in bob_ratings
        assert bob_ratings[20]["rating"] == 5
    finally:
        app.dependency_overrides.clear()


def test_delete_rating_down_to_zero_and_edge_cases(tmp_path):
    store = UserStore(tmp_path / "onboarding.sqlite3")
    app.dependency_overrides[get_user_store] = lambda: store
    try:
        alice_token = _seed_user_ratings(
            store,
            "alice",
            "alice-secret-password",
            ["Action"],
            {
                10: {"title": "Toy Action (1995)", "rating": 5},
                20: {"title": "Comedy Night (1998)", "rating": 4},
            },
        )
        adapter = _FastAPISessionAdapter(TestClient(app))
        alice_client = RecommenderAPIClient(
            "http://backend:8000", session=adapter, token=alice_token
        )

        assert onboarding_auth.delete_rating(10, client=alice_client) == {
            20: {"title": "Comedy Night (1998)", "rating": 4}
        }
        assert onboarding_auth.delete_rating(20, client=alice_client) == {}
        assert onboarding_auth.delete_rating(999, client=alice_client) == {}
        assert _load_saved_ratings(store, "alice", "alice-secret-password") == {}
    finally:
        app.dependency_overrides.clear()


def test_delete_saved_rating_api_error_preserves_session_state(monkeypatch):
    initial_ratings = {10: {"title": "Movie 10", "rating": 5}}
    fake_state = {onboarding_auth.RATINGS_KEY: dict(initial_ratings)}
    errors: list[str] = []

    monkeypatch.setattr(app_main.st, "session_state", fake_state)
    monkeypatch.setattr(app_main.st, "error", errors.append)

    def _raise_api_error(_movie_id: int, *, client=None) -> dict[int, dict]:
        raise APIError("Backend unavailable", status_code=503)

    monkeypatch.setattr(app_main, "delete_rating", _raise_api_error)

    assert app_main.delete_saved_rating(10) is False
    assert errors
    assert fake_state[onboarding_auth.RATINGS_KEY] == initial_ratings


def _run_my_ratings_page() -> None:
    import streamlit as st

    from app.main import render_my_ratings
    from app.onboarding_auth import GENRES_KEY, RATINGS_KEY

    render_my_ratings(
        st.session_state.get(GENRES_KEY, []),
        st.session_state.get(RATINGS_KEY, {}),
    )


def test_render_my_ratings_ui_edit_delete_flow_and_under_min_handling(tmp_path, monkeypatch):
    store = UserStore(tmp_path / "onboarding.sqlite3")
    app.dependency_overrides[get_user_store] = lambda: store
    try:
        initial_ratings = {
            10: {"title": "Toy Action (1995)", "rating": 5},
            20: {"title": "Comedy Night (1998)", "rating": 4, "predicted_rating": 4.15},
            30: {"title": "Space Quest (2001)", "rating": 3},
        }
        token = _seed_user_ratings(
            store,
            "alice",
            "alice-secret-password",
            ["Action", "Comedy"],
            initial_ratings,
        )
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

        at = AppTest.from_function(_run_my_ratings_page)
        at.session_state[onboarding_auth.AUTH_KEY] = "alice"
        at.session_state[onboarding_auth.AUTH_TOKEN_KEY] = token
        at.session_state[onboarding_auth.GENRES_KEY] = ["Action", "Comedy"]
        at.session_state[onboarding_auth.RATINGS_KEY] = dict(initial_ratings)
        at.run()

        assert not at.exception
        assert not at.selectbox
        # Update movie 20 rating via 5-star feedback -> PUT /ratings/20.
        edit_20 = next(fb for fb in at.feedback if fb.key == "onboarding_edit_rating:20")
        assert edit_20.value == 3
        edit_20.set_value(1)
        next(btn for btn in at.button if btn.key == "onboarding_save_edits").click().run()
        assert not at.exception
        assert _load_saved_ratings(store, "alice", "alice-secret-password")[20]["rating"] == 2

        # Clearing a star safely preserves the saved rating on save.
        edit_20 = next(fb for fb in at.feedback if fb.key == "onboarding_edit_rating:20")
        edit_20.set_value(None)
        next(btn for btn in at.button if btn.key == "onboarding_save_edits").click().run()
        assert not at.exception
        assert _load_saved_ratings(store, "alice", "alice-secret-password")[20]["rating"] == 2

        # Delete movie 20 via UI -> DELETE /ratings/20.
        delete_20 = next(btn for btn in at.button if btn.key == "onboarding_delete_rating:20")
        delete_20.click().run()

        assert not at.exception
        assert 20 not in at.session_state[onboarding_auth.RATINGS_KEY]
        assert set(at.session_state[onboarding_auth.RATINGS_KEY]) == {10, 30}
        assert set(_load_saved_ratings(store, "alice", "alice-secret-password")) == {10, 30}
        assert any(
            "Rate 1 more movie in Rate Movies to see recommendations." in msg.value
            for msg in at.info
        )

        next(btn for btn in at.button if btn.key == "onboarding_delete_rating:10").click().run()
        assert not at.exception
        assert set(at.session_state[onboarding_auth.RATINGS_KEY]) == {30}

        next(btn for btn in at.button if btn.key == "onboarding_delete_rating:30").click().run()
        assert not at.exception
        assert at.session_state[onboarding_auth.RATINGS_KEY] == {}
        assert _load_saved_ratings(store, "alice", "alice-secret-password") == {}
        assert any("Your saved ratings will appear here." in msg.value for msg in at.info)
    finally:
        app.dependency_overrides.clear()


def _run_auth_gate_page() -> None:
    from app.onboarding_auth import render_auth_gate

    render_auth_gate()


def test_streamlit_auth_gate_register_and_login_via_api(tmp_path, monkeypatch):
    store = UserStore(tmp_path / "onboarding.sqlite3")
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

        at = AppTest.from_function(_run_auth_gate_page)
        at.run()
        assert not at.exception

        # Register tab inputs are text_inputs[2], [3], [4].
        at.text_input[2].input("newuser")
        at.text_input[3].input("very-secure-password")
        at.text_input[4].input("very-secure-password")
        next(btn for btn in at.button if btn.label == "Create account").click().run()

        assert not at.exception
        assert at.session_state[onboarding_auth.AUTH_KEY] == "newuser"
        assert at.session_state[onboarding_auth.AUTH_TOKEN_KEY]

        # Log out revokes token and returns to auth screen.
        next(btn for btn in at.button if btn.label == "Log out").click().run()
        assert not at.exception
        assert onboarding_auth.AUTH_KEY not in at.session_state
        assert onboarding_auth.AUTH_TOKEN_KEY not in at.session_state

        # Log back in with the newly registered account.
        at.text_input[0].input("newuser")
        at.text_input[1].input("very-secure-password")
        next(btn for btn in at.button if btn.label == "Log in").click().run()

        assert not at.exception
        assert at.session_state[onboarding_auth.AUTH_KEY] == "newuser"
        assert at.session_state[onboarding_auth.AUTH_TOKEN_KEY]
    finally:
        app.dependency_overrides.clear()
