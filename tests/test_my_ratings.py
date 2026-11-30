import json
import sqlite3

import pytest
from streamlit.testing.v1 import AppTest

from app import main as app_main
from app import onboarding_auth


def _seed_user_ratings(
    username: str,
    password: str,
    genres: list[str],
    ratings: dict[int, dict],
) -> None:
    onboarding_auth.create_account(username, password)
    with onboarding_auth.open_database() as connection:
        connection.execute(
            "UPDATE users SET genres_json = ?, ratings_json = ? WHERE username = ?",
            (json.dumps(genres), json.dumps(ratings), username),
        )


def _load_saved_ratings(username: str, password: str) -> dict[int, dict]:
    record = onboarding_auth.authenticate(username, password)
    assert record is not None
    return {int(movie_id): entry for movie_id, entry in json.loads(record["ratings_json"]).items()}


def test_delete_rating_persists_to_sqlite_and_isolates_users(tmp_path, monkeypatch):
    monkeypatch.setattr(onboarding_auth, "DATABASE_PATH", tmp_path / "onboarding.sqlite3")

    _seed_user_ratings(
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
        "bob",
        "bob-secret-password",
        ["Comedy"],
        {
            20: {"title": "Comedy Night (1998)", "rating": 5},
            40: {"title": "Action Hero (1999)", "rating": 2},
        },
    )

    remaining = onboarding_auth.delete_rating(20, username="alice")

    expected_alice = {
        10: {"title": "Toy Action (1995)", "rating": 5},
        30: {"title": "Space Quest (2001)", "rating": 3},
    }
    assert remaining == expected_alice
    assert _load_saved_ratings("alice", "alice-secret-password") == expected_alice

    bob_ratings = _load_saved_ratings("bob", "bob-secret-password")
    assert 20 in bob_ratings
    assert bob_ratings[20]["rating"] == 5


def test_delete_rating_down_to_zero_and_edge_cases(tmp_path, monkeypatch):
    monkeypatch.setattr(onboarding_auth, "DATABASE_PATH", tmp_path / "onboarding.sqlite3")

    _seed_user_ratings(
        "alice",
        "alice-secret-password",
        ["Action"],
        {
            10: {"title": "Toy Action (1995)", "rating": 5},
            20: {"title": "Comedy Night (1998)", "rating": 4},
        },
    )

    assert onboarding_auth.delete_rating(10, username="alice") == {
        20: {"title": "Comedy Night (1998)", "rating": 4}
    }
    assert onboarding_auth.delete_rating(20, username="alice") == {}
    assert onboarding_auth.delete_rating(999, username="alice") == {}

    record = onboarding_auth.authenticate("alice", "alice-secret-password")
    assert record is not None
    assert record["ratings_json"] == "{}"

    with pytest.raises(LookupError, match="unknown"):
        onboarding_auth.delete_rating(10, username="unknown")


def test_delete_saved_rating_db_error_preserves_session_state(monkeypatch):
    initial_ratings = {10: {"title": "Movie 10", "rating": 5}}
    fake_state = {onboarding_auth.RATINGS_KEY: dict(initial_ratings)}
    errors: list[str] = []

    monkeypatch.setattr(app_main.st, "session_state", fake_state)
    monkeypatch.setattr(app_main.st, "error", errors.append)

    def _raise_db_error(_movie_id: int) -> dict[int, dict]:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(app_main, "delete_rating", _raise_db_error)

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


def test_render_my_ratings_ui_delete_flow_and_under_min_handling(tmp_path, monkeypatch):
    monkeypatch.setattr(onboarding_auth, "DATABASE_PATH", tmp_path / "onboarding.sqlite3")

    initial_ratings = {
        10: {"title": "Toy Action (1995)", "rating": 5},
        20: {"title": "Comedy Night (1998)", "rating": 4, "predicted_rating": 4.15},
        30: {"title": "Space Quest (2001)", "rating": 3},
    }
    _seed_user_ratings("alice", "alice-secret-password", ["Action", "Comedy"], initial_ratings)

    at = AppTest.from_function(_run_my_ratings_page)
    at.session_state[onboarding_auth.AUTH_KEY] = "alice"
    at.session_state[onboarding_auth.GENRES_KEY] = ["Action", "Comedy"]
    at.session_state[onboarding_auth.RATINGS_KEY] = dict(initial_ratings)
    at.run()

    assert not at.exception
    delete_20 = next(btn for btn in at.button if btn.key == "onboarding_delete_rating:20")
    delete_20.click().run()

    assert not at.exception
    assert 20 not in at.session_state[onboarding_auth.RATINGS_KEY]
    assert set(at.session_state[onboarding_auth.RATINGS_KEY]) == {10, 30}
    assert set(_load_saved_ratings("alice", "alice-secret-password")) == {10, 30}
    assert any(
        "Rate 1 more movie in Onboarding to see recommendations." in msg.value for msg in at.info
    )

    next(btn for btn in at.button if btn.key == "onboarding_delete_rating:10").click().run()
    assert not at.exception
    assert set(at.session_state[onboarding_auth.RATINGS_KEY]) == {30}

    next(btn for btn in at.button if btn.key == "onboarding_delete_rating:30").click().run()
    assert not at.exception
    assert at.session_state[onboarding_auth.RATINGS_KEY] == {}
    record = onboarding_auth.authenticate("alice", "alice-secret-password")
    assert record is not None
    assert record["ratings_json"] == "{}"
    assert any("Your saved ratings will appear here." in msg.value for msg in at.info)
