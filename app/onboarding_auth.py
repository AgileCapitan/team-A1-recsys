from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
from contextlib import contextmanager
from pathlib import Path

import streamlit as st

RATINGS_KEY = "onboarding_saved_ratings"
GENRES_KEY = "onboarding_genres"
AUTH_KEY = "auth_username"

ROOT = Path(__file__).resolve().parents[1]
DATABASE_PATH = Path(
    os.getenv("ONBOARDING_DB_PATH", str(ROOT / "artifacts" / "onboarding.sqlite3"))
)


@contextmanager
def open_database():
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    username TEXT PRIMARY KEY,
                    salt BLOB NOT NULL,
                    password_hash BLOB NOT NULL,
                    genres_json TEXT NOT NULL DEFAULT '[]',
                    ratings_json TEXT NOT NULL DEFAULT '{}'
                )
                """
            )
            yield connection
    finally:
        connection.close()


def password_hash(password: str, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 600_000)


def create_account(username: str, password: str) -> None:
    salt = secrets.token_bytes(16)
    digest = password_hash(password, salt)
    with open_database() as connection:
        connection.execute(
            "INSERT INTO users (username, salt, password_hash) VALUES (?, ?, ?)",
            (username, salt, digest),
        )


def authenticate(username: str, password: str) -> sqlite3.Row | None:
    with open_database() as connection:
        record = connection.execute(
            "SELECT * FROM users WHERE username = ?", (username,)
        ).fetchone()

    if record is None:
        return None
    if not hmac.compare_digest(password_hash(password, record["salt"]), record["password_hash"]):
        return None
    return record


def save_profile(genres: list[str], ratings: dict[int, dict]) -> None:
    with open_database() as connection:
        connection.execute(
            "UPDATE users SET genres_json = ?, ratings_json = ? WHERE username = ?",
            (json.dumps(genres), json.dumps(ratings), st.session_state[AUTH_KEY]),
        )


def delete_rating(movie_id: int, username: str | None = None) -> dict[int, dict]:
    """Delete a single saved rating for the active user and return the remaining ratings."""
    active_user = username if username is not None else st.session_state[AUTH_KEY]
    with open_database() as connection:
        record = connection.execute(
            "SELECT ratings_json FROM users WHERE username = ?",
            (active_user,),
        ).fetchone()
        if record is None:
            raise LookupError(f"User {active_user!r} not found.")

        ratings = {
            int(saved_id): entry for saved_id, entry in json.loads(record["ratings_json"]).items()
        }
        ratings.pop(int(movie_id), None)
        connection.execute(
            "UPDATE users SET ratings_json = ? WHERE username = ?",
            (json.dumps(ratings), active_user),
        )
    return ratings


def clear_onboarding_state() -> None:
    for key in list(st.session_state):
        if key.startswith("onboarding_"):
            del st.session_state[key]


def sign_in(username: str, genres: list[str], ratings: dict[int, dict]) -> None:
    clear_onboarding_state()
    st.session_state[AUTH_KEY] = username
    st.session_state[GENRES_KEY] = genres
    st.session_state[RATINGS_KEY] = ratings
    st.rerun()


def sign_out() -> None:
    clear_onboarding_state()
    st.session_state.pop(AUTH_KEY, None)


def render_auth_gate() -> bool:
    username = st.session_state.get(AUTH_KEY)
    if username:
        with st.sidebar:
            st.write(f"Signed in as {username}")
            st.button("Log out", on_click=sign_out)
        return True

    st.title("Movie Recommender")
    login_tab, register_tab = st.tabs(["Log in", "Create account"])

    with login_tab:
        with st.form("auth_login"):
            login_name = st.text_input("Username")
            login_password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Log in")

        if submitted:
            try:
                record = authenticate(login_name.strip().casefold(), login_password)
            except (OSError, sqlite3.Error):
                st.error("The account database is unavailable.")
            else:
                if record is None:
                    st.error("Invalid username or password.")
                else:
                    sign_in(
                        record["username"],
                        json.loads(record["genres_json"]),
                        {
                            int(movie_id): entry
                            for movie_id, entry in json.loads(record["ratings_json"]).items()
                        },
                    )

    with register_tab:
        with st.form("auth_register"):
            register_name = st.text_input("Choose a username")
            register_password = st.text_input("Choose a password", type="password")
            confirmation = st.text_input("Confirm password", type="password")
            submitted = st.form_submit_button("Create account")

        if submitted:
            username = register_name.strip().casefold()
            if not 2 <= len(username) <= 64:
                st.warning("Use a username between 2 and 64 characters.")
            elif len(register_password) < 12:
                st.warning("Use a password with at least 12 characters.")
            elif register_password != confirmation:
                st.warning("The passwords do not match.")
            else:
                try:
                    create_account(username, register_password)
                except sqlite3.IntegrityError:
                    st.error("That username is already in use.")
                except (OSError, sqlite3.Error):
                    st.error("The account database is unavailable.")
                else:
                    sign_in(username, [], {})

    return False
