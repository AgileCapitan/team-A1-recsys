from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import requests
import streamlit as st

from src.serving.new_user import NewUserRecommender

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts"
RATINGS_KEY = "onboarding_saved_ratings"
USERS_FILE = ARTIFACT_DIR / "users.json"
DB_FILE = ARTIFACT_DIR / "recommender.db"
API_BASE_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="Movie Recommender", layout="wide")


def _get_db_connection() -> sqlite3.Connection:
    DB_FILE.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            user_id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            genres_json TEXT NOT NULL DEFAULT '[]',
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS ratings (
            user_id INTEGER NOT NULL,
            movie_id INTEGER NOT NULL,
            rating INTEGER NOT NULL CHECK(rating BETWEEN 1 AND 5),
            timestamp TEXT NOT NULL,
            PRIMARY KEY (user_id, movie_id),
            FOREIGN KEY (user_id) REFERENCES users(user_id)
        )
        """
    )
    conn.commit()
    return conn


def _db_upsert_user(username: str, password_hash: str, genres: list[str] | None = None) -> int:
    now = datetime.now(UTC).isoformat()
    with _get_db_connection() as conn:
        row = conn.execute("SELECT user_id FROM users WHERE username = ?", (username,)).fetchone()
        if row:
            if genres is not None:
                conn.execute(
                    "UPDATE users SET genres_json = ? WHERE user_id = ?",
                    (json.dumps(genres), row["user_id"]),
                )
            return int(row["user_id"])
        cursor = conn.execute(
            "INSERT INTO users (username, password_hash, genres_json, created_at) VALUES (?, ?, ?, ?)",
            (username, password_hash, json.dumps(genres or []), now),
        )
        return int(cursor.lastrowid)


def _db_get_user_by_username(username: str) -> dict | None:
    with _get_db_connection() as conn:
        row = conn.execute(
            "SELECT user_id, username, password_hash, genres_json FROM users WHERE username = ?",
            (username,),
        ).fetchone()
        if not row:
            return None
        ratings_rows = conn.execute(
            "SELECT movie_id, rating, timestamp FROM ratings WHERE user_id = ? ORDER BY timestamp DESC",
            (row["user_id"],),
        ).fetchall()
        return {
            "user_id": int(row["user_id"]),
            "username": row["username"],
            "password": row["password_hash"],
            "genres": json.loads(row["genres_json"] or "[]"),
            "saved_ratings": {int(r["movie_id"]): int(r["rating"]) for r in ratings_rows},
            "rating_history": [
                {
                    "movie_id": int(r["movie_id"]),
                    "rating": int(r["rating"]),
                    "timestamp": r["timestamp"],
                }
                for r in ratings_rows
            ],
        }


def _db_upsert_rating(username: str, movie_id: int, rating: int) -> None:
    now = datetime.now(UTC).isoformat()
    with _get_db_connection() as conn:
        row = conn.execute("SELECT user_id FROM users WHERE username = ?", (username,)).fetchone()
        if not row:
            return
        conn.execute(
            """
            INSERT INTO ratings (user_id, movie_id, rating, timestamp)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(user_id, movie_id) DO UPDATE SET
                rating = excluded.rating,
                timestamp = excluded.timestamp
            """,
            (int(row["user_id"]), int(movie_id), int(rating), now),
        )


def _db_delete_rating(username: str, movie_id: int) -> None:
    with _get_db_connection() as conn:
        row = conn.execute("SELECT user_id FROM users WHERE username = ?", (username,)).fetchone()
        if not row:
            return
        conn.execute(
            "DELETE FROM ratings WHERE user_id = ? AND movie_id = ?",
            (int(row["user_id"]), int(movie_id)),
        )


def _notify_backend_rating(movie_id: int, rating: int, is_edit: bool = False) -> None:
    """Best-effort sync with FastAPI REST endpoints if backend is running."""
    token = st.session_state.get("auth_token", "")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        if is_edit:
            requests.put(
                f"{API_BASE_URL}/ratings/{movie_id}",
                json={"rating": rating},
                headers=headers,
                timeout=1,
            )
        else:
            requests.post(
                f"{API_BASE_URL}/ratings",
                json={"movie_id": movie_id, "rating": rating},
                headers=headers,
                timeout=1,
            )
    except requests.RequestException:
        pass


def _hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def _load_users() -> dict:
    if USERS_FILE.exists():
        return json.loads(USERS_FILE.read_text(encoding="utf-8"))
    return {}


def _save_users(users: dict) -> None:
    USERS_FILE.parent.mkdir(parents=True, exist_ok=True)
    USERS_FILE.write_text(json.dumps(users, indent=2), encoding="utf-8")


def _sync_current_user() -> None:
    """Persist the active user's genres and ratings whenever the page reruns."""
    username = st.session_state.get("auth_username")
    if not username:
        return
    users = _load_users()
    if username not in users:
        db_user = _db_get_user_by_username(username)
        if not db_user:
            return
        users[username] = {
            "password": db_user["password"],
            "genres": db_user["genres"],
            "saved_ratings": {},
        }

    raw_ratings = st.session_state.get(RATINGS_KEY, {})
    users[username]["saved_ratings"] = {str(k): v for k, v in raw_ratings.items()}
    if "onboarding_genres" in st.session_state:
        users[username]["genres"] = list(st.session_state["onboarding_genres"])
    _save_users(users)

    user_id = _db_upsert_user(
        username,
        users[username]["password"],
        users[username].get("genres", []),
    )
    st.session_state["auth_user_id"] = user_id
    for movie_id, rating in raw_ratings.items():
        _db_upsert_rating(username, int(movie_id), int(rating))


def render_auth_page() -> bool:
    """Render Login / Create Account screen before entering the recommender."""
    username = st.session_state.get("auth_username")
    if username:
        _sync_current_user()
        with st.sidebar:
            st.success(f"Signed in as **{username}**")
            if st.button("Log Out", use_container_width=True):
                reset_session()
                del st.session_state["auth_username"]
                st.session_state.pop("auth_user_id", None)
                st.rerun()
        return True

    st.title("Movie Recommender")
    st.write("Sign in or create an account to continue.")

    col_left, col_center, col_right = st.columns([1, 2, 1])
    with col_center:
        tab_login, tab_register = st.tabs(["Log In", "Create Account"])

        with tab_login:
            with st.form("user_login_form"):
                login_user = st.text_input("Username")
                login_pass = st.text_input("Password", type="password")
                login_submit = st.form_submit_button(
                    "Log In", type="primary", use_container_width=True
                )

            if login_submit:
                clean_login = login_user.strip()
                users = _load_users()
                record = users.get(clean_login) or _db_get_user_by_username(clean_login)
                if not record or record["password"] != _hash_password(login_pass):
                    st.error("Invalid username or password.")
                else:
                    user_id = _db_upsert_user(
                        clean_login, record["password"], record.get("genres", [])
                    )
                    db_record = _db_get_user_by_username(clean_login)
                    merged_ratings = {int(k): v for k, v in record.get("saved_ratings", {}).items()}
                    if db_record:
                        merged_ratings.update(db_record.get("saved_ratings", {}))
                    for mid, val in merged_ratings.items():
                        _db_upsert_rating(clean_login, int(mid), int(val))

                    st.session_state["auth_username"] = clean_login
                    st.session_state["auth_user_id"] = user_id
                    st.session_state[RATINGS_KEY] = merged_ratings
                    if record.get("genres"):
                        st.session_state["onboarding_genres"] = record["genres"]
                    st.rerun()

        with tab_register:
            with st.form("user_register_form"):
                new_user = st.text_input("Choose a Username")
                new_pass = st.text_input("Choose a Password", type="password")
                confirm_pass = st.text_input("Confirm Password", type="password")
                reg_submit = st.form_submit_button(
                    "Create Account", type="primary", use_container_width=True
                )

            if reg_submit:
                clean_user = new_user.strip()
                users = _load_users()
                existing_db = _db_get_user_by_username(clean_user)
                if len(clean_user) < 2:
                    st.warning("Username must be at least 2 characters.")
                elif len(new_pass) < 3:
                    st.warning("Password must be at least 3 characters.")
                elif new_pass != confirm_pass:
                    st.error("Passwords do not match.")
                elif clean_user in users or existing_db is not None:
                    st.error("Username already exists. Please log in.")
                else:
                    pw_hash = _hash_password(new_pass)
                    users[clean_user] = {
                        "password": pw_hash,
                        "genres": [],
                        "saved_ratings": {},
                    }
                    _save_users(users)
                    user_id = _db_upsert_user(clean_user, pw_hash, [])
                    st.session_state["auth_username"] = clean_user
                    st.session_state["auth_user_id"] = user_id
                    st.session_state[RATINGS_KEY] = {}
                    st.rerun()

    return False


@st.cache_resource
def load_recommender() -> NewUserRecommender:
    return NewUserRecommender(
        model_path=ARTIFACT_DIR / "movielens-v1.joblib",
        catalog_path=ARTIFACT_DIR / "movie-catalog.csv",
    )


def reset_session() -> None:
    for key in list(st.session_state):
        if key.startswith("onboarding_"):
            del st.session_state[key]


def render_movie(rank: int, movie: dict) -> None:
    poster = ARTIFACT_DIR / "posters" / f"{movie['movie_id']}.jpg"
    if poster.is_file():
        image_column, details = st.columns([1, 4])
        image_column.image(str(poster), width=110)
    else:
        details = st.container()

    with details:
        st.subheader(f"{rank}. {movie['title']}")
        metadata = list(movie["genres"])
        if movie["release_year"]:
            metadata.insert(0, str(movie["release_year"]))
        if metadata:
            st.caption(" · ".join(metadata))
        st.write(f"Predicted rating score · **{movie['score']:.2f} / 5.00**")


def _record_watched_rating(movie_id: int, rating: int, is_edit: bool = False) -> None:
    """Save a new or updated rating in session + SQLite DB and trigger recommendation refresh."""
    username = st.session_state.get("auth_username")
    current = dict(st.session_state.get(RATINGS_KEY, {}))
    current[int(movie_id)] = int(rating)
    st.session_state[RATINGS_KEY] = current

    if username:
        _db_upsert_rating(username, int(movie_id), int(rating))
        _sync_current_user()
    _notify_backend_rating(int(movie_id), int(rating), is_edit=is_edit)


def _compute_updated_recommendations(
    recommender: NewUserRecommender,
    genres: list[str],
    saved_ratings: dict[int, int],
    top_k: int,
) -> list[dict]:
    """Compute recommendations using latest ratings while excluding every watched movie."""
    selected_genres = set(genres)
    genre_matched = {
        mid: r
        for mid, r in saved_ratings.items()
        if mid in recommender.catalog
        and not selected_genres.isdisjoint(recommender.catalog[mid]["genres"])
    }
    # Keep up to the 10 most recent genre-matched ratings for NewUserRecommender's 3..10 window
    model_ratings = dict(list(genre_matched.items())[-10:])
    fetch_k = min(20, top_k + len(saved_ratings))
    raw_results = recommender.recommend(
        genres=genres,
        ratings=model_ratings,
        top_k=fetch_k,
    )
    filtered = [movie for movie in raw_results if movie["movie_id"] not in saved_ratings]
    return filtered[:top_k]


def render_my_ratings_page(recommender: NewUserRecommender, saved_ratings: dict[int, int]) -> None:
    """Page 4: View Past Ratings, Edit/Switch Rating, and Trigger Recommender Refresh."""
    st.header("My Ratings")
    st.caption(
        "View your rated movies, edit or switch any rating, and refresh your recommendations."
    )

    username = st.session_state.get("auth_username", "")
    db_info = _db_get_user_by_username(username) if username else None
    timestamps = (
        {item["movie_id"]: item["timestamp"] for item in db_info["rating_history"]}
        if db_info
        else {}
    )

    if not saved_ratings:
        st.info(
            "You haven't rated any movies yet. Go to **Recommendations** to rate movies you've seen."
        )
        return

    st.write(f"Total watched & rated movies: **{len(saved_ratings)}**")
    st.divider()

    for movie_id, current_rating in list(saved_ratings.items()):
        movie = recommender.catalog.get(movie_id)
        if not movie:
            continue

        col_title, col_select, col_save, col_remove = st.columns([4, 2, 1.5, 1.5])
        with col_title:
            meta = list(movie["genres"])
            if movie["release_year"]:
                meta.insert(0, str(movie["release_year"]))
            st.markdown(f"**{movie['title']}**")
            ts = timestamps.get(movie_id, "")
            ts_label = f" · Rated on {ts[:10]}" if ts else ""
            st.caption(f"{' · '.join(meta)}{ts_label}")

        with col_select:
            new_rating = st.selectbox(
                "Rating",
                options=[1, 2, 3, 4, 5],
                index=int(current_rating) - 1,
                key=f"edit_rating_select_{movie_id}",
                label_visibility="collapsed",
            )

        with col_save:
            if st.button("Update", key=f"update_rating_btn_{movie_id}", use_container_width=True):
                if int(new_rating) != int(current_rating):
                    _record_watched_rating(movie_id, int(new_rating), is_edit=True)
                    st.toast(f"Updated '{movie['title']}' to {new_rating}/5")
                    st.rerun()

        with col_remove:
            if st.button("Remove", key=f"delete_rating_btn_{movie_id}", use_container_width=True):
                updated = dict(st.session_state.get(RATINGS_KEY, {}))
                updated.pop(movie_id, None)
                st.session_state[RATINGS_KEY] = updated
                if username:
                    _db_delete_rating(username, movie_id)
                    _sync_current_user()
                st.rerun()

        st.divider()


def main() -> None:
    st.title("Movie Recommender")
    st.write("Choose genres you enjoy and rate movies you’ve seen.")

    try:
        recommender = load_recommender()
    except FileNotFoundError:
        st.error("Place movielens-v1.joblib and movie-catalog.csv in the artifacts directory.")
        return
    except (OSError, ValueError) as error:
        st.error(f"Could not load the recommender. {error}")
        return

    saved_ratings = st.session_state.setdefault(RATINGS_KEY, {})

    with st.sidebar:
        st.markdown("---")
        active_page = st.radio(
            "Navigation",
            options=["Recommendations", f"My Ratings ({len(saved_ratings)})"],
            key="nav_page_selector",
        )

    if active_page.startswith("My Ratings"):
        render_my_ratings_page(recommender, saved_ratings)
        return

    st.info(
        "**Disclaimer:** Predicted ratings are personalized estimates based on your taste profile. "
        "If you have already watched a recommended movie, rate it below (1–5) — it will be saved "
        "to your history, removed from your recommendations, and used to update future picks."
    )

    st.button("Start over", on_click=reset_session)

    genres = st.multiselect(
        "Choose your favorite genres",
        options=recommender.genres,
        key="onboarding_genres",
    )
    st.caption(f"Movies rated this session · {len(saved_ratings)}")

    if saved_ratings:
        with st.expander("Your ratings"):
            for movie_id, rating in saved_ratings.items():
                title = recommender.catalog[movie_id]["title"]
                st.write(f"{title} · {rating}/5")

    if not genres:
        return

    options = [
        movie_id
        for movie_id in recommender.rating_options(genres, per_genre=len(recommender.catalog))
        if movie_id not in saved_ratings
    ]

    if options:
        batch_key = f"{len(saved_ratings)}:" + "|".join(sorted(genres))
        movie_ids = st.multiselect(
            "Choose up to 10 movies to rate",
            options=options,
            format_func=lambda movie_id: recommender.catalog[movie_id]["title"],
            max_selections=10,
            key=f"onboarding_movies:{batch_key}",
        )

        if movie_ids:
            with st.form(f"onboarding_form:{batch_key}"):
                st.caption("1 means you disliked it. 5 means you loved it.")
                new_ratings = {}

                for movie_id in movie_ids:
                    rating = st.selectbox(
                        recommender.catalog[movie_id]["title"],
                        options=[1, 2, 3, 4, 5],
                        index=None,
                        placeholder="Choose a rating",
                        key=f"onboarding_rating:{batch_key}:{movie_id}",
                    )
                    if rating is not None:
                        new_ratings[movie_id] = rating

                submitted = st.form_submit_button("Save ratings", type="primary")

            if submitted:
                if len(new_ratings) != len(movie_ids):
                    st.warning("Give each selected movie a rating from 1 to 5.")
                else:
                    st.session_state[RATINGS_KEY] = {**saved_ratings, **new_ratings}
                    _sync_current_user()
                    st.rerun()
    else:
        st.info("You’ve rated every available movie in these genres.")

    if len(saved_ratings) < 3:
        remaining = 3 - len(saved_ratings)
        label = "movie" if remaining == 1 else "movies"
        st.info(f"Rate {remaining} more {label} to unlock recommendations.")
        return

    top_k = st.slider(
        "Number of recommendations",
        min_value=1,
        max_value=20,
        value=5,
        key="onboarding_top_k",
    )

    try:
        results = _compute_updated_recommendations(
            recommender=recommender,
            genres=genres,
            saved_ratings=saved_ratings,
            top_k=top_k,
        )
    except ValueError as error:
        st.warning(str(error))
        return

    if not results:
        st.info("No unrated movies match your selected genres.")
        return

    st.header("Recommended for you")
    st.caption(f"Model · {recommender.model_version}")
    for rank, movie in enumerate(results, start=1):
        col_card, col_rate = st.columns([3.5, 1.5])
        with col_card:
            render_movie(rank, movie)
        with col_rate:
            st.markdown("**Already watched this?**")
            rec_rating = st.selectbox(
                "Rate this movie (1–5)",
                options=[1, 2, 3, 4, 5],
                index=None,
                placeholder="Select rating",
                key=f"rec_rate_select_{movie['movie_id']}",
            )
            if st.button(
                "Rate & Remove",
                key=f"rec_rate_submit_{movie['movie_id']}",
                type="secondary",
                use_container_width=True,
            ):
                if rec_rating is None:
                    st.warning("Pick 1–5 first.")
                else:
                    _record_watched_rating(movie["movie_id"], int(rec_rating), is_edit=False)
                    st.toast(
                        f"Rated '{movie['title']}' ({rec_rating}/5) & updated recommendations!"
                    )
                    st.rerun()
        st.divider()


if __name__ == "__main__":
    if render_auth_page():
        main()
