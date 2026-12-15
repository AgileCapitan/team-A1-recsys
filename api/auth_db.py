from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import secrets
import sqlite3
import threading
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from src.serving.watch_providers import DEFAULT_REGION, normalize_region

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_USER_DB_PATH = ROOT / "artifacts" / "onboarding.sqlite3"
TOKEN_TTL_DAYS = 30
PBKDF2_ITERATIONS = 600_000


class UserAlreadyExistsError(ValueError):
    """Raised when registering a username that is already taken."""


class InvalidCredentialsError(ValueError):
    """Raised when login credentials are invalid."""


class RatingNotFoundError(LookupError):
    """Raised when updating a rating that does not exist for the user."""


def resolve_database_path(db_path: str | Path | None = None) -> Path:
    if db_path is not None:
        return Path(db_path)
    configured = os.getenv("USER_DB_PATH") or os.getenv("ONBOARDING_DB_PATH")
    if configured:
        return Path(configured)
    return DEFAULT_USER_DB_PATH


def normalize_username(username: str) -> str:
    return username.strip().casefold()


def validate_username(username: str) -> str:
    normalized = normalize_username(username)
    if not 2 <= len(normalized) <= 64:
        raise ValueError("Use a username between 2 and 64 characters.")
    return normalized


def validate_password(password: str) -> str:
    if len(password) < 12:
        raise ValueError("Use a password with at least 12 characters.")
    return password


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _iso_utc(dt: datetime) -> str:
    return dt.astimezone(UTC).replace(microsecond=0).isoformat()


def _password_hash(password: str, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _dedupe_genres(genres: list[str]) -> list[str]:
    seen: set[str] = set()
    cleaned: list[str] = []
    for genre in genres:
        value = str(genre).strip()
        if value and value not in seen:
            seen.add(value)
            cleaned.append(value)
    return cleaned


class UserStore:
    """SQLite-backed store for users, bearer sessions, preferences, and movie ratings."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = resolve_database_path(db_path)
        self._schema_ready = False
        self._schema_lock = threading.Lock()

    @contextmanager
    def _open_raw_connection(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.db_path, timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    @contextmanager
    def _connect(self):
        if not self._schema_ready:
            self.ensure_schema()
        with self._open_raw_connection() as connection:
            yield connection

    def _create_tables(self, connection: sqlite3.Connection) -> None:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                salt BLOB NOT NULL,
                password_hash BLOB NOT NULL,
                genres_json TEXT NOT NULL DEFAULT '[]',
                streaming_region TEXT NOT NULL DEFAULT 'DE',
                streaming_providers_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS ratings (
                user_id INTEGER NOT NULL,
                movie_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                rating INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
                predicted_rating REAL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (user_id, movie_id),
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS watchlist (
                user_id INTEGER NOT NULL,
                movie_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                added_at TEXT NOT NULL,
                PRIMARY KEY (user_id, movie_id),
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_watchlist_user_added
            ON watchlist (user_id, added_at DESC, movie_id ASC)
            """
        )

    def ensure_schema(self) -> None:
        with self._schema_lock:
            if self._schema_ready:
                return
            with self._open_raw_connection() as connection:
                connection.execute("PRAGMA journal_mode = WAL")
                columns = {
                    row["name"] for row in connection.execute("PRAGMA table_info(users)").fetchall()
                }
                if columns and "id" not in columns:
                    self._migrate_legacy_users_table(connection)
                else:
                    self._create_tables(connection)
                    updated_columns = {
                        row["name"]
                        for row in connection.execute("PRAGMA table_info(users)").fetchall()
                    }
                    if "streaming_region" not in updated_columns:
                        connection.execute(
                            "ALTER TABLE users ADD COLUMN streaming_region TEXT NOT NULL DEFAULT 'DE'"
                        )
                    if "streaming_providers_json" not in updated_columns:
                        connection.execute(
                            "ALTER TABLE users ADD COLUMN streaming_providers_json TEXT NOT NULL DEFAULT '[]'"
                        )
            self._schema_ready = True

    def _migrate_legacy_users_table(self, connection: sqlite3.Connection) -> None:
        """Migrate legacy Streamlit users(username, salt, password_hash, genres_json, ratings_json)."""
        now = _iso_utc(_utc_now())
        connection.execute("ALTER TABLE users RENAME TO users_legacy")
        self._create_tables(connection)

        legacy_rows = connection.execute(
            "SELECT username, salt, password_hash, genres_json, ratings_json FROM users_legacy"
        ).fetchall()
        for row in legacy_rows:
            username = normalize_username(row["username"])
            try:
                raw_genres = json.loads(row["genres_json"] or "[]")
            except (TypeError, ValueError):
                raw_genres = []
            genres = _dedupe_genres(raw_genres if isinstance(raw_genres, list) else [])

            cursor = connection.execute(
                """
                INSERT INTO users (username, salt, password_hash, genres_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (username, row["salt"], row["password_hash"], json.dumps(genres), now),
            )
            user_id = int(cursor.lastrowid)

            try:
                raw_ratings = json.loads(row["ratings_json"] or "{}")
            except (TypeError, ValueError):
                raw_ratings = {}
            if not isinstance(raw_ratings, dict):
                continue

            for movie_id_raw, entry in raw_ratings.items():
                if not isinstance(entry, dict):
                    continue
                try:
                    movie_id = int(movie_id_raw)
                    rating = int(entry["rating"])
                except (KeyError, TypeError, ValueError):
                    continue
                if movie_id <= 0 or not 1 <= rating <= 5:
                    continue
                title = str(entry.get("title") or f"Movie {movie_id}")
                predicted = entry.get("predicted_rating")
                predicted_val: float | None = None
                if predicted is not None:
                    try:
                        parsed_predicted = float(predicted)
                        if math.isfinite(parsed_predicted):
                            predicted_val = parsed_predicted
                    except (TypeError, ValueError):
                        predicted_val = None
                connection.execute(
                    """
                    INSERT OR REPLACE INTO ratings (
                        user_id, movie_id, title, rating, predicted_rating, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (user_id, movie_id, title, rating, predicted_val, now),
                )

        connection.execute("DROP TABLE users_legacy")

    def _issue_session(self, connection: sqlite3.Connection, user_id: int) -> str:
        now = _utc_now()
        token = secrets.token_urlsafe(32)
        connection.execute(
            """
            INSERT INTO sessions (token_hash, user_id, created_at, expires_at)
            VALUES (?, ?, ?, ?)
            """,
            (
                _token_hash(token),
                user_id,
                _iso_utc(now),
                _iso_utc(now + timedelta(days=TOKEN_TTL_DAYS)),
            ),
        )
        return token

    def _load_ratings(self, connection: sqlite3.Connection, user_id: int) -> list[dict[str, Any]]:
        rows = connection.execute(
            """
            SELECT movie_id, title, rating, predicted_rating, updated_at
            FROM ratings
            WHERE user_id = ?
            ORDER BY LOWER(title), movie_id
            """,
            (user_id,),
        ).fetchall()
        return [
            {
                "movie_id": int(row["movie_id"]),
                "title": str(row["title"]),
                "rating": int(row["rating"]),
                "predicted_rating": (
                    float(row["predicted_rating"]) if row["predicted_rating"] is not None else None
                ),
                "updated_at": str(row["updated_at"]),
            }
            for row in rows
        ]

    def _load_profile(
        self, connection: sqlite3.Connection, user_row: sqlite3.Row
    ) -> dict[str, Any]:
        user_id = int(user_row["id"])
        genres = json.loads(user_row["genres_json"] or "[]")
        keys = set(user_row.keys())
        raw_region = user_row["streaming_region"] if "streaming_region" in keys else DEFAULT_REGION
        try:
            streaming_region = normalize_region(raw_region)
        except ValueError:
            streaming_region = DEFAULT_REGION
        raw_providers = (
            user_row["streaming_providers_json"] if "streaming_providers_json" in keys else "[]"
        )
        try:
            streaming_providers = _dedupe_genres(json.loads(raw_providers or "[]"))
        except (TypeError, ValueError):
            streaming_providers = []
        return {
            "id": user_id,
            "username": str(user_row["username"]),
            "genres": list(genres),
            "streaming_region": streaming_region,
            "streaming_providers": streaming_providers,
            "ratings": self._load_ratings(connection, user_id),
            "watchlist": self._load_watchlist(connection, user_id),
        }

    def _load_watchlist(self, connection: sqlite3.Connection, user_id: int) -> list[dict[str, Any]]:
        rows = connection.execute(
            """
            SELECT movie_id, title, added_at
            FROM watchlist
            WHERE user_id = ?
            ORDER BY added_at DESC, movie_id ASC
            """,
            (user_id,),
        ).fetchall()
        return [
            {
                "movie_id": int(row["movie_id"]),
                "title": str(row["title"]),
                "added_at": str(row["added_at"]),
            }
            for row in rows
        ]

    def register_user(self, username: str, password: str) -> tuple[str, dict[str, Any]]:
        normalized = validate_username(username)
        validate_password(password)
        salt = secrets.token_bytes(16)
        digest = _password_hash(password, salt)
        now = _iso_utc(_utc_now())

        with self._connect() as connection:
            try:
                cursor = connection.execute(
                    """
                    INSERT INTO users (username, salt, password_hash, genres_json, created_at)
                    VALUES (?, ?, ?, '[]', ?)
                    """,
                    (normalized, salt, digest, now),
                )
            except sqlite3.IntegrityError as exc:
                raise UserAlreadyExistsError("That username is already in use.") from exc

            user_id = int(cursor.lastrowid)
            token = self._issue_session(connection, user_id)
            profile = {
                "id": user_id,
                "username": normalized,
                "genres": [],
                "streaming_region": DEFAULT_REGION,
                "streaming_providers": [],
                "ratings": [],
                "watchlist": [],
            }
        return token, profile

    def login_user(self, username: str, password: str) -> tuple[str, dict[str, Any]]:
        normalized = normalize_username(username)
        with self._connect() as connection:
            record = connection.execute(
                """
                SELECT
                    id,
                    username,
                    salt,
                    password_hash,
                    genres_json,
                    streaming_region,
                    streaming_providers_json
                FROM users
                WHERE username = ?
                """,
                (normalized,),
            ).fetchone()
            if record is None or not hmac.compare_digest(
                _password_hash(password, record["salt"]), record["password_hash"]
            ):
                raise InvalidCredentialsError("Invalid username or password.")

            token = self._issue_session(connection, int(record["id"]))
            profile = self._load_profile(connection, record)
        return token, profile

    def authenticate_token(self, token: str) -> dict[str, Any] | None:
        if not token:
            return None
        digest = _token_hash(token)
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT
                    s.token_hash,
                    s.expires_at,
                    u.id,
                    u.username,
                    u.genres_json,
                    u.streaming_region,
                    u.streaming_providers_json
                FROM sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token_hash = ?
                """,
                (digest,),
            ).fetchone()
            if row is None:
                return None

            expires_at = datetime.fromisoformat(row["expires_at"])
            if expires_at <= _utc_now():
                connection.execute("DELETE FROM sessions WHERE token_hash = ?", (digest,))
                return None

            return self._load_profile(connection, row)

    def revoke_token(self, token: str) -> None:
        if not token:
            return
        with self._connect() as connection:
            connection.execute("DELETE FROM sessions WHERE token_hash = ?", (_token_hash(token),))

    def update_genres(self, user_id: int, genres: list[str]) -> list[str]:
        cleaned = _dedupe_genres(genres)
        with self._connect() as connection:
            connection.execute(
                "UPDATE users SET genres_json = ? WHERE id = ?",
                (json.dumps(cleaned), int(user_id)),
            )
        return cleaned

    def update_streaming_preferences(
        self, user_id: int, region: str, providers: list[str]
    ) -> tuple[str, list[str]]:
        normalized_region = normalize_region(region)
        cleaned_providers: list[str] = []
        seen: set[str] = set()
        for item in providers:
            value = str(item).strip()
            if value and value.casefold() not in seen:
                seen.add(value.casefold())
                cleaned_providers.append(value)
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE users
                SET streaming_region = ?, streaming_providers_json = ?
                WHERE id = ?
                """,
                (normalized_region, json.dumps(cleaned_providers), int(user_id)),
            )
        return normalized_region, cleaned_providers

    def list_watchlist(self, user_id: int) -> list[dict[str, Any]]:
        with self._connect() as connection:
            return self._load_watchlist(connection, int(user_id))

    def add_to_watchlist(
        self,
        user_id: int,
        movie_id: int,
        title: str,
    ) -> tuple[dict[str, Any], bool]:
        if movie_id <= 0:
            raise ValueError("movie_id must be a positive integer.")

        clean_title = title.strip() or f"Movie {movie_id}"
        now = _utc_now().astimezone(UTC).isoformat()
        with self._connect() as connection:
            existing = connection.execute(
                """
                SELECT movie_id, title, added_at
                FROM watchlist
                WHERE user_id = ? AND movie_id = ?
                """,
                (int(user_id), int(movie_id)),
            ).fetchone()
            if existing is not None:
                return (
                    {
                        "movie_id": int(existing["movie_id"]),
                        "title": str(existing["title"]),
                        "added_at": str(existing["added_at"]),
                    },
                    False,
                )

            connection.execute(
                """
                INSERT INTO watchlist (user_id, movie_id, title, added_at)
                VALUES (?, ?, ?, ?)
                """,
                (int(user_id), int(movie_id), clean_title, now),
            )
        return (
            {
                "movie_id": int(movie_id),
                "title": clean_title,
                "added_at": now,
            },
            True,
        )

    def remove_from_watchlist(self, user_id: int, movie_id: int) -> bool:
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM watchlist WHERE user_id = ? AND movie_id = ?",
                (int(user_id), int(movie_id)),
            )
            return cursor.rowcount > 0

    def list_ratings(self, user_id: int) -> list[dict[str, Any]]:
        with self._connect() as connection:
            return self._load_ratings(connection, int(user_id))

    def get_rated_movie_ids(self, user_id: int) -> set[int]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT movie_id FROM ratings WHERE user_id = ?",
                (int(user_id),),
            ).fetchall()
        return {int(row["movie_id"]) for row in rows}

    def save_rating(
        self,
        user_id: int,
        movie_id: int,
        rating: int,
        title: str,
        predicted_rating: float | None = None,
    ) -> dict[str, Any]:
        if movie_id <= 0:
            raise ValueError("movie_id must be a positive integer.")
        if not 1 <= rating <= 5:
            raise ValueError("Each rating must be a whole number from 1 to 5.")

        now = _iso_utc(_utc_now())
        clean_title = title.strip() or f"Movie {movie_id}"
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO ratings (user_id, movie_id, title, rating, predicted_rating, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id, movie_id) DO UPDATE SET
                    rating = excluded.rating,
                    title = CASE
                        WHEN excluded.title != '' THEN excluded.title
                        ELSE ratings.title
                    END,
                    predicted_rating = COALESCE(excluded.predicted_rating, ratings.predicted_rating),
                    updated_at = excluded.updated_at
                """,
                (int(user_id), int(movie_id), clean_title, int(rating), predicted_rating, now),
            )
            connection.execute(
                "DELETE FROM watchlist WHERE user_id = ? AND movie_id = ?",
                (int(user_id), int(movie_id)),
            )
            row = connection.execute(
                """
                SELECT movie_id, title, rating, predicted_rating, updated_at
                FROM ratings
                WHERE user_id = ? AND movie_id = ?
                """,
                (int(user_id), int(movie_id)),
            ).fetchone()
        return {
            "movie_id": int(row["movie_id"]),
            "title": str(row["title"]),
            "rating": int(row["rating"]),
            "predicted_rating": (
                float(row["predicted_rating"]) if row["predicted_rating"] is not None else None
            ),
            "updated_at": str(row["updated_at"]),
        }

    def update_rating(
        self,
        user_id: int,
        movie_id: int,
        rating: int,
        title: str | None = None,
        predicted_rating: float | None = None,
    ) -> dict[str, Any]:
        if movie_id <= 0:
            raise ValueError("movie_id must be a positive integer.")
        if not 1 <= rating <= 5:
            raise ValueError("Each rating must be a whole number from 1 to 5.")

        now = _iso_utc(_utc_now())
        with self._connect() as connection:
            existing = connection.execute(
                """
                SELECT title, predicted_rating
                FROM ratings
                WHERE user_id = ? AND movie_id = ?
                """,
                (int(user_id), int(movie_id)),
            ).fetchone()
            if existing is None:
                raise RatingNotFoundError(f"Rating for movie {movie_id} not found.")

            next_title = (title.strip() if title else "") or str(existing["title"])
            next_predicted = (
                predicted_rating if predicted_rating is not None else existing["predicted_rating"]
            )
            connection.execute(
                """
                UPDATE ratings
                SET rating = ?, title = ?, predicted_rating = ?, updated_at = ?
                WHERE user_id = ? AND movie_id = ?
                """,
                (int(rating), next_title, next_predicted, now, int(user_id), int(movie_id)),
            )
            connection.execute(
                "DELETE FROM watchlist WHERE user_id = ? AND movie_id = ?",
                (int(user_id), int(movie_id)),
            )
        return {
            "movie_id": int(movie_id),
            "title": next_title,
            "rating": int(rating),
            "predicted_rating": float(next_predicted) if next_predicted is not None else None,
            "updated_at": now,
        }

    def delete_rating(self, user_id: int, movie_id: int) -> list[dict[str, Any]]:
        with self._connect() as connection:
            connection.execute(
                "DELETE FROM ratings WHERE user_id = ? AND movie_id = ?",
                (int(user_id), int(movie_id)),
            )
            return self._load_ratings(connection, int(user_id))
