"""Write a ratings-only SQLite snapshot of the app database to stdout.

Runs inside the backend container on the Oracle VM (standard library only), e.g.:

    docker compose exec -T backend python - < src/data/app_ratings_snapshot.py > snapshot.sqlite3

The app database is opened read-only, and only the explicit ratings columns are copied
(user_id, movie_id, title, rating, updated_at) in a single statement, which SQLite reads
as one consistent snapshot. Accounts, password hashes, sessions, preferences and
watchlists never leave the VM. If the app has no database yet, an empty snapshot is written.
"""

from __future__ import annotations

import os
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path

DEFAULT_DB_PATH = "/app/user-data/onboarding.sqlite3"
COLUMNS = "user_id, movie_id, title, rating, updated_at"
SCHEMA = (
    "CREATE TABLE ratings (user_id INTEGER NOT NULL, movie_id INTEGER NOT NULL, "
    "title TEXT NOT NULL, rating INTEGER NOT NULL, updated_at TEXT NOT NULL, "
    "PRIMARY KEY (user_id, movie_id))"
)


def read_ratings(db_path: Path) -> list[tuple]:
    if not db_path.is_file():
        return []
    with closing(sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)) as source:
        return source.execute(
            f"SELECT {COLUMNS} FROM ratings ORDER BY user_id, movie_id"
        ).fetchall()


def snapshot(db_path: Path) -> bytes:
    rows = read_ratings(db_path)
    with tempfile.TemporaryDirectory() as directory:
        target_path = Path(directory) / "ratings.sqlite3"
        with closing(sqlite3.connect(target_path)) as target, target:
            target.execute(SCHEMA)
            target.executemany(f"INSERT INTO ratings ({COLUMNS}) VALUES (?, ?, ?, ?, ?)", rows)
        return target_path.read_bytes()


def main() -> None:
    db_path = Path(os.environ.get("USER_DB_PATH") or DEFAULT_DB_PATH)
    sys.stdout.buffer.write(snapshot(db_path))
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
