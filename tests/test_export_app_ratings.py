import json
import sqlite3
from contextlib import closing

import pandas as pd
import pytest

from src.data import app_ratings_snapshot, fetch_dataset
from src.data import export_app_ratings as exporter
from src.data.cleaner import clean_dataset
from src.data.prepare_movielens import ValidationError, prepare, publish, read_csv_bytes
from src.data.storage import sha256_hex
from tests.test_prepare_movielens import BUCKET, KEYS, RATINGS, sources

ROOT = "processed/movielens-1m/"
TMDB_MOVIE = 1_000_550  # tmdb_id 550
UNLISTED_TMDB_MOVIE = 1_000_777
ALICE, BOB = 1, 2  # app user IDs, which overlap MovieLens user IDs on purpose


def create_app_db(path, ratings):
    """Same tables as api/auth_db.py: account data must never reach the export."""
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.executescript(
            """
            CREATE TABLE users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                salt BLOB NOT NULL,
                password_hash BLOB NOT NULL,
                genres_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL
            );
            CREATE TABLE ratings (
                user_id INTEGER NOT NULL,
                movie_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                rating INTEGER NOT NULL,
                predicted_rating REAL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (user_id, movie_id)
            );
            """
        )
        connection.executemany(
            "INSERT INTO users (id, username, salt, password_hash, created_at) "
            "VALUES (?, ?, ?, ?, '2026-12-01T00:00:00+00:00')",
            [
                (ALICE, "alice_secret_name", b"salt", b"hash-alice"),
                (BOB, "bob_secret_name", b"salt", b"hash-bob"),
            ],
        )
        set_ratings(connection, ratings)


def set_ratings(connection, ratings):
    connection.execute("DELETE FROM ratings")
    connection.executemany(
        "INSERT INTO ratings VALUES (?, ?, ?, ?, 3.5, ?)",
        [
            (user, movie, f"app title {movie}", rating, "2026-12-01T10:00:00+00:00")
            for user, movie, rating in ratings
        ],
    )


def update_db(path, ratings):
    with closing(sqlite3.connect(path)) as connection, connection:
        set_ratings(connection, ratings)


@pytest.fixture
def bucket(s3, tmp_path):
    """Raw MovieLens files, a published MovieLens-only v1 and a TMDB additions sidecar."""
    for table, key in KEYS.items():
        s3.put_object(Bucket=BUCKET, Key=key, Body=sources()[table])
    prepare(sources(), KEYS, tmp_path / "v1", f"{ROOT}v1/", BUCKET, version="test")
    publish(s3, BUCKET, tmp_path / "v1", f"{ROOT}v1/")
    additions = {
        "schema_version": 1,
        "movies": [
            {
                "tmdb_id": 550,
                "movie_id": TMDB_MOVIE,
                "title": "Fight Club (1999)",
                "genres": ["Drama", "Thriller"],
                "release_year": 1999,
            }
        ],
    }
    s3.put_object(
        Bucket=BUCKET, Key="catalog/tmdb-additions/v1.json", Body=json.dumps(additions).encode()
    )
    return s3


def run(s3, db, tmp_path, publish=True):
    return exporter.export(s3, BUCKET, db, tmp_path / "out", publish=publish, version="test")


def published_ratings(s3, version):
    data = s3.objects[(BUCKET, f"{ROOT}{version}/ratings.csv")]
    return read_csv_bytes(data)


def test_saved_rating_is_published_with_a_pseudonymous_id(bucket, tmp_path):
    db = tmp_path / "app.sqlite3"
    create_app_db(db, [(ALICE, 1, 4), (BOB, 3, 5)])

    result = run(bucket, db, tmp_path)

    assert result["status"] == "published"
    assert result["ratings_uri"] == f"s3://{BUCKET}/{ROOT}v2/ratings.csv"
    ratings = published_ratings(bucket, "v2")
    app_rows = ratings[ratings["user_id"] >= exporter.APP_USER_ID_OFFSET]
    assert app_rows[["user_id", "movie_id", "rating"]].values.tolist() == [
        [10_000_001, 1, 4],
        [10_000_002, 3, 5],
    ]
    assert app_rows["title"].tolist() == [
        "Toy Story (1995)",
        "Dr. Strangelove or: How I Learned to Stop Worrying and Love the Bomb (1963)",
    ]
    assert app_rows["timestamp"].tolist() == [1796119200, 1796119200]  # 2026-12-01T10:00Z
    # MovieLens rows are untouched and IDs never collide with app users.
    assert len(ratings) == len(RATINGS) + 2
    assert ratings.loc[ratings["user_id"] == ALICE, "movie_id"].tolist() == [1, 2]


def test_account_fields_never_leave_the_database(bucket, tmp_path):
    db = tmp_path / "app.sqlite3"
    create_app_db(db, [(ALICE, 1, 4)])
    run(bucket, db, tmp_path)

    published = b"".join(
        data for (_, key), data in bucket.objects.items() if key.startswith(f"{ROOT}v2/")
    )
    for secret in (b"alice_secret_name", b"hash-alice", b"app title"):
        assert secret not in published


def test_tmdb_movies_rated_in_the_app_join_the_catalog(bucket, tmp_path):
    db = tmp_path / "app.sqlite3"
    create_app_db(db, [(ALICE, TMDB_MOVIE, 5), (BOB, UNLISTED_TMDB_MOVIE, 2)])

    result = run(bucket, db, tmp_path)

    movies = read_csv_bytes(bucket.objects[(BUCKET, f"{ROOT}v2/movies.csv")])
    tail = movies.tail(2)[["movie_id", "title", "genres"]].values.tolist()
    assert tail == [
        [TMDB_MOVIE, "Fight Club (1999)", "Drama|Thriller"],
        [UNLISTED_TMDB_MOVIE, f"app title {UNLISTED_TMDB_MOVIE}", exporter.NO_GENRES],
    ]
    assert result["tmdb_movies_rated"] == 2
    assert result["tmdb_movies_without_metadata"] == 1


def test_edit_deletion_and_unchanged_rerun(bucket, tmp_path):
    db = tmp_path / "app.sqlite3"
    create_app_db(db, [(ALICE, 1, 4), (BOB, 3, 5)])
    assert run(bucket, db, tmp_path)["status"] == "published"  # v2

    unchanged = run(bucket, db, tmp_path)
    assert unchanged == {**unchanged, "status": "unchanged", "latest_version": "v2"}

    update_db(db, [(ALICE, 1, 2), (BOB, 3, 5)])  # edit
    assert run(bucket, db, tmp_path)["status"] == "published"  # v3
    edited = published_ratings(bucket, "v3")
    assert edited.loc[edited["user_id"] == 10_000_001, "rating"].tolist() == [2]

    update_db(db, [(ALICE, 1, 2)])  # deletion
    assert run(bucket, db, tmp_path)["status"] == "published"  # v4
    deleted = published_ratings(bucket, "v4")
    assert 10_000_002 not in set(deleted["user_id"])
    # Rebuilt from MovieLens + the current snapshot: earlier app rows are not reused.
    assert len(deleted) == len(RATINGS) + 1


def test_no_app_ratings_reproduces_the_published_movielens_release(bucket, tmp_path):
    db = tmp_path / "app.sqlite3"
    create_app_db(db, [])

    result = run(bucket, db, tmp_path)

    assert result["status"] == "unchanged"
    assert (BUCKET, f"{ROOT}v2/manifest.json") not in bucket.objects


def test_manifest_records_sources_outputs_and_is_uploaded_last(bucket, tmp_path):
    db = tmp_path / "app.sqlite3"
    create_app_db(db, [(ALICE, 1, 4)])

    result = run(bucket, db, tmp_path)

    manifest_key = f"{ROOT}v2/manifest.json"
    assert bucket.put_order[-1] == manifest_key
    manifest = json.loads(bucket.objects[(BUCKET, manifest_key)])
    source_keys = [source["key"] for source in manifest["sources"]]
    assert source_keys == [
        *KEYS.values(),
        exporter.APP_SNAPSHOT_KEY,
        "catalog/tmdb-additions/v1.json",
    ]
    assert manifest["app_ratings"]["app_ratings"] == 1
    ratings_entry = manifest["outputs"][0]
    assert ratings_entry["sha256"] == sha256_hex(bucket.objects[(BUCKET, f"{ROOT}v2/ratings.csv")])
    assert result["manifest_sha256"] == sha256_hex(bucket.objects[(BUCKET, manifest_key)])


def test_invalid_app_data_publishes_nothing(bucket, tmp_path):
    db = tmp_path / "app.sqlite3"
    create_app_db(db, [(ALICE, 999, 4)])  # not MovieLens, not TMDB
    before = dict(bucket.objects)

    with pytest.raises(ValidationError, match="unknown MovieLens movie"):
        run(bucket, db, tmp_path)
    assert bucket.objects == before


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [("rating", 6, "between 1 and 5"), ("updated_at", "not a date", "ISO-8601")],
)
def test_rejects_invalid_app_rows(column, value, message):
    app = pd.DataFrame(
        [{"app_user_id": 1, "movie_id": 1, "title": "x", "rating": 4, "updated_at": "2026-12-01"}]
    )
    app[column] = value
    with pytest.raises(ValidationError, match=message):
        exporter.pseudonymize(app)


def test_incomplete_version_is_skipped_and_previous_release_preserved(bucket, tmp_path):
    bucket.put_object(Bucket=BUCKET, Key=f"{ROOT}v2/ratings.csv", Body=b"partial upload")
    db = tmp_path / "app.sqlite3"
    create_app_db(db, [(ALICE, 1, 4)])

    result = run(bucket, db, tmp_path)

    assert result["ratings_uri"] == f"s3://{BUCKET}/{ROOT}v3/ratings.csv"
    assert fetch_dataset.latest_prefix(bucket, BUCKET) == f"{ROOT}v3/"


def test_dry_run_writes_locally_and_publishes_nothing(bucket, tmp_path):
    db = tmp_path / "app.sqlite3"
    create_app_db(db, [(ALICE, 1, 4)])
    before = dict(bucket.objects)

    result = run(bucket, db, tmp_path, publish=False)

    assert result["status"] == "dry_run"
    assert result["next_prefix"] == f"{ROOT}v2/"
    assert bucket.objects == before
    assert (tmp_path / "out" / "manifest.json").is_file()


def test_database_is_opened_read_only(bucket, tmp_path):
    db = tmp_path / "app.sqlite3"
    create_app_db(db, [(ALICE, 1, 4)])
    before = sha256_hex(db.read_bytes())

    run(bucket, db, tmp_path)

    assert sha256_hex(db.read_bytes()) == before


def test_new_release_works_with_trainer_and_data_pipeline(bucket, tmp_path):
    db = tmp_path / "app.sqlite3"
    create_app_db(db, [(ALICE, TMDB_MOVIE, 5)])
    run(bucket, db, tmp_path)

    ratings = pd.read_csv(
        tmp_path / "out" / "ratings.csv", usecols=["user_id", "movie_id", "rating", "title"]
    )
    assert ratings["title"].notna().all()

    output, info = tmp_path / "raw" / "ratings.csv", tmp_path / "raw" / "source.json"
    assert fetch_dataset.fetch(bucket, BUCKET, output, info)["version"] == "v2"
    report = clean_dataset(output, tmp_path / "clean.csv", tmp_path / "report.json")
    assert report["rows_written"] == len(RATINGS) + 1


def test_vm_snapshot_contains_only_the_ratings_table(tmp_path):
    db = tmp_path / "app.sqlite3"
    create_app_db(db, [(ALICE, 1, 4), (BOB, TMDB_MOVIE, 5)])

    data = app_ratings_snapshot.snapshot(db)
    snapshot = tmp_path / "snapshot.sqlite3"
    snapshot.write_bytes(data)

    with closing(sqlite3.connect(snapshot)) as connection:
        tables = [row[0] for row in connection.execute("SELECT name FROM sqlite_master")]
        rows = connection.execute("SELECT user_id, movie_id, rating FROM ratings").fetchall()
    assert [table for table in tables if not table.startswith("sqlite_")] == ["ratings"]
    assert rows == [(ALICE, 1, 4), (BOB, TMDB_MOVIE, 5)]
    for secret in (b"alice_secret_name", b"hash-alice", b"predicted"):
        assert secret not in data


def test_vm_snapshot_of_missing_database_is_empty(tmp_path):
    snapshot = tmp_path / "snapshot.sqlite3"
    snapshot.write_bytes(app_ratings_snapshot.snapshot(tmp_path / "missing.sqlite3"))

    assert exporter.read_app_ratings(snapshot).empty


def test_export_reads_the_vm_snapshot(bucket, tmp_path):
    db = tmp_path / "app.sqlite3"
    create_app_db(db, [(ALICE, 1, 4)])
    snapshot = tmp_path / "snapshot.sqlite3"
    snapshot.write_bytes(app_ratings_snapshot.snapshot(db))

    result = exporter.export(bucket, BUCKET, snapshot, tmp_path / "out", publish=True, version="t")

    assert result["status"] == "published"
    assert result["app_ratings"] == 1
