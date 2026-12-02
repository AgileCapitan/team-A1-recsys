from __future__ import annotations

import csv
import hashlib
import json
import secrets
import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from api.auth_db import PBKDF2_ITERATIONS, UserStore
from api.main import app, get_predictor, get_user_store
from src.models.batch_recommend import train_and_save
from src.serving.predictor import ModelPredictor


def _build_fixture_predictor(tmp_path: Path) -> ModelPredictor:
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

    return ModelPredictor(model_path=model_path, catalog_path=catalog_path)


def _auth_header(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_legacy_sqlite_schema_auto_migrates_users_and_ratings(tmp_path):
    db_path = tmp_path / "onboarding.sqlite3"
    salt = secrets.token_bytes(16)
    password = "legacy-strong-password"
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)

    legacy_ratings = {
        "10": {"title": "Toy Action (1995)", "rating": 5},
        "20": {"title": "Comedy Night (1998)", "rating": 4, "predicted_rating": 4.25},
    }
    connection = sqlite3.connect(db_path)
    with connection:
        connection.execute(
            """
            CREATE TABLE users (
                username TEXT PRIMARY KEY,
                salt BLOB NOT NULL,
                password_hash BLOB NOT NULL,
                genres_json TEXT NOT NULL DEFAULT '[]',
                ratings_json TEXT NOT NULL DEFAULT '{}'
            )
            """
        )
        connection.execute(
            "INSERT INTO users VALUES (?, ?, ?, ?, ?)",
            ("alice", salt, digest, json.dumps(["Action", "Comedy"]), json.dumps(legacy_ratings)),
        )
    connection.close()

    store = UserStore(db_path)
    token, profile = store.login_user("Alice", password)

    assert token
    assert profile["username"] == "alice"
    assert profile["genres"] == ["Action", "Comedy"]
    ratings_by_id = {entry["movie_id"]: entry for entry in profile["ratings"]}
    assert set(ratings_by_id) == {10, 20}
    assert ratings_by_id[10]["rating"] == 5
    assert ratings_by_id[20]["predicted_rating"] == 4.25

    check_conn = sqlite3.connect(db_path)
    tables = {
        row[0]
        for row in check_conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    check_conn.close()
    assert {"users", "ratings", "sessions"}.issubset(tables)
    assert "users_legacy" not in tables


def test_auth_register_login_logout_and_persistence(tmp_path):
    db_path = tmp_path / "users.sqlite3"
    store = UserStore(db_path)
    app.dependency_overrides[get_user_store] = lambda: store
    try:
        client = TestClient(app)

        # Register succeeds and issues bearer token.
        reg = client.post(
            "/auth/register",
            json={"username": " Alice ", "password": "alice-secret-password"},
        )
        assert reg.status_code == 201
        reg_data = reg.json()
        token = reg_data["access_token"]
        assert reg_data["token_type"] == "bearer"
        assert reg_data["user"]["username"] == "alice"
        assert reg_data["user"]["genres"] == []
        assert reg_data["user"]["ratings"] == []

        # Duplicate username fails with 409.
        dup = client.post(
            "/auth/register",
            json={"username": "alice", "password": "another-strong-password"},
        )
        assert dup.status_code == 409

        # Too-short password fails validation.
        short_pw = client.post(
            "/auth/register",
            json={"username": "bob", "password": "short"},
        )
        assert short_pw.status_code == 422

        # Wrong password fails with 401.
        bad_login = client.post(
            "/auth/login",
            json={"username": "alice", "password": "wrong-password-123"},
        )
        assert bad_login.status_code == 401

        # Authenticated /auth/me works; unauthenticated fails with 401.
        assert client.get("/auth/me").status_code == 401
        me = client.get("/auth/me", headers=_auth_header(token))
        assert me.status_code == 200
        assert me.json()["username"] == "alice"

        # Genres persist across a simulated API restart (new UserStore on same DB).
        genres_resp = client.put(
            "/auth/me/genres",
            json={"genres": ["Action", "Comedy", "Action"]},
            headers=_auth_header(token),
        )
        assert genres_resp.status_code == 200
        assert genres_resp.json()["genres"] == ["Action", "Comedy"]

        restarted_store = UserStore(db_path)
        app.dependency_overrides[get_user_store] = lambda: restarted_store
        me_after_restart = client.get("/auth/me", headers=_auth_header(token))
        assert me_after_restart.status_code == 200
        assert me_after_restart.json()["genres"] == ["Action", "Comedy"]

        # Logout revokes the token.
        logout = client.post("/auth/logout", headers=_auth_header(token))
        assert logout.status_code == 204
        assert client.get("/auth/me", headers=_auth_header(token)).status_code == 401

        # Re-login works with a fresh token.
        relogin = client.post(
            "/auth/login",
            json={"username": "ALICE", "password": "alice-secret-password"},
        )
        assert relogin.status_code == 200
        assert relogin.json()["access_token"] != token
    finally:
        app.dependency_overrides.clear()


def test_ratings_crud_per_user_isolation_and_watched_filtering(tmp_path):
    predictor = _build_fixture_predictor(tmp_path)
    store = UserStore(tmp_path / "users.sqlite3")
    app.dependency_overrides[get_predictor] = lambda: predictor
    app.dependency_overrides[get_user_store] = lambda: store
    try:
        client = TestClient(app)

        alice_token = client.post(
            "/auth/register",
            json={"username": "alice", "password": "alice-secret-password"},
        ).json()["access_token"]
        bob_token = client.post(
            "/auth/register",
            json={"username": "bob", "password": "bob-secret-password"},
        ).json()["access_token"]

        client.put(
            "/auth/me/genres",
            json={"genres": ["Action", "Comedy"]},
            headers=_auth_header(alice_token),
        )

        # Save 3 ratings for Alice (omitting title on movie 40 tests predictor title fallback).
        r1 = client.post(
            "/ratings",
            json={"movie_id": 10, "rating": 5, "title": "Toy Action (1995)"},
            headers=_auth_header(alice_token),
        )
        assert r1.status_code == 201
        r2 = client.post(
            "/ratings",
            json={
                "movie_id": 20,
                "rating": 4,
                "title": "Comedy Night (1998)",
                "predicted_rating": 4.1,
            },
            headers=_auth_header(alice_token),
        )
        assert r2.status_code == 201
        assert r2.json()["predicted_rating"] == 4.1
        r3 = client.post(
            "/ratings",
            json={"movie_id": 40, "rating": 3},
            headers=_auth_header(alice_token),
        )
        assert r3.status_code == 201
        assert r3.json()["title"] == "Action Hero (1999)"

        # Bob has separate ratings and cannot see or modify Alice's ratings.
        bob_ratings = client.get("/ratings/me", headers=_auth_header(bob_token))
        assert bob_ratings.status_code == 200
        assert bob_ratings.json()["ratings"] == []

        bob_put = client.put(
            "/ratings/20",
            json={"rating": 1},
            headers=_auth_header(bob_token),
        )
        assert bob_put.status_code == 404

        # Alice updates movie 20 and preserves original predicted_rating.
        alice_put = client.put(
            "/ratings/20",
            json={"rating": 2},
            headers=_auth_header(alice_token),
        )
        assert alice_put.status_code == 200
        assert alice_put.json()["rating"] == 2
        assert alice_put.json()["predicted_rating"] == 4.1

        # GET /recommend/me excludes all movies in Alice's ratings table ({10, 20, 40}).
        recs = client.get("/recommend/me?top_k=5", headers=_auth_header(alice_token))
        assert recs.status_code == 200
        rec_ids = {item["movie_id"] for item in recs.json()["recommendations"]}
        assert rec_ids
        assert rec_ids.isdisjoint({10, 20, 40})

        # Authenticated POST /recommend also filters out Alice's watched movies ({10, 20, 40}).
        post_recs = client.post(
            "/recommend",
            json={"user_id": 2, "top_k": 5},
            headers=_auth_header(alice_token),
        )
        assert post_recs.status_code == 200
        post_ids = {item["movie_id"] for item in post_recs.json()["recommendations"]}
        assert post_ids.isdisjoint({10, 20, 40})

        # Deleting a rating removes it from /ratings/me.
        delete_resp = client.delete("/ratings/40", headers=_auth_header(alice_token))
        assert delete_resp.status_code == 200
        remaining_ids = {item["movie_id"] for item in delete_resp.json()["ratings"]}
        assert remaining_ids == {10, 20}

        # With <3 ratings left, /recommend/me returns 422 cleanly.
        under_min = client.get("/recommend/me?top_k=5", headers=_auth_header(alice_token))
        assert under_min.status_code == 422
        assert "at least 3" in under_min.json()["detail"]
    finally:
        app.dependency_overrides.clear()


def test_openapi_includes_auth_and_ratings_routes():
    client = TestClient(app)
    paths = client.get("/openapi.json").json()["paths"]
    for route in (
        "/auth/register",
        "/auth/login",
        "/auth/logout",
        "/auth/me",
        "/auth/me/genres",
        "/ratings",
        "/ratings/me",
        "/ratings/{movie_id}",
        "/recommend/me",
    ):
        assert route in paths


def test_api_recommendations_clamp_predicted_ratings_to_scale(tmp_path):
    predictor = _build_fixture_predictor(tmp_path)
    store = UserStore(tmp_path / "users.sqlite3")

    model = predictor.model
    model.movies[:, 1:] = 0.0
    movie_idx = {int(mid): idx for idx, mid in enumerate(model.movie_ids)}
    model.movies[movie_idx[30], 0] = 2.0
    model.movies[movie_idx[50], 0] = 3.5
    model.movies[movie_idx[60], 0] = -6.0

    app.dependency_overrides[get_predictor] = lambda: predictor
    app.dependency_overrides[get_user_store] = lambda: store
    try:
        client = TestClient(app)
        token = client.post(
            "/auth/register",
            json={"username": "alice", "password": "alice-secret-password"},
        ).json()["access_token"]
        client.put(
            "/auth/me/genres",
            json={"genres": ["Action", "Comedy", "Drama"]},
            headers=_auth_header(token),
        )
        for movie_id in (10, 20, 40):
            client.post(
                "/ratings",
                json={"movie_id": movie_id, "rating": 5},
                headers=_auth_header(token),
            )

        me_recs = client.get("/recommend/me?top_k=3", headers=_auth_header(token))
        assert me_recs.status_code == 200
        me_items = me_recs.json()["recommendations"]
        assert [item["movie_id"] for item in me_items] == [50, 30, 60]
        assert [item["score"] for item in me_items] == [5.0, 5.0, 1.0]

        new_user_recs = client.post(
            "/recommend/new-user",
            json={
                "genres": ["Action", "Comedy", "Drama"],
                "ratings": {"10": 5, "20": 5, "40": 5},
                "top_k": 3,
            },
        )
        assert new_user_recs.status_code == 200
        nu_items = new_user_recs.json()["recommendations"]
        assert [item["movie_id"] for item in nu_items] == [50, 30, 60]
        assert [item["score"] for item in nu_items] == [5.0, 5.0, 1.0]

        known_user_recs = client.get("/recommend/1?top_k=4")
        assert known_user_recs.status_code == 200
        assert all(
            1.0 <= item["score"] <= 5.0 for item in known_user_recs.json()["recommendations"]
        )
    finally:
        app.dependency_overrides.clear()
