import csv
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests
from fastapi.testclient import TestClient

from api.auth_db import UserStore
from api.main import app, get_predictor, get_user_store
from app.api_client import APIError, RecommenderAPIClient
from src.models.batch_recommend import train_and_save
from src.serving.predictor import ModelPredictor


class _FastAPISessionAdapter:
    """Adapter allowing RecommenderAPIClient to run directly against FastAPI TestClient."""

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
        "4,50,5,Funny Sci-Fi (2002)\n",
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
            ]
        )

    return ModelPredictor(model_path=model_path, catalog_path=catalog_path)


def test_api_client_end_to_end_with_fastapi(tmp_path, monkeypatch):
    predictor = _build_fixture_predictor(tmp_path)
    posters_dir = tmp_path / "posters"
    posters_dir.mkdir()
    poster = (Path(__file__).parent / "fixtures/posters/thumbnail.jpg").read_bytes()
    (posters_dir / "50.jpg").write_bytes(poster)
    monkeypatch.setenv("POSTERS_DIR", str(posters_dir))

    app.dependency_overrides[get_predictor] = lambda: predictor
    try:
        test_client = TestClient(app)
        api_client = RecommenderAPIClient(
            base_url="http://backend:8000",
            session=_FastAPISessionAdapter(test_client),
        )

        health = api_client.get_health()
        assert health["status"] == "healthy"
        assert health["model_version"] == "movielens-v1"

        genres = api_client.get_genres()
        assert "Action" in genres["genres"]

        options = api_client.get_rating_options(genres=["Action"], per_genre=10)
        assert options["movies"]

        new_user_recs = api_client.recommend_new_user(
            genres=["Action", "Comedy"],
            ratings={10: 5, 30: 4, 40: 3},
            top_k=3,
        )
        assert len(new_user_recs["recommendations"]) >= 1
        assert all(rec["movie_id"] not in {10, 30, 40} for rec in new_user_recs["recommendations"])

        user_recs = api_client.recommend_for_user(user_id=1, top_k=2, genres=["Action"])
        assert user_recs["user_id"] == 1
        assert len(user_recs["recommendations"]) == 2

        assert api_client.get_poster_bytes(50) == poster
        assert api_client.get_poster_bytes(999) is None
    finally:
        app.dependency_overrides.clear()


def test_api_client_extracts_validation_and_server_errors(tmp_path):
    predictor = _build_fixture_predictor(tmp_path)
    app.dependency_overrides[get_predictor] = lambda: predictor
    try:
        test_client = TestClient(app)
        api_client = RecommenderAPIClient(
            base_url="http://backend:8000",
            session=_FastAPISessionAdapter(test_client),
        )

        with pytest.raises(APIError) as exc_info:
            api_client.recommend_new_user(genres=["Action"], ratings={10: 5}, top_k=5)
        assert exc_info.value.status_code == 422
        assert "at least 3" in exc_info.value.detail

        with pytest.raises(APIError) as exc_info_2:
            api_client.recommend_for_user(user_id=0, top_k=5)
        assert exc_info_2.value.status_code == 422
        assert "user_id" in exc_info_2.value.detail
    finally:
        app.dependency_overrides.clear()


def test_api_client_handles_connection_and_timeout_errors():
    session = Mock()
    session.request.side_effect = requests.exceptions.ConnectionError("refused")
    api_client = RecommenderAPIClient("http://backend:8000", session=session)

    with pytest.raises(APIError, match="Could not connect"):
        api_client.get_health()

    session.request.side_effect = requests.exceptions.Timeout("timed out")
    with pytest.raises(APIError, match="timed out"):
        api_client.get_genres()

    # Poster helper degrades gracefully on network errors.
    assert api_client.get_poster_bytes(1) is None


def test_poster_urls_for_both_recommendation_flows_and_rating_options(tmp_path, monkeypatch):
    fixture = Path(__file__).parent / "fixtures/posters"
    monkeypatch.setenv("CATALOG_PATH", str(fixture / "movie-catalog.csv"))
    monkeypatch.setenv("POSTER_MAPPING_PATH", str(fixture / "movie-posters.json"))
    predictor = _build_fixture_predictor(tmp_path)
    app.dependency_overrides[get_predictor] = lambda: predictor
    try:
        test_client = TestClient(app)
        options = test_client.get("/catalog/options", params={"genres": "Action"}).json()["movies"]
        assert next(movie for movie in options if movie["movie_id"] == 10)["poster_url"].endswith(
            "fixture10.jpg"
        )
        assert next(movie for movie in options if movie["movie_id"] == 30)["poster_url"] is None
        existing = test_client.post("/recommend", json={"user_id": 999, "top_k": 5}).json()
        new_user = test_client.post(
            "/recommend/new-user",
            json={"genres": ["Action", "Comedy"], "ratings": {30: 5, 40: 4, 50: 3}, "top_k": 5},
        ).json()
        for response in (existing, new_user):
            movies = {movie["movie_id"]: movie for movie in response["recommendations"]}
            assert movies[10]["poster_url"].endswith("fixture10.jpg")
            assert movies[10]["has_poster"] is True
        assert all(movie["movie_id"] not in {30, 40, 50} for movie in new_user["recommendations"])
    finally:
        app.dependency_overrides.clear()


def test_api_client_auth_and_ratings_lifecycle_with_fastapi(tmp_path):
    predictor = _build_fixture_predictor(tmp_path)
    store = UserStore(tmp_path / "users.sqlite3")
    app.dependency_overrides[get_predictor] = lambda: predictor
    app.dependency_overrides[get_user_store] = lambda: store
    try:
        test_client = TestClient(app)
        adapter = _FastAPISessionAdapter(test_client)
        anon_client = RecommenderAPIClient("http://backend:8000", session=adapter)

        auth = anon_client.register("alice", "alice-secret-password")
        token = auth["access_token"]
        assert auth["user"]["username"] == "alice"

        client = RecommenderAPIClient("http://backend:8000", session=adapter, token=token)
        assert client.update_genres(["Action", "Comedy"])["genres"] == ["Action", "Comedy"]

        client.save_rating(10, 5, title="Toy Action (1995)")
        client.save_rating(30, 4, title="Space Quest (2001)", predicted_rating=4.3)
        client.save_rating(40, 3, title="Action Hero (1999)")

        updated = client.update_rating(30, 5)
        assert updated["rating"] == 5
        assert updated["predicted_rating"] == 4.3

        recs = client.recommend_for_me(top_k=3)
        assert recs["recommendations"]
        assert all(rec["movie_id"] not in {10, 30, 40} for rec in recs["recommendations"])

        remaining = client.delete_rating(40)["ratings"]
        assert {item["movie_id"] for item in remaining} == {10, 30}

        client.logout()
        with pytest.raises(APIError) as exc_info:
            client.get_me()
        assert exc_info.value.status_code == 401
    finally:
        app.dependency_overrides.clear()
