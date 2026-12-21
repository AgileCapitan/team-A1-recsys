from __future__ import annotations

import json
import logging
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import joblib

from src.models.recommender import recommend
from src.serving.movie_metadata import load_movie_metadata, search_catalog_movies
from src.serving.new_user import (
    DEFAULT_MAX_COLD_START_SLOTS,
    NewUserRecommender,
    clamp_predicted_rating,
)
from src.serving.watch_providers import (
    DEFAULT_REGION,
    format_movie_watch_providers,
    list_region_providers,
    load_watch_providers,
    movie_matches_providers,
    normalize_region,
)

logger = logging.getLogger(__name__)

REQUIRED_BUNDLE_KEYS = ("model_version", "model", "history", "popularity", "titles")
DEFAULT_MODEL_ARTIFACT_PATH = "artifacts/movielens-v1.joblib"
DEFAULT_CATALOG_PATH = "artifacts/movie-catalog.csv"
DEFAULT_ADDITIONS_PATH = "artifacts/tmdb-additions.json"
DEFAULT_METADATA_PATH = "artifacts/movie-metadata.json"
DEFAULT_WATCH_PROVIDERS_PATH = "artifacts/watch-providers.json"


class BasePredictor(ABC):
    """Abstract base class for recommendation predictors."""

    @abstractmethod
    def predict(self, user_id: int, top_k: int = 10) -> list[dict[str, Any]]:
        """Return top-k recommendations for a given user."""
        pass


class FallbackRecommender(BasePredictor):
    """
    Fallback / baseline recommender returning top popular movies.
    Used before a trained ML model artifact is loaded or as a graceful fallback.
    """

    POPULAR_MOVIES = [
        {"movie_id": 1, "title": "Toy Story (1995)", "score": 4.8},
        {"movie_id": 260, "title": "Star Wars: Episode IV - A New Hope (1977)", "score": 4.7},
        {"movie_id": 296, "title": "Pulp Fiction (1994)", "score": 4.6},
        {"movie_id": 318, "title": "The Shawshank Redemption (1994)", "score": 4.6},
        {"movie_id": 356, "title": "Forrest Gump (1994)", "score": 4.5},
        {"movie_id": 593, "title": "The Silence of the Lambs (1991)", "score": 4.5},
        {"movie_id": 2571, "title": "The Matrix (1999)", "score": 4.4},
        {"movie_id": 527, "title": "Schindler's List (1993)", "score": 4.4},
        {"movie_id": 858, "title": "The Godfather (1972)", "score": 4.3},
        {"movie_id": 50, "title": "The Usual Suspects (1995)", "score": 4.3},
    ]

    def __init__(
        self,
        model_version: str = "fallback-v0.1",
        fallback_reason: str | None = None,
    ) -> None:
        self.model_version = model_version
        self.using_fallback = True
        self.artifact_loaded = False
        self.catalog_loaded = False
        self.fallback_reason = fallback_reason
        self.catalog_error = fallback_reason

    def predict(self, user_id: int, top_k: int = 10) -> list[dict[str, Any]]:
        """Return popular items up to top_k."""
        return [dict(item) for item in self.POPULAR_MOVIES[:top_k]]


class ModelPredictor(BasePredictor):
    """Model-backed predictor loading a trained MovieLens bundle and optional catalog."""

    def __init__(
        self,
        model_path: str | Path,
        catalog_path: str | Path | None = None,
        regularization: float = 3.0,
        additions_path: str | Path | None = None,
        max_cold_start_slots: int = DEFAULT_MAX_COLD_START_SLOTS,
        metadata_path: str | Path | None = None,
        watch_providers_path: str | Path | None = None,
        ranking_method: str = "mf",
    ) -> None:
        if ranking_method not in ("mf", "popularity"):
            raise ValueError(f"Unknown champion ranking method: {ranking_method!r}")
        self.ranking_method = ranking_method
        self.model_path = Path(model_path)
        bundle = joblib.load(self.model_path)
        if not isinstance(bundle, dict):
            raise ValueError(f"Model artifact at {self.model_path} must be a mapping.")

        missing_keys = [key for key in REQUIRED_BUNDLE_KEYS if key not in bundle]
        if missing_keys:
            raise ValueError(
                f"Model artifact at {self.model_path} is missing keys: {', '.join(missing_keys)}"
            )

        self.model_version = str(bundle["model_version"])
        self.model = bundle["model"]
        self.history = bundle["history"]
        self.popularity = bundle["popularity"]
        self.titles = dict(bundle["titles"])
        self.using_fallback = False
        self.artifact_loaded = True
        self.fallback_reason: str | None = None

        self.new_user_recommender: NewUserRecommender | None = None
        self.catalog_loaded = False
        self.catalog_error: str | None = None
        self.addition_poster_urls: dict[int, str] = {}
        self.additions_count = 0
        self.metadata_path = Path(metadata_path) if metadata_path is not None else None
        self.watch_providers_path = (
            Path(watch_providers_path) if watch_providers_path is not None else None
        )

        resolved_catalog = Path(catalog_path) if catalog_path is not None else None
        resolved_additions = Path(additions_path) if additions_path is not None else None
        if resolved_catalog is not None and resolved_catalog.is_file():
            self.new_user_recommender = NewUserRecommender.from_bundle(
                bundle,
                resolved_catalog,
                regularization=regularization,
                additions_path=resolved_additions,
                max_cold_start_slots=max_cold_start_slots,
            )
            self.catalog_loaded = True
            self.addition_poster_urls = dict(self.new_user_recommender.addition_poster_urls)
            self.additions_count = len(self.new_user_recommender.cold_start_ids)
            for movie_id in self.new_user_recommender.cold_start_ids:
                self.titles.setdefault(
                    movie_id, self.new_user_recommender.catalog[movie_id]["title"]
                )
        else:
            reason = (
                "No catalog path configured."
                if resolved_catalog is None
                else f"Movie catalog not found at {resolved_catalog}."
            )
            self.catalog_error = reason
            logger.warning("Catalog unavailable for %s: %s", self.model_version, reason)

    @property
    def genres(self) -> list[str]:
        if self.new_user_recommender is None:
            raise RuntimeError(self.catalog_error or "Movie catalog is not loaded.")
        return list(self.new_user_recommender.genres)

    def _format_movie(self, movie_id: int, score: float) -> dict[str, Any]:
        item: dict[str, Any] = {
            "movie_id": int(movie_id),
            "title": str(self.titles[movie_id]),
            "score": float(score),
        }
        if self.new_user_recommender is not None:
            meta = self.new_user_recommender.catalog.get(int(movie_id))
            if meta is not None:
                item["genres"] = list(meta["genres"])
                item["release_year"] = meta["release_year"]
        return item

    def predict(
        self,
        user_id: int,
        top_k: int = 10,
        genres: list[str] | None = None,
        region: str = DEFAULT_REGION,
        providers: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Rank unseen movies for an existing user with the staged method, using popularity for unknown users."""
        if top_k < 1:
            return []

        allowed_ids = self._matching_provider_movie_ids(region, providers)
        selected_genres = set(genres) if genres else None
        if selected_genres:
            if self.new_user_recommender is None:
                raise RuntimeError(
                    self.catalog_error or "Genre filtering requires a loaded movie catalog."
                )
            if selected_genres.difference(self.new_user_recommender.genres):
                raise ValueError("Choose at least one available genre.")
            candidate_count = len(self.model.movie_ids)
        elif allowed_ids is not None:
            candidate_count = len(self.model.movie_ids)
        else:
            candidate_count = top_k

        is_known_user = user_id in self.model.user_rows
        ranked = recommend(
            user_id=user_id,
            n=candidate_count,
            model=self.model,
            popularity=self.popularity,
            history=self.history,
            method=self.ranking_method,
        )

        results: list[dict[str, Any]] = []
        for movie_id, score in ranked.items():
            mid = int(movie_id)
            if allowed_ids is not None and mid not in allowed_ids:
                continue
            if selected_genres and self.new_user_recommender is not None:
                meta = self.new_user_recommender.catalog.get(mid)
                if meta is None or selected_genres.isdisjoint(meta["genres"]):
                    continue
            formatted_score = (
                clamp_predicted_rating(float(score))
                if is_known_user and self.ranking_method == "mf"
                else float(score)
            )
            results.append(self._format_movie(mid, formatted_score))
            if len(results) >= top_k:
                break

        return results

    def rating_options(self, genres: list[str], per_genre: int = 25) -> list[dict[str, Any]]:
        """Return popular rateable movies matching the requested genres."""
        if self.new_user_recommender is None:
            raise RuntimeError(self.catalog_error or "Movie catalog is not loaded.")

        selected_genres = set(genres)
        if not selected_genres or selected_genres.difference(self.new_user_recommender.genres):
            raise ValueError("Choose at least one available genre.")

        movie_ids = self.new_user_recommender.rating_options(genres, per_genre=per_genre)
        return [
            {
                "movie_id": movie["movie_id"],
                "title": movie["title"],
                "genres": list(movie["genres"]),
                "release_year": movie["release_year"],
                "is_new_release": bool(movie.get("is_new_release", False)),
            }
            for movie_id in movie_ids
            for movie in [self.new_user_recommender.catalog[movie_id]]
        ]

    def get_movie_metadata(self, movie_id: int) -> dict[str, Any]:
        """Return enriched TMDB metadata for a movie_id, or empty dict if unavailable."""
        return dict(load_movie_metadata(self.metadata_path).get(int(movie_id), {}))

    def get_watch_providers(
        self,
        movie_id: int,
        region: str = DEFAULT_REGION,
    ) -> dict[str, Any] | None:
        """Return region-specific JustWatch streaming availability for a movie_id."""
        code = normalize_region(region)
        regions = load_watch_providers(self.watch_providers_path).get(int(movie_id))
        return format_movie_watch_providers(regions, region=code)

    def list_providers(self, region: str = DEFAULT_REGION) -> list[str]:
        """Return sorted canonical flatrate/free streaming provider names for region."""
        code = normalize_region(region)
        return list_region_providers(load_watch_providers(self.watch_providers_path), region=code)

    def _matching_provider_movie_ids(
        self,
        region: str,
        providers: list[str] | None,
    ) -> set[int] | None:
        code = normalize_region(region)
        selected = {str(p).strip() for p in (providers or []) if str(p).strip()}
        if not selected:
            return None
        by_movie = load_watch_providers(self.watch_providers_path)
        return {
            int(movie_id)
            for movie_id, movie_regions in by_movie.items()
            if movie_matches_providers(movie_regions, code, selected)
        }

    def search_catalog(self, query: str, limit: int = 20) -> list[dict[str, Any]]:
        """Search loaded catalog movies by title, director, actor, genre, keyword, or year."""
        if self.new_user_recommender is None:
            raise RuntimeError(self.catalog_error or "Movie catalog is not loaded.")

        clean_query = query.strip()
        if not clean_query:
            return []

        metadata_by_id = load_movie_metadata(self.metadata_path)
        popularity_rank: dict[int, int] = {}
        for idx, movie_id in enumerate(self.new_user_recommender.popular_ids):
            popularity_rank[movie_id] = idx * 2
        for idx, movie_id in enumerate(self.new_user_recommender.cold_start_ids):
            popularity_rank.setdefault(movie_id, idx * 2 + 1)

        matches = search_catalog_movies(
            list(self.new_user_recommender.catalog.values()),
            metadata_by_id,
            clean_query,
            limit=limit,
            popularity_rank=popularity_rank,
        )
        return [
            {
                "movie_id": movie["movie_id"],
                "title": movie["title"],
                "genres": list(movie["genres"]),
                "release_year": movie["release_year"],
                "is_new_release": bool(movie.get("is_new_release", False)),
            }
            for movie in matches
        ]

    def recommend_new_user(
        self,
        genres: list[str],
        ratings: dict[int, int],
        top_k: int = 5,
        region: str = DEFAULT_REGION,
        providers: list[str] | None = None,
        exclude_movie_ids: set[int] | None = None,
    ) -> list[dict[str, Any]]:
        """Score unseen movies for a cold-start user from inline genre and rating inputs."""
        if self.new_user_recommender is None:
            raise RuntimeError(self.catalog_error or "Movie catalog is not loaded.")

        allowed_ids = self._matching_provider_movie_ids(region, providers)
        ranked = self.new_user_recommender.recommend(
            genres=genres,
            ratings=ratings,
            top_k=top_k,
            allowed_movie_ids=allowed_ids,
            excluded_movie_ids=exclude_movie_ids,
        )
        return [
            {
                "movie_id": movie["movie_id"],
                "title": movie["title"],
                "score": float(movie["score"]),
                "genres": list(movie["genres"]),
                "release_year": movie["release_year"],
                "is_new_release": bool(movie.get("is_new_release", False)),
                "scoring_method": movie["scoring_method"],
                "training_rating_count": movie["training_rating_count"],
            }
            for movie in ranked
        ]


def create_predictor(
    model_path: str | Path | None = None,
    catalog_path: str | Path | None = None,
    allow_fallback: bool = True,
    regularization: float = 3.0,
    additions_path: str | Path | None = None,
    max_cold_start_slots: int = DEFAULT_MAX_COLD_START_SLOTS,
    metadata_path: str | Path | None = None,
    watch_providers_path: str | Path | None = None,
) -> BasePredictor:
    """Load the configured ModelPredictor or explicitly surface fallback/error state."""
    resolved_model = Path(
        model_path
        if model_path is not None
        else os.getenv("MODEL_ARTIFACT_PATH", DEFAULT_MODEL_ARTIFACT_PATH)
    )
    resolved_catalog = Path(
        catalog_path
        if catalog_path is not None
        else os.getenv("CATALOG_PATH", DEFAULT_CATALOG_PATH)
    )
    if not resolved_catalog.is_file() and resolved_catalog.name == "movie-catalog.csv":
        b2_catalog = resolved_catalog.with_name("movies.csv")
        if b2_catalog.is_file():
            resolved_catalog = b2_catalog

    if additions_path is not None:
        resolved_additions: Path | None = Path(additions_path)
    else:
        env_additions = os.getenv("CATALOG_ADDITIONS_PATH")
        resolved_additions = (
            Path(env_additions)
            if env_additions
            else resolved_catalog.with_name("tmdb-additions.json")
        )

    if metadata_path is not None:
        resolved_metadata: Path | None = Path(metadata_path)
    else:
        env_metadata = os.getenv("CATALOG_METADATA_PATH")
        resolved_metadata = (
            Path(env_metadata)
            if env_metadata
            else resolved_catalog.with_name("movie-metadata.json")
        )

    if watch_providers_path is not None:
        resolved_watch_providers: Path | None = Path(watch_providers_path)
    else:
        env_watch_providers = os.getenv("WATCH_PROVIDERS_PATH")
        resolved_watch_providers = (
            Path(env_watch_providers)
            if env_watch_providers
            else resolved_catalog.with_name("watch-providers.json")
        )

    try:
        staged_version = resolved_model.with_name("staged-version.json")
        ranking_method = "mf"
        if staged_version.exists():
            manifest = json.loads(staged_version.read_text(encoding="utf-8"))
            ranking_method = manifest.get("ranking_method", "mf")
        return ModelPredictor(
            ranking_method=ranking_method,
            model_path=resolved_model,
            catalog_path=resolved_catalog,
            regularization=regularization,
            additions_path=resolved_additions,
            max_cold_start_slots=max_cold_start_slots,
            metadata_path=resolved_metadata,
            watch_providers_path=resolved_watch_providers,
        )
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        if not allow_fallback:
            raise
        logger.warning(
            "Failed to load model artifact from %s (%s); using FallbackRecommender.",
            resolved_model,
            reason,
        )
        return FallbackRecommender(fallback_reason=reason)
