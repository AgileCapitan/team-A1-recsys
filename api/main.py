from __future__ import annotations

import os
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Response, status
from fastapi import Path as FastPath
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from api.auth_db import (
    InvalidCredentialsError,
    RatingNotFoundError,
    UserAlreadyExistsError,
    UserStore,
    resolve_database_path,
)
from api.schemas import (
    AuthLoginRequest,
    AuthRegisterRequest,
    AuthResponse,
    CatalogGenresResponse,
    CatalogMovie,
    CatalogOptionsResponse,
    CatalogProvidersResponse,
    CatalogSearchResponse,
    GenresResponse,
    GenresUpdateRequest,
    HealthResponse,
    MovieRecommendation,
    NewUserRecommendationRequest,
    NewUserRecommendationResponse,
    RatingCreateRequest,
    RatingsListResponse,
    RatingUpdateRequest,
    RecommendationRequest,
    RecommendationResponse,
    SavedRating,
    StreamingPreferencesResponse,
    StreamingPreferencesUpdateRequest,
    UserProfileResponse,
    WatchlistCreateRequest,
    WatchlistItemResponse,
    WatchlistResponse,
    WatchProvidersInfo,
)
from src.serving.catalog_additions import load_addition_poster_urls
from src.serving.movie_metadata import load_movie_metadata
from src.serving.posters import load_poster_urls
from src.serving.predictor import BasePredictor, ModelPredictor, create_predictor
from src.serving.watch_providers import (
    DEFAULT_REGION,
    SUPPORTED_REGIONS,
    format_movie_watch_providers,
    list_region_providers,
    load_watch_providers,
    normalize_region,
)

DEFAULT_POSTERS_DIR = "artifacts/posters"

_default_predictor: BasePredictor | None = None
_default_user_store: UserStore | None = None
_bearer_scheme = HTTPBearer(auto_error=False)


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _build_predictor_from_env() -> BasePredictor:
    return create_predictor(
        model_path=os.getenv("MODEL_ARTIFACT_PATH"),
        catalog_path=os.getenv("CATALOG_PATH"),
        allow_fallback=_parse_bool_env("ALLOW_FALLBACK_PREDICTOR", True),
        additions_path=os.getenv("CATALOG_ADDITIONS_PATH"),
        metadata_path=os.getenv("CATALOG_METADATA_PATH"),
        watch_providers_path=os.getenv("WATCH_PROVIDERS_PATH"),
    )


def _posters_dir() -> Path:
    return Path(os.getenv("POSTERS_DIR", DEFAULT_POSTERS_DIR))


def _has_poster(movie_id: int) -> bool:
    return (_posters_dir() / f"{movie_id}.jpg").is_file()


def _poster_fields(movie_id: int, predictor: BasePredictor | None = None) -> dict:
    catalog = Path(os.getenv("CATALOG_PATH", "artifacts/movie-catalog.csv"))
    mapping = Path(os.getenv("POSTER_MAPPING_PATH", str(catalog.with_name("movie-posters.json"))))
    url = load_poster_urls(mapping, catalog).get(movie_id)
    if url is None and predictor is not None:
        addition_urls = getattr(predictor, "addition_poster_urls", None)
        if isinstance(addition_urls, dict):
            url = addition_urls.get(movie_id)
    if url is None:
        additions = Path(
            os.getenv("CATALOG_ADDITIONS_PATH", str(catalog.with_name("tmdb-additions.json")))
        )
        url = load_addition_poster_urls(additions).get(movie_id)
    return {"poster_url": url, "has_poster": bool(url) or _has_poster(movie_id)}


def _metadata_fields(movie_id: int, predictor: BasePredictor | None = None) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    if predictor is not None and hasattr(predictor, "get_movie_metadata"):
        meta = predictor.get_movie_metadata(movie_id)
    if not meta:
        catalog = Path(os.getenv("CATALOG_PATH", "artifacts/movie-catalog.csv"))
        metadata_path = Path(
            os.getenv("CATALOG_METADATA_PATH", str(catalog.with_name("movie-metadata.json")))
        )
        meta = load_movie_metadata(metadata_path).get(movie_id, {})
    return {
        "directors": list(meta.get("directors", [])),
        "cast": list(meta.get("cast", [])),
        "runtime_minutes": meta.get("runtime_minutes"),
        "overview": meta.get("overview"),
    }


def _resolve_region(raw_region: str | None) -> str:
    try:
        return normalize_region(raw_region)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc


def _watch_provider_field(
    movie_id: int,
    *,
    region: str = DEFAULT_REGION,
    predictor: BasePredictor | None = None,
) -> dict[str, Any]:
    info: dict[str, Any] | None = None
    if predictor is not None and hasattr(predictor, "get_watch_providers"):
        info = predictor.get_watch_providers(movie_id, region=region)
    if info is None and not hasattr(predictor, "get_watch_providers"):
        catalog = Path(os.getenv("CATALOG_PATH", "artifacts/movie-catalog.csv"))
        providers_path = Path(
            os.getenv("WATCH_PROVIDERS_PATH", str(catalog.with_name("watch-providers.json")))
        )
        regions = load_watch_providers(providers_path).get(movie_id)
        info = format_movie_watch_providers(regions, region=region)
    return {"watch_providers": WatchProvidersInfo(**info) if info else None}


def _to_movie_recommendation(
    rec: dict,
    predictor: BasePredictor | None = None,
    *,
    region: str = DEFAULT_REGION,
) -> MovieRecommendation:
    movie_id = int(rec["movie_id"])
    return MovieRecommendation(
        movie_id=movie_id,
        title=str(rec["title"]),
        score=float(rec["score"]),
        scoring_method=rec.get("scoring_method"),
        training_rating_count=rec.get("training_rating_count"),
        genres=list(rec.get("genres", [])),
        release_year=rec.get("release_year"),
        is_new_release=bool(rec.get("is_new_release", False)),
        **_poster_fields(movie_id, predictor=predictor),
        **_metadata_fields(movie_id, predictor=predictor),
        **_watch_provider_field(movie_id, region=region, predictor=predictor),
    )


def _require_catalog_predictor(predictor: BasePredictor) -> ModelPredictor:
    if not isinstance(predictor, ModelPredictor) or not predictor.catalog_loaded:
        detail = getattr(predictor, "catalog_error", None) or (
            "Model artifact and movie catalog are not loaded."
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=detail,
        )
    return predictor


def _resolve_movie_title(
    movie_id: int,
    provided_title: str | None,
    predictor: BasePredictor,
) -> str:
    if provided_title and provided_title.strip():
        return provided_title.strip()
    titles = getattr(predictor, "titles", None)
    if isinstance(titles, dict) and movie_id in titles:
        return str(titles[movie_id])
    return f"Movie {movie_id}"


def _db_unavailable(exc: Exception) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="The account database is unavailable.",
    )


def get_user_store() -> UserStore:
    """Dependency injection provider for the SQLite user and ratings store."""
    global _default_user_store
    target_path = resolve_database_path()
    if _default_user_store is None or _default_user_store.db_path != target_path:
        try:
            _default_user_store = UserStore(target_path)
        except (OSError, sqlite3.Error) as exc:
            raise _db_unavailable(exc) from exc
    return _default_user_store


def get_optional_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    store: UserStore = Depends(get_user_store),
) -> dict[str, Any] | None:
    if credentials is None:
        return None
    try:
        user = store.authenticate_token(credentials.credentials)
    except (OSError, sqlite3.Error) as exc:
        raise _db_unavailable(exc) from exc
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    store: UserStore = Depends(get_user_store),
) -> dict[str, Any]:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        user = store.authenticate_token(credentials.credentials)
    except (OSError, sqlite3.Error) as exc:
        raise _db_unavailable(exc) from exc
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _default_predictor, _default_user_store
    _default_predictor = _build_predictor_from_env()
    app.state.predictor = _default_predictor
    if os.getenv("USER_DB_PATH"):
        _default_user_store = UserStore(resolve_database_path())
        _default_user_store.ensure_schema()
        app.state.user_store = _default_user_store
    yield
    _default_predictor = None
    _default_user_store = None


app = FastAPI(
    title="Movie Recommender API",
    description="API serving movie recommendations, user auth, and ratings (US6.2, US7.3).",
    version="0.3.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
)


def get_predictor() -> BasePredictor:
    """Dependency injection provider for the recommendation model/predictor."""
    global _default_predictor
    if _default_predictor is None:
        _default_predictor = _build_predictor_from_env()
    return _default_predictor


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Monitoring"],
    summary="Health check endpoint",
)
def health_check(predictor: BasePredictor = Depends(get_predictor)):
    using_fallback = bool(getattr(predictor, "using_fallback", False))
    return HealthResponse(
        status="degraded" if using_fallback else "healthy",
        model_version=getattr(predictor, "model_version", "unknown"),
        using_fallback=using_fallback,
        artifact_loaded=bool(getattr(predictor, "artifact_loaded", False)),
        ranking_method=getattr(predictor, "ranking_method", None),
        catalog_loaded=bool(getattr(predictor, "catalog_loaded", False)),
        fallback_reason=getattr(predictor, "fallback_reason", None),
    )


@app.post(
    "/auth/register",
    response_model=AuthResponse,
    tags=["Auth"],
    summary="Create a new user account",
    status_code=status.HTTP_201_CREATED,
)
def auth_register(
    request: AuthRegisterRequest,
    store: UserStore = Depends(get_user_store),
):
    try:
        token, profile = store.register_user(request.username, request.password)
    except UserAlreadyExistsError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except (OSError, sqlite3.Error) as exc:
        raise _db_unavailable(exc) from exc

    return AuthResponse(access_token=token, user=UserProfileResponse(**profile))


@app.post(
    "/auth/login",
    response_model=AuthResponse,
    tags=["Auth"],
    summary="Authenticate an existing user",
    status_code=status.HTTP_200_OK,
)
def auth_login(
    request: AuthLoginRequest,
    store: UserStore = Depends(get_user_store),
):
    try:
        token, profile = store.login_user(request.username, request.password)
    except InvalidCredentialsError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
        ) from exc
    except (OSError, sqlite3.Error) as exc:
        raise _db_unavailable(exc) from exc

    return AuthResponse(access_token=token, user=UserProfileResponse(**profile))


@app.post(
    "/auth/logout",
    tags=["Auth"],
    summary="Revoke the active authentication token",
    status_code=status.HTTP_204_NO_CONTENT,
)
def auth_logout(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    _current_user: dict[str, Any] = Depends(get_current_user),
    store: UserStore = Depends(get_user_store),
):
    if credentials is not None:
        try:
            store.revoke_token(credentials.credentials)
        except (OSError, sqlite3.Error) as exc:
            raise _db_unavailable(exc) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.get(
    "/auth/me",
    response_model=UserProfileResponse,
    tags=["Auth"],
    summary="Get the authenticated user's profile, genres, and ratings",
)
def auth_me(current_user: dict[str, Any] = Depends(get_current_user)):
    return UserProfileResponse(**current_user)


@app.put(
    "/auth/me/genres",
    response_model=GenresResponse,
    tags=["Auth"],
    summary="Update the authenticated user's preferred genres",
)
def update_my_genres(
    request: GenresUpdateRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
    store: UserStore = Depends(get_user_store),
):
    try:
        genres = store.update_genres(current_user["id"], request.genres)
    except (OSError, sqlite3.Error) as exc:
        raise _db_unavailable(exc) from exc
    return GenresResponse(genres=genres)


@app.put(
    "/auth/me/streaming",
    response_model=StreamingPreferencesResponse,
    tags=["Auth"],
    summary="Update the authenticated user's streaming region and subscriptions",
)
def update_my_streaming(
    request: StreamingPreferencesUpdateRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
    store: UserStore = Depends(get_user_store),
):
    try:
        region, providers = store.update_streaming_preferences(
            current_user["id"],
            request.region,
            request.providers,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except (OSError, sqlite3.Error) as exc:
        raise _db_unavailable(exc) from exc
    return StreamingPreferencesResponse(region=region, providers=providers)


@app.get(
    "/ratings/me",
    response_model=RatingsListResponse,
    tags=["Ratings"],
    summary="List all movies rated by the authenticated user",
)
def get_my_ratings(current_user: dict[str, Any] = Depends(get_current_user)):
    return RatingsListResponse(ratings=[SavedRating(**item) for item in current_user["ratings"]])


@app.post(
    "/ratings",
    response_model=SavedRating,
    tags=["Ratings"],
    summary="Save a movie rating for the authenticated user",
    status_code=status.HTTP_201_CREATED,
)
def create_rating(
    request: RatingCreateRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
    store: UserStore = Depends(get_user_store),
    predictor: BasePredictor = Depends(get_predictor),
):
    title = _resolve_movie_title(request.movie_id, request.title, predictor)
    try:
        saved = store.save_rating(
            user_id=current_user["id"],
            movie_id=request.movie_id,
            rating=request.rating,
            title=title,
            predicted_rating=request.predicted_rating,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except (OSError, sqlite3.Error) as exc:
        raise _db_unavailable(exc) from exc
    return SavedRating(**saved)


@app.put(
    "/ratings/{movie_id}",
    response_model=SavedRating,
    tags=["Ratings"],
    summary="Update an existing movie rating for the authenticated user",
)
def update_rating(
    request: RatingUpdateRequest,
    movie_id: int = FastPath(..., gt=0, description="Movie ID to update"),
    current_user: dict[str, Any] = Depends(get_current_user),
    store: UserStore = Depends(get_user_store),
):
    try:
        updated = store.update_rating(
            user_id=current_user["id"],
            movie_id=movie_id,
            rating=request.rating,
            title=request.title,
            predicted_rating=request.predicted_rating,
        )
    except RatingNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except (OSError, sqlite3.Error) as exc:
        raise _db_unavailable(exc) from exc
    return SavedRating(**updated)


@app.delete(
    "/ratings/{movie_id}",
    response_model=RatingsListResponse,
    tags=["Ratings"],
    summary="Delete a saved movie rating for the authenticated user",
)
def delete_rating(
    movie_id: int = FastPath(..., gt=0, description="Movie ID to delete"),
    current_user: dict[str, Any] = Depends(get_current_user),
    store: UserStore = Depends(get_user_store),
):
    try:
        remaining = store.delete_rating(current_user["id"], movie_id)
    except (OSError, sqlite3.Error) as exc:
        raise _db_unavailable(exc) from exc
    return RatingsListResponse(ratings=[SavedRating(**item) for item in remaining])


def _enrich_watchlist_item(
    item: dict[str, Any],
    *,
    region: str,
    predictor: BasePredictor | None = None,
) -> WatchlistItemResponse:
    movie_id = int(item["movie_id"])
    catalog = getattr(getattr(predictor, "new_user_recommender", None), "catalog", None)
    entry = catalog.get(movie_id) if isinstance(catalog, dict) else None
    title = str(item.get("title") or "").strip()
    if not title or title == f"Movie {movie_id}":
        title = (
            _resolve_movie_title(movie_id, title or None, predictor)
            if predictor
            else f"Movie {movie_id}"
        )
    return WatchlistItemResponse(
        movie_id=movie_id,
        title=title,
        added_at=str(item["added_at"]),
        genres=list(entry.get("genres") or []) if entry else [],
        release_year=entry.get("release_year") if entry else None,
        is_new_release=bool(entry.get("is_new_release", False)) if entry else False,
        **_poster_fields(movie_id, predictor=predictor),
        **_metadata_fields(movie_id, predictor=predictor),
        **_watch_provider_field(movie_id, region=region, predictor=predictor),
    )


@app.get(
    "/watchlist",
    response_model=WatchlistResponse,
    tags=["Watchlist"],
    summary="List all movies on the authenticated user's watchlist",
)
def get_watchlist(
    region: str | None = Query(
        default=None,
        description="Optional ISO region override for watch providers; defaults to user's saved region or DE.",
    ),
    current_user: dict[str, Any] = Depends(get_current_user),
    store: UserStore = Depends(get_user_store),
    predictor: BasePredictor = Depends(get_predictor),
):
    resolved_region = _resolve_region(
        region if region is not None else current_user.get("streaming_region", DEFAULT_REGION)
    )
    try:
        raw_items = store.list_watchlist(current_user["id"])
    except (OSError, sqlite3.Error) as exc:
        raise _db_unavailable(exc) from exc
    enriched = [
        _enrich_watchlist_item(item, region=resolved_region, predictor=predictor)
        for item in raw_items
    ]
    return WatchlistResponse(items=enriched, count=len(enriched))


@app.post(
    "/watchlist",
    response_model=WatchlistItemResponse,
    tags=["Watchlist"],
    summary="Add a movie to the authenticated user's watchlist",
)
def add_watchlist_item(
    request: WatchlistCreateRequest,
    response: Response,
    region: str | None = Query(
        default=None,
        description="Optional ISO region override for watch providers; defaults to user's saved region or DE.",
    ),
    current_user: dict[str, Any] = Depends(get_current_user),
    store: UserStore = Depends(get_user_store),
    predictor: BasePredictor = Depends(get_predictor),
):
    resolved_region = _resolve_region(
        region if region is not None else current_user.get("streaming_region", DEFAULT_REGION)
    )
    title = _resolve_movie_title(request.movie_id, request.title, predictor)
    try:
        saved, created = store.add_to_watchlist(current_user["id"], request.movie_id, title)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except (OSError, sqlite3.Error) as exc:
        raise _db_unavailable(exc) from exc

    response.status_code = status.HTTP_201_CREATED if created else status.HTTP_200_OK
    return _enrich_watchlist_item(saved, region=resolved_region, predictor=predictor)


@app.delete(
    "/watchlist/{movie_id}",
    tags=["Watchlist"],
    summary="Remove a movie from the authenticated user's watchlist",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_watchlist_item(
    movie_id: int = FastPath(..., gt=0, description="Movie ID to remove from watchlist"),
    current_user: dict[str, Any] = Depends(get_current_user),
    store: UserStore = Depends(get_user_store),
):
    try:
        removed = store.remove_from_watchlist(current_user["id"], movie_id)
    except (OSError, sqlite3.Error) as exc:
        raise _db_unavailable(exc) from exc
    if not removed:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Movie {movie_id} is not in your watchlist.",
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.post(
    "/recommend",
    response_model=RecommendationResponse,
    tags=["Recommendations"],
    summary="Get movie recommendations for a user",
    description="Accepts a user ID and top_k limit, returning structured movie recommendations.",
    status_code=status.HTTP_200_OK,
)
def recommend(
    request: RecommendationRequest,
    predictor: BasePredictor = Depends(get_predictor),
    current_user: dict[str, Any] | None = Depends(get_optional_current_user),
):
    resolved_region = _resolve_region(request.region)
    watched_ids = (
        {int(item["movie_id"]) for item in current_user["ratings"]}
        | {int(item["movie_id"]) for item in current_user.get("watchlist", [])}
        if current_user is not None
        else set()
    )
    fetch_k = request.top_k + len(watched_ids) if watched_ids else request.top_k

    predict_kwargs: dict[str, Any] = {"user_id": request.user_id, "top_k": fetch_k}
    if request.genres:
        predict_kwargs["genres"] = request.genres
    if request.region is not None or request.providers:
        predict_kwargs["region"] = resolved_region
        predict_kwargs["providers"] = request.providers

    try:
        try:
            recommendations_raw = predictor.predict(**predict_kwargs)
        except TypeError:
            predict_kwargs.pop("region", None)
            predict_kwargs.pop("providers", None)
            try:
                recommendations_raw = predictor.predict(**predict_kwargs)
            except TypeError:
                predict_kwargs.pop("genres", None)
                recommendations_raw = predictor.predict(**predict_kwargs)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    if watched_ids:
        recommendations_raw = [
            rec for rec in recommendations_raw if int(rec["movie_id"]) not in watched_ids
        ][: request.top_k]

    recommendations = [
        _to_movie_recommendation(rec, predictor=predictor, region=resolved_region)
        for rec in recommendations_raw
    ]
    return RecommendationResponse(
        user_id=request.user_id,
        recommendations=recommendations,
        model_version=getattr(predictor, "model_version", "fallback"),
        using_fallback=bool(getattr(predictor, "using_fallback", False)),
    )


@app.get(
    "/recommend/me",
    response_model=NewUserRecommendationResponse,
    tags=["Recommendations"],
    summary="Get personalized recommendations for the authenticated user",
    description=(
        "Computes recommendations from the authenticated user's persisted genres and ratings "
        "in the database, automatically excluding already-rated and watchlisted movies."
    ),
    status_code=status.HTTP_200_OK,
)
def recommend_for_me(
    top_k: int = Query(5, ge=1, le=20, description="Number of recommendations to return (1-20)"),
    genres: list[str] | None = Query(
        default=None,
        description="Optional genre override; defaults to the user's saved genres.",
    ),
    region: str | None = Query(
        default=None,
        description="Optional ISO region override; defaults to the user's saved region (or DE).",
    ),
    providers: list[str] | None = Query(
        default=None,
        description="Optional streaming providers override; defaults to the user's saved subscriptions.",
    ),
    current_user: dict[str, Any] = Depends(get_current_user),
    predictor: BasePredictor = Depends(get_predictor),
):
    model_predictor = _require_catalog_predictor(predictor)
    resolved_region = _resolve_region(
        region if region is not None else current_user.get("streaming_region", DEFAULT_REGION)
    )
    selected_genres = list(genres) if genres else list(current_user["genres"])
    selected_providers = (
        list(providers)
        if providers is not None
        else list(current_user.get("streaming_providers", []))
    )
    saved_ratings = {int(item["movie_id"]): int(item["rating"]) for item in current_user["ratings"]}
    watchlist_ids = {int(item["movie_id"]) for item in current_user.get("watchlist", [])}

    try:
        try:
            recommendations_raw = model_predictor.recommend_new_user(
                genres=selected_genres,
                ratings=saved_ratings,
                top_k=top_k,
                region=resolved_region,
                providers=selected_providers,
                exclude_movie_ids=watchlist_ids,
            )
        except TypeError:
            recommendations_raw = model_predictor.recommend_new_user(
                genres=selected_genres,
                ratings=saved_ratings,
                top_k=top_k,
                region=resolved_region,
                providers=selected_providers,
            )
            if watchlist_ids:
                recommendations_raw = [
                    rec for rec in recommendations_raw if int(rec["movie_id"]) not in watchlist_ids
                ]
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    return NewUserRecommendationResponse(
        recommendations=[
            _to_movie_recommendation(rec, predictor=model_predictor, region=resolved_region)
            for rec in recommendations_raw
        ],
        model_version=model_predictor.model_version,
        using_fallback=False,
    )


@app.get(
    "/recommend/{user_id}",
    response_model=RecommendationResponse,
    tags=["Recommendations"],
    summary="Get movie recommendations via GET",
    description="Convenience GET endpoint to fetch recommendations by user_id path parameter and top_k query parameter.",
    status_code=status.HTTP_200_OK,
)
def recommend_get(
    user_id: int = FastPath(
        ..., gt=0, description="The user ID requesting recommendations (positive integer)"
    ),
    top_k: int = Query(10, ge=1, le=100, description="Number of recommendations to return (1-100)"),
    genres: list[str] | None = Query(default=None, description="Optional genre filter"),
    region: str | None = Query(default=None, description="Optional ISO region code (default DE)"),
    providers: list[str] | None = Query(
        default=None, description="Optional streaming subscription filter"
    ),
    predictor: BasePredictor = Depends(get_predictor),
    current_user: dict[str, Any] | None = Depends(get_optional_current_user),
):
    request = RecommendationRequest(
        user_id=user_id,
        top_k=top_k,
        genres=genres,
        region=region,
        providers=providers,
    )
    return recommend(request=request, predictor=predictor, current_user=current_user)


@app.get(
    "/catalog/genres",
    response_model=CatalogGenresResponse,
    tags=["Catalog"],
    summary="List available movie genres",
)
def catalog_genres(predictor: BasePredictor = Depends(get_predictor)):
    model_predictor = _require_catalog_predictor(predictor)
    return CatalogGenresResponse(
        genres=model_predictor.genres,
        model_version=model_predictor.model_version,
        catalog_loaded=True,
    )


@app.get(
    "/catalog/options",
    response_model=CatalogOptionsResponse,
    tags=["Catalog"],
    summary="List popular rateable movies for selected genres",
)
def catalog_options(
    genres: list[str] = Query(..., min_length=1, description="Selected genres"),
    per_genre: int = Query(25, ge=1, le=5000, description="Maximum movies per genre"),
    region: str = Query(DEFAULT_REGION, description="ISO region code for watch providers"),
    predictor: BasePredictor = Depends(get_predictor),
):
    resolved_region = _resolve_region(region)
    model_predictor = _require_catalog_predictor(predictor)
    try:
        movies = model_predictor.rating_options(genres=genres, per_genre=per_genre)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    return CatalogOptionsResponse(
        movies=[
            CatalogMovie(
                **movie,
                **_poster_fields(int(movie["movie_id"]), predictor=model_predictor),
                **_metadata_fields(int(movie["movie_id"]), predictor=model_predictor),
                **_watch_provider_field(
                    int(movie["movie_id"]), region=resolved_region, predictor=model_predictor
                ),
            )
            for movie in movies
        ],
        model_version=model_predictor.model_version,
    )


@app.get(
    "/catalog/providers",
    response_model=CatalogProvidersResponse,
    tags=["Catalog"],
    summary="List available streaming subscription providers for a region",
)
def catalog_providers(
    region: str = Query(DEFAULT_REGION, description="ISO-3166-1 alpha-2 region code (e.g. DE, US)"),
    predictor: BasePredictor = Depends(get_predictor),
):
    resolved_region = _resolve_region(region)
    if hasattr(predictor, "list_providers"):
        providers = predictor.list_providers(region=resolved_region)
    else:
        catalog = Path(os.getenv("CATALOG_PATH", "artifacts/movie-catalog.csv"))
        providers_path = Path(
            os.getenv("WATCH_PROVIDERS_PATH", str(catalog.with_name("watch-providers.json")))
        )
        providers = list_region_providers(
            load_watch_providers(providers_path), region=resolved_region
        )
    return CatalogProvidersResponse(
        region=resolved_region,
        providers=providers,
        supported_regions=list(SUPPORTED_REGIONS),
        model_version=getattr(predictor, "model_version", "unknown"),
    )


@app.get(
    "/catalog/search",
    response_model=CatalogSearchResponse,
    tags=["Catalog"],
    summary="Search catalog movies by title, director, actor, genre, keyword, or year",
)
def catalog_search(
    q: str = Query(
        ...,
        min_length=1,
        max_length=100,
        description="Search text matching title, director, actor, genre, keyword, or release year.",
    ),
    limit: int = Query(20, ge=1, le=100, description="Maximum number of results (1-100)"),
    region: str = Query(DEFAULT_REGION, description="ISO region code for watch providers"),
    predictor: BasePredictor = Depends(get_predictor),
):
    resolved_region = _resolve_region(region)
    model_predictor = _require_catalog_predictor(predictor)
    clean_query = q.strip()
    if not clean_query:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Search query must not be blank.",
        )

    movies = model_predictor.search_catalog(query=clean_query, limit=limit)
    return CatalogSearchResponse(
        query=clean_query,
        movies=[
            CatalogMovie(
                **movie,
                **_poster_fields(int(movie["movie_id"]), predictor=model_predictor),
                **_metadata_fields(int(movie["movie_id"]), predictor=model_predictor),
                **_watch_provider_field(
                    int(movie["movie_id"]), region=resolved_region, predictor=model_predictor
                ),
            )
            for movie in movies
        ],
        model_version=model_predictor.model_version,
    )


@app.get(
    "/catalog/movies",
    response_model=CatalogOptionsResponse,
    tags=["Catalog"],
    summary="Fetch catalog metadata and posters for specific movie IDs",
)
def catalog_movies(
    movie_ids: list[int] = Query(
        ...,
        min_length=1,
        max_length=100,
        description="Movie IDs to enrich with catalog metadata and posters.",
    ),
    region: str = Query(DEFAULT_REGION, description="ISO region code for watch providers"),
    predictor: BasePredictor = Depends(get_predictor),
):
    resolved_region = _resolve_region(region)
    if any(mid <= 0 for mid in movie_ids):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="All movie_ids must be positive integers.",
        )

    unique_ids = list(dict.fromkeys(int(mid) for mid in movie_ids))
    catalog = getattr(getattr(predictor, "new_user_recommender", None), "catalog", None)
    movies: list[CatalogMovie] = []
    for movie_id in unique_ids:
        if isinstance(catalog, dict) and movie_id in catalog:
            entry = catalog[movie_id]
            base_movie = {
                "movie_id": movie_id,
                "title": str(entry["title"]),
                "genres": list(entry.get("genres") or []),
                "release_year": entry.get("release_year"),
                "is_new_release": bool(entry.get("is_new_release", False)),
            }
        else:
            base_movie = {
                "movie_id": movie_id,
                "title": _resolve_movie_title(movie_id, None, predictor),
                "genres": [],
                "release_year": None,
                "is_new_release": False,
            }
        movies.append(
            CatalogMovie(
                **base_movie,
                **_poster_fields(movie_id, predictor=predictor),
                **_metadata_fields(movie_id, predictor=predictor),
                **_watch_provider_field(movie_id, region=resolved_region, predictor=predictor),
            )
        )

    return CatalogOptionsResponse(
        movies=movies,
        model_version=getattr(predictor, "model_version", "unknown"),
    )


@app.post(
    "/recommend/new-user",
    response_model=NewUserRecommendationResponse,
    tags=["Recommendations"],
    summary="Get personalized recommendations for a cold-start user",
)
def recommend_new_user(
    request: NewUserRecommendationRequest,
    predictor: BasePredictor = Depends(get_predictor),
):
    resolved_region = _resolve_region(request.region)
    model_predictor = _require_catalog_predictor(predictor)
    try:
        recommendations_raw = model_predictor.recommend_new_user(
            genres=request.genres,
            ratings=request.ratings,
            top_k=request.top_k,
            region=resolved_region,
            providers=request.providers,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    return NewUserRecommendationResponse(
        recommendations=[
            _to_movie_recommendation(rec, predictor=model_predictor, region=resolved_region)
            for rec in recommendations_raw
        ],
        model_version=model_predictor.model_version,
        using_fallback=False,
    )


@app.get(
    "/posters/{movie_id}",
    tags=["Catalog"],
    summary="Fetch poster image for a movie",
)
def get_poster(
    movie_id: int = FastPath(..., gt=0, description="Movie ID"),
):
    poster_path = _posters_dir() / f"{movie_id}.jpg"
    if not poster_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Poster for movie {movie_id} not found.",
        )
    return FileResponse(poster_path, media_type="image/jpeg")
