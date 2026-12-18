from typing import Literal

from pydantic import BaseModel, Field


class RecommendationRequest(BaseModel):
    user_id: int = Field(
        ...,
        gt=0,
        description="The ID of the user requesting recommendations (must be a positive integer).",
        examples=[42],
    )
    top_k: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Number of recommendations to return (between 1 and 100).",
        examples=[5],
    )
    genres: list[str] | None = Field(
        default=None,
        description="Optional genre filter applied when catalog metadata is loaded.",
        examples=[["Action", "Sci-Fi"]],
    )
    region: str | None = Field(
        default=None,
        description="Optional ISO region code for watch-provider filtering and display (default DE).",
        examples=["DE"],
    )
    providers: list[str] | None = Field(
        default=None,
        description="Optional list of streaming subscription names (flatrate/free) to filter by.",
        examples=[["Netflix", "Disney+"]],
    )


class WatchProvidersInfo(BaseModel):
    region: str = Field(..., description="ISO-3166-1 alpha-2 region code.")
    flatrate: list[str] = Field(
        default_factory=list, description="Subscription streaming services."
    )
    free: list[str] = Field(default_factory=list, description="Free or ad-supported services.")
    rent: list[str] = Field(default_factory=list, description="Digital rental storefronts.")
    buy: list[str] = Field(default_factory=list, description="Digital purchase storefronts.")
    link: str | None = Field(
        default=None,
        description="TMDB watch-options URL powered by JustWatch.",
    )


class MovieRecommendation(BaseModel):
    scoring_method: Literal["movie_factors", "genre_estimate"] | None = None
    training_rating_count: int | None = Field(default=None, ge=0)
    movie_id: int = Field(..., description="Unique identifier of the recommended movie.")
    title: str = Field(..., description="Title of the movie.")
    score: float = Field(..., description="Predicted relevance or rating score.")
    genres: list[str] = Field(default_factory=list, description="Movie genres.")
    release_year: int | None = Field(default=None, description="Movie release year.")
    has_poster: bool = Field(default=False, description="Whether a poster image is available.")
    poster_url: str | None = Field(default=None, description="Optional public TMDB thumbnail URL.")
    is_new_release: bool = Field(
        default=False,
        description="True when the movie is a newly imported catalog item scored via genre cold-start.",
    )
    directors: list[str] = Field(default_factory=list, description="Movie director(s).")
    cast: list[str] = Field(default_factory=list, description="Top billed cast members.")
    runtime_minutes: int | None = Field(default=None, description="Runtime in minutes.")
    overview: str | None = Field(default=None, description="Concise movie synopsis.")
    watch_providers: WatchProvidersInfo | None = Field(
        default=None,
        description="Regional JustWatch streaming availability when known.",
    )


class RecommendationResponse(BaseModel):
    user_id: int = Field(..., description="The user ID for whom recommendations were generated.")
    recommendations: list[MovieRecommendation] = Field(
        ..., description="List of recommended movies ordered by score descending."
    )
    model_version: str = Field(..., description="Identifier/version of the serving model.")
    using_fallback: bool = Field(
        default=False,
        description="True when serving fallback recommendations instead of a trained model.",
    )


class HealthResponse(BaseModel):
    ranking_method: Literal["mf", "popularity"] | None = None
    status: str = Field(..., examples=["healthy"])
    model_version: str = Field(..., examples=["movielens-v1"])
    using_fallback: bool = Field(default=False)
    artifact_loaded: bool = Field(default=False)
    catalog_loaded: bool = Field(default=False)
    fallback_reason: str | None = Field(default=None)


class CatalogGenresResponse(BaseModel):
    genres: list[str] = Field(..., description="Available catalog genres.")
    model_version: str = Field(..., description="Identifier/version of the serving model.")
    catalog_loaded: bool = Field(default=True)


class CatalogMovie(BaseModel):
    movie_id: int = Field(..., description="Unique identifier of the movie.")
    title: str = Field(..., description="Title of the movie.")
    genres: list[str] = Field(default_factory=list, description="Movie genres.")
    release_year: int | None = Field(default=None, description="Movie release year.")
    has_poster: bool = Field(default=False)
    poster_url: str | None = Field(default=None, description="Optional public TMDB thumbnail URL.")
    is_new_release: bool = Field(default=False)
    directors: list[str] = Field(default_factory=list)
    cast: list[str] = Field(default_factory=list)
    runtime_minutes: int | None = Field(default=None)
    overview: str | None = Field(default=None)
    watch_providers: WatchProvidersInfo | None = Field(default=None)


class CatalogOptionsResponse(BaseModel):
    movies: list[CatalogMovie] = Field(
        ..., description="Popular movies matching the selected genres for onboarding ratings."
    )
    model_version: str = Field(..., description="Identifier/version of the serving model.")


class CatalogSearchResponse(BaseModel):
    query: str = Field(..., description="Normalized search query executed against the catalog.")
    movies: list[CatalogMovie] = Field(
        default_factory=list,
        description="Catalog movies matching title, director, actor, genre, keyword, or year.",
    )
    model_version: str = Field(..., description="Identifier/version of the serving model.")


class CatalogProvidersResponse(BaseModel):
    region: str = Field(..., description="ISO-3166-1 alpha-2 region code.")
    providers: list[str] = Field(
        default_factory=list,
        description="Sorted canonical subscription/free streaming providers available in the region.",
    )
    supported_regions: list[str] = Field(
        default_factory=list,
        description="All supported ISO region codes.",
    )
    model_version: str = Field(..., description="Identifier/version of the serving model.")


class NewUserRecommendationRequest(BaseModel):
    genres: list[str] = Field(
        ...,
        min_length=1,
        description="Favorite genres selected by the new user.",
        examples=[["Action", "Sci-Fi"]],
    )
    ratings: dict[int, int] = Field(
        ...,
        description="Mapping from movie_id to integer rating (1-5), at least 3 movies.",
        examples=[{1: 5, 260: 4, 2571: 5}],
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of recommendations to return (between 1 and 20).",
        examples=[5],
    )
    region: str | None = Field(
        default=None,
        description="Optional ISO region code for watch-provider filtering and display (default DE).",
        examples=["DE"],
    )
    providers: list[str] | None = Field(
        default=None,
        description="Optional streaming services (flatrate/free) to filter by before taking top_k.",
        examples=[["Netflix", "Disney+"]],
    )


class NewUserRecommendationResponse(BaseModel):
    recommendations: list[MovieRecommendation] = Field(
        ..., description="List of recommended movies ordered by score descending."
    )
    model_version: str = Field(..., description="Identifier/version of the serving model.")
    using_fallback: bool = Field(default=False)


class AuthRegisterRequest(BaseModel):
    username: str = Field(
        ...,
        min_length=2,
        max_length=64,
        description="Desired username (2-64 characters).",
    )
    password: str = Field(
        ...,
        min_length=12,
        description="Account password (at least 12 characters).",
    )


class AuthLoginRequest(BaseModel):
    username: str = Field(..., min_length=1, description="Account username.")
    password: str = Field(..., min_length=1, description="Account password.")


class SavedRating(BaseModel):
    movie_id: int = Field(..., gt=0, description="Unique identifier of the rated movie.")
    title: str = Field(..., description="Title of the rated movie.")
    rating: int = Field(..., ge=1, le=5, description="User rating from 1 to 5.")
    predicted_rating: float | None = Field(
        default=None,
        description="Model prediction shown before the user rated the movie, if available.",
    )
    updated_at: str = Field(..., description="UTC ISO-8601 timestamp of the last rating update.")


class SavedWatchlistItem(BaseModel):
    movie_id: int = Field(..., gt=0, description="Unique identifier of the saved movie.")
    title: str = Field(..., description="Title of the saved movie.")
    added_at: str = Field(..., description="UTC ISO-8601 timestamp when saved to watchlist.")


class UserProfileResponse(BaseModel):
    id: int = Field(..., gt=0, description="Internal unique user ID.")
    username: str = Field(..., description="Normalized account username.")
    genres: list[str] = Field(default_factory=list, description="Saved favorite genres.")
    streaming_region: str = Field(
        default="DE",
        description="Saved ISO-3166-1 alpha-2 streaming region.",
    )
    streaming_providers: list[str] = Field(
        default_factory=list,
        description="Saved streaming subscription services.",
    )
    ratings: list[SavedRating] = Field(default_factory=list, description="User's saved ratings.")
    watchlist: list[SavedWatchlistItem] = Field(
        default_factory=list,
        description="Movies saved to the user's watchlist, newest first.",
    )


class AuthResponse(BaseModel):
    access_token: str = Field(..., description="Bearer access token for authenticated requests.")
    token_type: str = Field(default="bearer", description="Authentication token scheme.")
    user: UserProfileResponse = Field(..., description="Authenticated user profile.")


class GenresUpdateRequest(BaseModel):
    genres: list[str] = Field(default_factory=list, description="Selected favorite genres.")


class GenresResponse(BaseModel):
    genres: list[str] = Field(default_factory=list, description="Saved favorite genres.")


class StreamingPreferencesUpdateRequest(BaseModel):
    region: str = Field(default="DE", description="Preferred ISO-3166-1 alpha-2 streaming region.")
    providers: list[str] = Field(
        default_factory=list,
        description="Selected streaming subscription services.",
    )


class StreamingPreferencesResponse(BaseModel):
    region: str = Field(..., description="Saved ISO-3166-1 alpha-2 streaming region.")
    providers: list[str] = Field(
        default_factory=list,
        description="Saved streaming subscription services.",
    )


class RatingCreateRequest(BaseModel):
    movie_id: int = Field(..., gt=0, description="Movie ID to rate.")
    rating: int = Field(..., ge=1, le=5, description="Integer rating from 1 to 5.")
    title: str | None = Field(default=None, description="Optional movie title.")
    predicted_rating: float | None = Field(
        default=None,
        allow_inf_nan=False,
        description="Optional predicted score shown before rating.",
    )


class RatingUpdateRequest(BaseModel):
    rating: int = Field(..., ge=1, le=5, description="Updated integer rating from 1 to 5.")
    title: str | None = Field(default=None, description="Optional updated movie title.")
    predicted_rating: float | None = Field(
        default=None,
        allow_inf_nan=False,
        description="Optional predicted score associated with the rating.",
    )


class RatingsListResponse(BaseModel):
    ratings: list[SavedRating] = Field(
        default_factory=list,
        description="All movies rated by the authenticated user.",
    )


class WatchlistCreateRequest(BaseModel):
    movie_id: int = Field(..., gt=0, description="Movie ID to add to watchlist.")
    title: str | None = Field(
        default=None,
        description="Optional movie title; resolved from catalog when omitted.",
    )


class WatchlistItemResponse(BaseModel):
    movie_id: int = Field(..., gt=0, description="Unique identifier of the movie.")
    title: str = Field(..., description="Title of the movie.")
    added_at: str = Field(..., description="UTC ISO-8601 timestamp when saved to watchlist.")
    genres: list[str] = Field(default_factory=list, description="Movie genres.")
    release_year: int | None = Field(default=None, description="Movie release year.")
    has_poster: bool = Field(default=False)
    poster_url: str | None = Field(default=None, description="Optional public TMDB thumbnail URL.")
    is_new_release: bool = Field(default=False)
    directors: list[str] = Field(default_factory=list)
    cast: list[str] = Field(default_factory=list)
    runtime_minutes: int | None = Field(default=None)
    overview: str | None = Field(default=None)
    watch_providers: WatchProvidersInfo | None = Field(default=None)


class WatchlistResponse(BaseModel):
    items: list[WatchlistItemResponse] = Field(
        default_factory=list,
        description="Movies saved to the authenticated user's watchlist, newest first.",
    )
    count: int = Field(default=0, ge=0, description="Total number of saved watchlist items.")
