from __future__ import annotations

import re
import warnings
from io import BytesIO
from typing import Any

import requests
from PIL import Image, UnidentifiedImageError


class APIError(Exception):
    """Raised when communicating with the recommender FastAPI service fails."""

    def __init__(self, detail: str, status_code: int | None = None) -> None:
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code


def _extract_error_detail(response: requests.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        text = response.text.strip()
        return text or f"Backend returned HTTP {response.status_code}."

    detail = payload.get("detail")
    if isinstance(detail, str):
        return detail
    if isinstance(detail, list) and detail:
        messages = []
        for err in detail:
            if isinstance(err, dict):
                loc = ".".join(str(part) for part in err.get("loc", []))
                msg = err.get("msg", "Invalid input")
                messages.append(f"{loc}: {msg}" if loc else str(msg))
            else:
                messages.append(str(err))
        return "; ".join(messages)
    return f"Backend returned HTTP {response.status_code}."


class RecommenderAPIClient:
    """HTTP client encapsulating communication with the FastAPI recommender backend."""

    def __init__(
        self,
        base_url: str,
        timeout: float = 10.0,
        session: requests.Session | None = None,
        token: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = session or requests.Session()
        self.token = token

    def _request(
        self,
        method: str,
        path: str,
        *,
        json: dict[str, Any] | None = None,
        params: dict[str, Any] | list[tuple[str, Any]] | None = None,
        require_auth: bool = False,
    ) -> requests.Response:
        url = f"{self.base_url}{path}"
        request_kwargs: dict[str, Any] = {
            "json": json,
            "params": params,
            "timeout": self.timeout,
        }
        if self.token:
            request_kwargs["headers"] = {"Authorization": f"Bearer {self.token}"}
        elif require_auth:
            raise APIError("Authentication required.", status_code=401)

        try:
            response = self.session.request(method, url, **request_kwargs)
        except requests.exceptions.Timeout as exc:
            raise APIError(f"Request to {url} timed out after {self.timeout}s.") from exc
        except requests.exceptions.ConnectionError as exc:
            raise APIError(f"Could not connect to backend at {self.base_url}.") from exc
        except requests.exceptions.RequestException as exc:
            raise APIError(f"HTTP request failed: {exc}") from exc

        if response.status_code >= 400:
            raise APIError(
                _extract_error_detail(response),
                status_code=response.status_code,
            )
        return response

    def get_health(self) -> dict[str, Any]:
        return self._request("GET", "/health").json()

    def register(self, username: str, password: str) -> dict[str, Any]:
        return self._request(
            "POST",
            "/auth/register",
            json={"username": username, "password": password},
        ).json()

    def login(self, username: str, password: str) -> dict[str, Any]:
        return self._request(
            "POST",
            "/auth/login",
            json={"username": username, "password": password},
        ).json()

    def logout(self) -> None:
        self._request("POST", "/auth/logout", require_auth=True)

    def get_me(self) -> dict[str, Any]:
        return self._request("GET", "/auth/me", require_auth=True).json()

    def update_genres(self, genres: list[str]) -> dict[str, Any]:
        return self._request(
            "PUT",
            "/auth/me/genres",
            json={"genres": list(genres)},
            require_auth=True,
        ).json()

    def update_streaming_preferences(
        self,
        region: str,
        providers: list[str],
    ) -> dict[str, Any]:
        return self._request(
            "PUT",
            "/auth/me/streaming",
            json={"region": region, "providers": list(providers)},
            require_auth=True,
        ).json()

    def get_my_ratings(self) -> dict[str, Any]:
        return self._request("GET", "/ratings/me", require_auth=True).json()

    def save_rating(
        self,
        movie_id: int,
        rating: int,
        title: str | None = None,
        predicted_rating: float | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"movie_id": int(movie_id), "rating": int(rating)}
        if title is not None:
            payload["title"] = title
        if predicted_rating is not None:
            payload["predicted_rating"] = float(predicted_rating)
        return self._request("POST", "/ratings", json=payload, require_auth=True).json()

    def update_rating(
        self,
        movie_id: int,
        rating: int,
        title: str | None = None,
        predicted_rating: float | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"rating": int(rating)}
        if title is not None:
            payload["title"] = title
        if predicted_rating is not None:
            payload["predicted_rating"] = float(predicted_rating)
        return self._request(
            "PUT",
            f"/ratings/{int(movie_id)}",
            json=payload,
            require_auth=True,
        ).json()

    def delete_rating(self, movie_id: int) -> dict[str, Any]:
        return self._request(
            "DELETE",
            f"/ratings/{int(movie_id)}",
            require_auth=True,
        ).json()

    def get_watchlist(self, region: str | None = None) -> dict[str, Any]:
        params = {"region": region} if region is not None else None
        return self._request("GET", "/watchlist", params=params, require_auth=True).json()

    def add_to_watchlist(
        self,
        movie_id: int,
        title: str | None = None,
        region: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"movie_id": int(movie_id)}
        if title is not None:
            payload["title"] = title
        params = {"region": region} if region is not None else None
        return self._request(
            "POST",
            "/watchlist",
            json=payload,
            params=params,
            require_auth=True,
        ).json()

    def remove_from_watchlist(self, movie_id: int) -> None:
        self._request(
            "DELETE",
            f"/watchlist/{int(movie_id)}",
            require_auth=True,
        )

    def recommend_for_user(
        self,
        user_id: int,
        top_k: int = 5,
        genres: list[str] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"user_id": int(user_id), "top_k": int(top_k)}
        if genres:
            payload["genres"] = list(genres)
        return self._request("POST", "/recommend", json=payload).json()

    def recommend_for_me(
        self,
        top_k: int = 5,
        genres: list[str] | None = None,
        region: str | None = None,
        providers: list[str] | None = None,
    ) -> dict[str, Any]:
        params: list[tuple[str, Any]] = [("top_k", int(top_k))]
        if genres:
            params.extend(("genres", genre) for genre in genres)
        if region is not None:
            params.append(("region", region))
        if providers is not None:
            params.extend(("providers", provider) for provider in providers)
        return self._request(
            "GET",
            "/recommend/me",
            params=params,
            require_auth=True,
        ).json()

    def get_genres(self) -> dict[str, Any]:
        return self._request("GET", "/catalog/genres").json()

    def get_rating_options(
        self,
        genres: list[str],
        per_genre: int = 25,
        region: str | None = None,
    ) -> dict[str, Any]:
        params: list[tuple[str, Any]] = [("genres", genre) for genre in genres]
        params.append(("per_genre", int(per_genre)))
        if region is not None:
            params.append(("region", region))
        return self._request("GET", "/catalog/options", params=params).json()

    def search_catalog(
        self,
        query: str,
        limit: int = 20,
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            "/catalog/search",
            params={"q": query.strip(), "limit": int(limit)},
        ).json()

    def get_providers(self, region: str = "DE") -> dict[str, Any]:
        return self._request(
            "GET",
            "/catalog/providers",
            params={"region": region},
        ).json()

    def get_catalog_movies(
        self,
        movie_ids: list[int],
        region: str = "DE",
    ) -> dict[str, Any]:
        params: list[tuple[str, Any]] = [("movie_ids", int(movie_id)) for movie_id in movie_ids]
        params.append(("region", region))
        return self._request("GET", "/catalog/movies", params=params).json()

    def recommend_new_user(
        self,
        genres: list[str],
        ratings: dict[int, int],
        top_k: int = 5,
        region: str | None = None,
        providers: list[str] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "genres": list(genres),
            "ratings": {str(int(movie_id)): int(rating) for movie_id, rating in ratings.items()},
            "top_k": int(top_k),
        }
        if region is not None:
            payload["region"] = region
        if providers is not None:
            payload["providers"] = list(providers)
        return self._request("POST", "/recommend/new-user", json=payload).json()

    def get_poster_bytes(self, movie_id: int, poster_url: str | None = None) -> bytes | None:
        """Fetch and decode optional art so HTTP/HTML/corrupt images cannot break a card."""
        url = f"{self.base_url}/posters/{int(movie_id)}"
        if poster_url:
            # Only the catalog's fixed TMDB thumbnail CDN is a valid external source.
            if not re.fullmatch(
                r"https://image\.tmdb\.org/t/p/w185/[A-Za-z0-9]+\.(?:jpg|png)", poster_url
            ):
                return None
            url = poster_url
        try:
            response = self.session.request("GET", url, timeout=min(self.timeout, 3.0))
            if response.status_code != 200 or len(response.content) > 5_000_000:
                return None
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(BytesIO(response.content)) as image:
                    if image.format not in {"JPEG", "PNG"}:
                        return None
                    image.verify()
                # Fully decode as well: truncated JPEGs can pass verify().
                with Image.open(BytesIO(response.content)) as image:
                    image.load()
        except (
            requests.exceptions.RequestException,
            OSError,
            ValueError,
            SyntaxError,
            UnidentifiedImageError,
            Image.DecompressionBombError,
            Image.DecompressionBombWarning,
        ):
            return None
        return response.content
