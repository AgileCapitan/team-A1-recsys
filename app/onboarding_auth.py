from __future__ import annotations

import json
import os
from html import escape
from pathlib import Path
from typing import Any

import streamlit as st

try:
    from app.api_client import APIError, RecommenderAPIClient
except ModuleNotFoundError:  # When launched directly from app/
    from api_client import APIError, RecommenderAPIClient

RATINGS_KEY = "onboarding_saved_ratings"
GENRES_KEY = "onboarding_genres"
WATCHLIST_KEY = "onboarding_watchlist"
STREAMING_REGION_KEY = "onboarding_streaming_region"
STREAMING_PROVIDERS_KEY = "onboarding_streaming_providers"
AUTH_KEY = "auth_username"
AUTH_TOKEN_KEY = "auth_token"

_LOGIN_MOSAIC_FALLBACK_IDS = (
    "tt0111161",
    "tt0068646",
    "tt0468569",
    "tt0110912",
    "tt0133093",
    "tt0167260",
    "tt0137523",
    "tt0109830",
    "tt0120737",
    "tt0080684",
    "tt0099685",
    "tt0102926",
)


def _login_mosaic_posters() -> list[tuple[str, str]]:
    """Return curated poster URLs from bundled top-rated artwork metadata."""
    assets_dir = Path(__file__).parent / "assets"
    posters: list[tuple[str, str]] = []
    try:
        top_rated = json.loads((assets_dir / "top-rated.json").read_text(encoding="utf-8"))
        artwork_ids = json.loads(
            (assets_dir / "movie-artwork-ids.json").read_text(encoding="utf-8")
        )
        for movie in top_rated.get("movies", []):
            match = artwork_ids.get(str(movie.get("movie_id")))
            if match and len(match) >= 2:
                imdb_num = str(match[1]).strip()
                title = str(movie.get("title") or "")
                posters.append(
                    (f"https://images.metahub.space/poster/medium/tt{imdb_num}/img", title)
                )
            if len(posters) >= 12:
                break
    except (OSError, ValueError, TypeError):
        posters = []

    if len(posters) < 12:
        existing_urls = {url for url, _ in posters}
        for imdb_id in _LOGIN_MOSAIC_FALLBACK_IDS:
            url = f"https://images.metahub.space/poster/medium/{imdb_id}/img"
            if url not in existing_urls:
                posters.append((url, ""))
            if len(posters) >= 12:
                break
    return posters[:12]


def _render_login_showcase_panel() -> None:
    tiles = []
    for index, (url, title) in enumerate(_login_mosaic_posters()):
        hue = (index * 47 + 24) % 360
        safe_url = escape(url, quote=True)
        safe_title = escape(title, quote=True)
        tiles.append(
            f'<div class="auth-mosaic-tile" style="--h:{hue}">'
            f'<img src="{safe_url}" alt="{safe_title}" loading="lazy" '
            f"onerror=\"this.style.display='none'\" />"
            f"</div>"
        )
    st.html(
        f"""
        <section class="auth-showcase" aria-label="Movie Recommender highlights">
          <div class="auth-mosaic" aria-hidden="true">{"".join(tiles)}</div>
          <div class="auth-showcase-scrim" aria-hidden="true"></div>
          <div class="auth-showcase-content">
            <div class="auth-pill">
              <div class="auth-pill-icon" aria-hidden="true">★</div>
              <div>
                <strong>Personalized Predicted Ratings</strong>
                <span>Matrix factorization scores calibrated to your 1–5 star diary</span>
              </div>
            </div>
            <div class="auth-pill">
              <div class="auth-pill-icon" aria-hidden="true">▶</div>
              <div>
                <strong>Filter by Your Streaming Subscriptions</strong>
                <span>See what is streaming on Netflix, Prime Video, Disney+ &amp; more</span>
              </div>
            </div>
            <div class="auth-pill">
              <div class="auth-pill-icon" aria-hidden="true">✓</div>
              <div>
                <strong>Save to Watchlist in One Click</strong>
                <span>Keep track of movies to watch next across desktop and mobile</span>
              </div>
            </div>
          </div>
        </section>
        """
    )


def get_backend_url() -> str:
    return os.getenv("API_URL", "http://localhost:8000")


def get_api_client(
    *,
    base_url: str | None = None,
    token: str | None = None,
) -> RecommenderAPIClient:
    resolved_url = base_url or get_backend_url()
    resolved_token = token if token is not None else st.session_state.get(AUTH_TOKEN_KEY)
    return RecommenderAPIClient(resolved_url, token=resolved_token)


def ratings_list_to_map(items: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    mapped: dict[int, dict[str, Any]] = {}
    for item in items:
        movie_id = int(item["movie_id"])
        entry: dict[str, Any] = {
            "title": str(item["title"]),
            "rating": int(item["rating"]),
        }
        if item.get("predicted_rating") is not None:
            entry["predicted_rating"] = float(item["predicted_rating"])
        mapped[movie_id] = entry
    return mapped


def watchlist_list_to_map(items: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    mapped: dict[int, dict[str, Any]] = {}
    for item in items:
        movie_id = int(item["movie_id"])
        mapped[movie_id] = {
            "movie_id": movie_id,
            "title": str(item["title"]),
            "added_at": str(item.get("added_at", "")),
        }
    return mapped


def save_genres(
    genres: list[str],
    *,
    client: RecommenderAPIClient | None = None,
) -> list[str]:
    api = client or get_api_client()
    response = api.update_genres(genres)
    return list(response.get("genres", genres))


def save_streaming_preferences(
    region: str,
    providers: list[str],
    *,
    client: RecommenderAPIClient | None = None,
) -> tuple[str, list[str]]:
    api = client or get_api_client()
    response = api.update_streaming_preferences(region, providers)
    return (
        str(response.get("region", region)),
        list(response.get("providers", providers)),
    )


def save_rating(
    movie_id: int,
    rating: int,
    title: str,
    *,
    predicted_rating: float | None = None,
    client: RecommenderAPIClient | None = None,
) -> dict[str, Any]:
    api = client or get_api_client()
    saved = api.save_rating(
        movie_id=movie_id,
        rating=rating,
        title=title,
        predicted_rating=predicted_rating,
    )
    entry: dict[str, Any] = {
        "title": str(saved["title"]),
        "rating": int(saved["rating"]),
    }
    if saved.get("predicted_rating") is not None:
        entry["predicted_rating"] = float(saved["predicted_rating"])
    return entry


def update_rating(
    movie_id: int,
    rating: int,
    *,
    title: str | None = None,
    predicted_rating: float | None = None,
    client: RecommenderAPIClient | None = None,
) -> dict[str, Any]:
    api = client or get_api_client()
    updated = api.update_rating(
        movie_id=movie_id,
        rating=rating,
        title=title,
        predicted_rating=predicted_rating,
    )
    entry: dict[str, Any] = {
        "title": str(updated["title"]),
        "rating": int(updated["rating"]),
    }
    if updated.get("predicted_rating") is not None:
        entry["predicted_rating"] = float(updated["predicted_rating"])
    return entry


def delete_rating(
    movie_id: int,
    *,
    client: RecommenderAPIClient | None = None,
) -> dict[int, dict[str, Any]]:
    """Delete a single saved rating via FastAPI and return the remaining ratings map."""
    api = client or get_api_client()
    response = api.delete_rating(movie_id)
    return ratings_list_to_map(response.get("ratings", []))


def add_to_watchlist(
    movie_id: int,
    title: str | None = None,
    *,
    region: str | None = None,
    client: RecommenderAPIClient | None = None,
) -> dict[str, Any]:
    api = client or get_api_client()
    return api.add_to_watchlist(movie_id, title=title, region=region)


def remove_from_watchlist(
    movie_id: int,
    *,
    client: RecommenderAPIClient | None = None,
) -> None:
    api = client or get_api_client()
    api.remove_from_watchlist(movie_id)


def clear_onboarding_state() -> None:
    for key in list(st.session_state):
        if key.startswith("onboarding_"):
            del st.session_state[key]


def sign_in(
    username: str,
    token: str,
    genres: list[str],
    ratings: dict[int, dict[str, Any]],
    streaming_region: str = "DE",
    streaming_providers: list[str] | None = None,
    watchlist: dict[int, dict[str, Any]] | None = None,
) -> None:
    clear_onboarding_state()
    st.session_state[AUTH_KEY] = username
    st.session_state[AUTH_TOKEN_KEY] = token
    st.session_state[GENRES_KEY] = list(genres)
    st.session_state[RATINGS_KEY] = dict(ratings)
    st.session_state[WATCHLIST_KEY] = dict(watchlist or {})
    st.session_state[STREAMING_REGION_KEY] = streaming_region or "DE"
    st.session_state[STREAMING_PROVIDERS_KEY] = list(streaming_providers or [])
    st.rerun()


def sign_out(client: RecommenderAPIClient | None = None, *, revoke: bool = True) -> None:
    token = st.session_state.get(AUTH_TOKEN_KEY)
    if revoke and token:
        api = client or get_api_client(token=token)
        try:
            api.logout()
        except APIError:
            pass
    clear_onboarding_state()
    st.session_state.pop(AUTH_KEY, None)
    st.session_state.pop(AUTH_TOKEN_KEY, None)


def _apply_auth_response(response: dict[str, Any]) -> None:
    user = response["user"]
    sign_in(
        user["username"],
        response["access_token"],
        user.get("genres", []),
        ratings_list_to_map(user.get("ratings", [])),
        streaming_region=str(user.get("streaming_region") or "DE"),
        streaming_providers=list(user.get("streaming_providers") or []),
        watchlist=watchlist_list_to_map(user.get("watchlist", [])),
    )


def render_auth_gate(client: RecommenderAPIClient | None = None) -> bool:
    username = st.session_state.get(AUTH_KEY)
    token = st.session_state.get(AUTH_TOKEN_KEY)
    if username and token:
        safe_user = escape(str(username))
        initial = escape(str(username).strip()[:1].upper() or "U")
        with st.container(key="editorial_topbar"):
            brand_col, user_col, logout_col = st.columns([5, 3, 1.3], vertical_alignment="center")
            brand_col.html(
                '<div class="editorial-brand">'
                '<span class="editorial-brand-mark" aria-hidden="true">M</span>'
                '<span class="editorial-brand-name">Movie Recommender</span>'
                "</div>"
            )
            user_col.html(
                '<div class="editorial-user-pill">'
                f'<span class="editorial-avatar" aria-hidden="true">{initial}</span>'
                f"<span>Signed in as <strong>{safe_user}</strong></span>"
                "</div>"
            )
            with logout_col:
                st.button("Log out", on_click=sign_out, use_container_width=True)
        return True

    api = client or get_api_client(token="")
    left_col, right_col = st.columns([5, 6], gap="large", vertical_alignment="center")

    with left_col:
        with st.container(key="auth_card"):
            st.html(
                """
                <div class="auth-brand">
                  <span class="editorial-brand-mark" aria-hidden="true">M</span>
                  <h1>Movie Recommender</h1>
                </div>
                <p class="auth-tagline">
                  Personal film picks tailored to your ratings — complete with live streaming
                  availability and your personal watchlist.
                </p>
                """
            )
            login_tab, register_tab = st.tabs(["Log in", "Create account"])

            with login_tab:
                with st.form("auth_login"):
                    login_name = st.text_input("Username", placeholder="Enter your username")
                    login_password = st.text_input(
                        "Password", type="password", placeholder="Enter your password"
                    )
                    submitted = st.form_submit_button(
                        "Log in", type="primary", use_container_width=True
                    )

                if submitted:
                    if not login_name.strip() or not login_password:
                        st.error("Invalid username or password.")
                    else:
                        try:
                            response = api.login(login_name.strip().casefold(), login_password)
                        except APIError as error:
                            if error.status_code == 401:
                                st.error("Invalid username or password.")
                            else:
                                st.error("The authentication service is unavailable.")
                        else:
                            _apply_auth_response(response)

            with register_tab:
                with st.form("auth_register"):
                    register_name = st.text_input(
                        "Choose a username", placeholder="2–64 characters"
                    )
                    register_password = st.text_input(
                        "Choose a password", type="password", placeholder="At least 12 characters"
                    )
                    confirmation = st.text_input(
                        "Confirm password", type="password", placeholder="Repeat your password"
                    )
                    submitted = st.form_submit_button(
                        "Create account", type="primary", use_container_width=True
                    )

                if submitted:
                    normalized = register_name.strip().casefold()
                    if not 2 <= len(normalized) <= 64:
                        st.warning("Use a username between 2 and 64 characters.")
                    elif len(register_password) < 12:
                        st.warning("Use a password with at least 12 characters.")
                    elif register_password != confirmation:
                        st.warning("The passwords do not match.")
                    else:
                        try:
                            response = api.register(normalized, register_password)
                        except APIError as error:
                            if error.status_code == 409:
                                st.error("That username is already in use.")
                            elif error.status_code == 422:
                                st.warning(error.detail)
                            else:
                                st.error("The authentication service is unavailable.")
                        else:
                            _apply_auth_response(response)

            st.html('<p class="auth-footnote">Powered by MovieLens · TMDB · JustWatch</p>')

    with right_col:
        _render_login_showcase_panel()

    return False
