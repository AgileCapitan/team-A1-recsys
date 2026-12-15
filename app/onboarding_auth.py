from __future__ import annotations

import os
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
        with st.sidebar:
            st.write(f"Signed in as {username}")
            st.button("Log out", on_click=sign_out)
        return True

    api = client or get_api_client(token="")
    st.title("Movie Recommender")
    login_tab, register_tab = st.tabs(["Log in", "Create account"])

    with login_tab:
        with st.form("auth_login"):
            login_name = st.text_input("Username")
            login_password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Log in")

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
            register_name = st.text_input("Choose a username")
            register_password = st.text_input("Choose a password", type="password")
            confirmation = st.text_input("Confirm password", type="password")
            submitted = st.form_submit_button("Create account")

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

    return False
