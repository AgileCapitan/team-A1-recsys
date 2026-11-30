from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

import streamlit as st

try:
    from app.api_client import APIError, RecommenderAPIClient
    from app.onboarding_auth import (
        GENRES_KEY,
        RATINGS_KEY,
        delete_rating,
        render_auth_gate,
        save_profile,
    )
except ModuleNotFoundError:  # When launched directly from app/
    from api_client import APIError, RecommenderAPIClient
    from onboarding_auth import (
        GENRES_KEY,
        RATINGS_KEY,
        delete_rating,
        render_auth_gate,
        save_profile,
    )

BACKEND_URL = os.getenv("API_URL", "http://localhost:8000")
MIN_RATINGS = 3
RATINGS_PER_BATCH = 10

PAGE_KEY = "onboarding_page"
NEXT_PAGE_KEY = "onboarding_next_page"
GENRE_INPUT_KEY = "onboarding_genre_input"
LIMIT_KEY = "onboarding_recommendation_limit"
PENDING_RATING_KEY = "onboarding_pending_rating"
PAGES = ("Onboarding", "Recommendations", "My Ratings")

PAGE_STYLE = """
<style>
.block-container {
    max-width: 1120px;
    padding-top: 2.75rem;
    padding-bottom: 4rem;
}
[data-testid="stMetric"] {
    border-left: 3px solid #0f766e;
    padding-left: 0.9rem;
    min-height: 5rem;
}
[data-testid="stMetricValue"] {
    font-size: 1.45rem;
}
[data-testid="stMetricValue"] > div {
    white-space: normal;
    overflow-wrap: anywhere;
}
</style>
"""


@st.cache_data(ttl=3600, max_entries=512, show_spinner=False)
def fetch_poster(base_url: str, movie_id: int, poster_url: str | None) -> bytes | None:
    return RecommenderAPIClient(base_url).get_poster_bytes(movie_id, poster_url)


def render_poster(movie: dict[str, Any], client: RecommenderAPIClient):
    """Return a details container even when optional artwork is unavailable."""
    poster = None
    if movie.get("poster_url") or movie.get("has_poster"):
        poster = fetch_poster(client.base_url, int(movie["movie_id"]), movie.get("poster_url"))
    if poster:
        image_column, details = st.columns([1, 5])
        image_column.image(poster, width=95)
        return details
    return st.container()


def render_credits() -> None:
    with st.expander("Credits"):
        st.image(str(Path(__file__).parent / "assets" / "tmdb.svg"), width=130)
        st.write("This product uses the TMDB API but is not endorsed or certified by TMDB.")
        st.markdown("Movie images provided by [TMDB](https://www.themoviedb.org).")


def go_to(page: str) -> None:
    st.session_state[PAGE_KEY] = page


def persist_profile(
    genres: list[str],
    ratings: dict[int, dict[str, Any]],
) -> bool:
    try:
        save_profile(genres, ratings)
    except (OSError, sqlite3.Error):
        st.error("Your changes couldn’t be saved. Please try again.")
        return False

    st.session_state[GENRES_KEY] = list(genres)
    st.session_state[RATINGS_KEY] = ratings
    return True


def delete_saved_rating(movie_id: int) -> bool:
    """Persist removal of a single rated movie and update session state."""
    try:
        remaining = delete_rating(movie_id)
    except (OSError, sqlite3.Error, LookupError):
        st.error("Your changes couldn’t be saved. Please try again.")
        return False

    st.session_state[RATINGS_KEY] = remaining
    st.session_state.pop(f"onboarding_edit_rating:{movie_id}", None)
    st.session_state.pop(PENDING_RATING_KEY, None)
    return True


def update_genres() -> None:
    selected = list(st.session_state[GENRE_INPUT_KEY])
    ratings = st.session_state.get(RATINGS_KEY, {})
    if persist_profile(selected, ratings):
        st.session_state.pop(PENDING_RATING_KEY, None)
    else:
        st.session_state[GENRE_INPUT_KEY] = st.session_state.get(GENRES_KEY, [])


def render_onboarding(
    client: RecommenderAPIClient,
    genres: list[str],
    ratings: dict[int, dict[str, Any]],
) -> None:
    st.title("Set your movie preferences")
    st.write("Choose genres you like, then rate at least three movies you’ve seen.")

    try:
        available = client.get_genres().get("genres", [])
    except APIError as error:
        st.error(f"Could not load genres. {error.detail}")
        return

    if not available:
        st.info("The movie catalog is currently unavailable.")
        return

    st.subheader("Genres")
    if GENRE_INPUT_KEY not in st.session_state:
        st.session_state[GENRE_INPUT_KEY] = [genre for genre in genres if genre in available]

    selected = st.multiselect(
        "Genres you enjoy",
        options=available,
        key=GENRE_INPUT_KEY,
        on_change=update_genres,
        help="Select your favorite first. It appears on your dashboard.",
    )

    st.subheader("Movies you’ve seen")
    st.caption(f"{len(ratings)} movies rated")

    if not selected:
        st.info("Choose at least one genre to see movies you can rate.")
        return

    remaining = RATINGS_PER_BATCH
    try:
        response = client.get_rating_options(genres=selected, per_genre=200)
    except APIError as error:
        st.error(f"Could not load movie choices. {error.detail}")
    else:
        options = {
            int(movie["movie_id"]): movie
            for movie in response.get("movies", [])
            if int(movie["movie_id"]) not in ratings
        }

        if not options:
            st.info("Choose another genre to find more movies to rate.")
        else:
            batch = f"{len(ratings)}:" + "|".join(sorted(selected))
            chosen = st.multiselect(
                "Find familiar movies",
                options=list(options),
                format_func=lambda movie_id: options[movie_id]["title"],
                max_selections=remaining,
                key=f"onboarding_movies:{batch}",
            )

            if chosen:
                with st.form(f"onboarding_add:{batch}"):
                    new_ratings: dict[int, dict[str, Any]] = {}

                    for movie_id in chosen:
                        title = options[movie_id]["title"]
                        with render_poster(options[movie_id], client):
                            rating = st.selectbox(
                                title,
                                options=[1, 2, 3, 4, 5],
                                index=None,
                                placeholder="Choose a rating",
                                key=f"onboarding_rating:{batch}:{movie_id}",
                            )
                        if rating is not None:
                            new_ratings[movie_id] = {
                                "title": title,
                                "rating": rating,
                            }

                    submitted = st.form_submit_button("Save ratings", type="primary")

                if submitted:
                    if len(new_ratings) != len(chosen):
                        st.warning("Enter a rating for every selected movie.")
                    elif persist_profile(selected, {**ratings, **new_ratings}):
                        st.session_state.pop(PENDING_RATING_KEY, None)
                        st.rerun()

    if len(ratings) >= MIN_RATINGS:
        st.button(
            "View recommendations",
            type="primary",
            on_click=go_to,
            args=("Recommendations",),
        )
    else:
        remaining_to_start = MIN_RATINGS - len(ratings)
        movie_label = "movie" if remaining_to_start == 1 else "movies"
        st.info(f"Rate {remaining_to_start} more {movie_label} to continue.")


def render_metrics(
    genres: list[str],
    ratings: dict[int, dict[str, Any]],
) -> None:
    favorite = min(
        ratings.values(),
        key=lambda entry: (-entry["rating"], entry["title"].casefold()),
    )
    highest = favorite["rating"]
    average = sum(entry["rating"] for entry in ratings.values()) / len(ratings)

    favorite_column, highest_column, average_column, genre_column = st.columns([2, 1, 1, 1.25])
    favorite_column.metric("Favorite movie", favorite["title"])
    highest_column.metric("Highest rating", f"{highest} / 5")
    average_column.metric("Average rating", f"{average:.1f} / 5")
    genre_column.metric("Favorite genre", genres[0])


def begin_card_rating(movie_id: int, predicted_rating: float) -> None:
    """Keep the prediction the visitor saw before entering their rating."""
    st.session_state[PENDING_RATING_KEY] = {
        "movie_id": movie_id,
        "predicted_rating": predicted_rating,
    }


def render_card_rating(
    movie: dict[str, Any],
    genres: list[str],
    ratings: dict[int, dict[str, Any]],
) -> None:
    movie_id = int(movie["movie_id"])
    if movie_id in ratings:
        return

    st.button(
        "Rate this movie",
        key=f"onboarding_rate_button:{movie_id}",
        on_click=begin_card_rating,
        args=(movie_id, float(movie["score"])),
    )

    pending = st.session_state.get(PENDING_RATING_KEY)
    if pending is None or pending["movie_id"] != movie_id:
        return

    with st.form(f"onboarding_card_rating:{movie_id}"):
        st.caption(
            f"Prediction before your rating: {pending['predicted_rating']:.2f}. "
            "Rate this movie if you’ve watched it."
        )
        rating = st.selectbox(
            "Your rating",
            options=[1, 2, 3, 4, 5],
            index=None,
            placeholder="Choose a rating",
            key=f"onboarding_actual_rating:{movie_id}",
        )
        submitted = st.form_submit_button("Save rating", type="primary")

    if submitted:
        if rating is None:
            st.warning("Choose a rating from 1 to 5.")
            return

        entry = {
            "title": movie["title"],
            "rating": rating,
            "predicted_rating": pending["predicted_rating"],
        }
        if persist_profile(genres, {**ratings, movie_id: entry}):
            st.session_state.pop(PENDING_RATING_KEY, None)
            st.rerun()


def render_movie_card(
    rank: int,
    movie: dict[str, Any],
    client: RecommenderAPIClient,
    genres: list[str],
    ratings: dict[int, dict[str, Any]],
) -> None:
    with st.container(border=True):
        with render_poster(movie, client):
            st.subheader(f"{rank}. {movie['title']}")
            metadata = list(movie.get("genres") or [])
            if movie.get("release_year"):
                metadata.insert(0, str(movie["release_year"]))
            if metadata:
                st.caption(" · ".join(metadata))
            st.write(f"**Predicted rating:** {float(movie['score']):.2f}")
            render_card_rating(movie, genres, ratings)


def render_dashboard(
    client: RecommenderAPIClient,
    genres: list[str],
    ratings: dict[int, dict[str, Any]],
) -> None:
    st.title("Your recommendations")

    if not genres or len(ratings) < MIN_RATINGS:
        st.info("Choose genres and save at least three ratings to see recommendations.")
        st.button(
            "Go to onboarding",
            type="primary",
            on_click=go_to,
            args=("Onboarding",),
        )
        return

    render_metrics(genres, ratings)
    st.divider()

    st.subheader("Movies to watch")
    limit = st.slider("Number of recommendations", 1, 20, 5, key=LIMIT_KEY)
    st.info("Predicted ratings are estimates based on the movies you’ve rated.")

    try:
        response = client.recommend_new_user(
            genres=genres,
            ratings={movie_id: entry["rating"] for movie_id, entry in ratings.items()},
            top_k=limit,
        )
    except APIError as error:
        st.error(error.detail)
        return

    movies = response.get("recommendations", [])
    if not movies:
        st.info("No unrated movies match your selected genres.")
        return

    st.caption(f"Model version · {response.get('model_version', 'unknown')}")
    for rank, movie in enumerate(movies, start=1):
        render_movie_card(rank, movie, client, genres, ratings)


def render_my_ratings(
    genres: list[str],
    ratings: dict[int, dict[str, Any]],
) -> None:
    st.title("My Ratings")
    st.write("Review, compare, update, or delete your saved movie ratings.")

    if not ratings:
        st.info("Your saved ratings will appear here.")
        st.button("Go to onboarding", on_click=go_to, args=("Onboarding",))
        return

    st.caption(f"{len(ratings)} {'movie' if len(ratings) == 1 else 'movies'} rated")

    updated: dict[int, dict[str, Any]] = {}
    for movie_id, entry in sorted(ratings.items(), key=lambda item: item[1]["title"].casefold()):
        with st.container(border=True):
            rating_col, action_col = st.columns([4, 1])
            with rating_col:
                rating = st.selectbox(
                    entry["title"],
                    options=[1, 2, 3, 4, 5],
                    index=entry["rating"] - 1,
                    key=f"onboarding_edit_rating:{movie_id}",
                )

                predicted = entry.get("predicted_rating")
                if predicted is not None:
                    difference = entry["rating"] - predicted
                    st.caption(
                        f"Original prediction: {predicted:.2f} · "
                        f"Your saved rating: {entry['rating']}/5 · "
                        f"Difference: {difference:+.2f}"
                    )

            with action_col:
                st.write("")
                if st.button("Delete", key=f"onboarding_delete_rating:{movie_id}"):
                    if delete_saved_rating(movie_id):
                        st.rerun()

            updated[movie_id] = {**entry, "rating": rating}

    if len(ratings) >= MIN_RATINGS:
        if st.button(
            "Save edits and view recommendations",
            type="primary",
            key="onboarding_save_edits",
        ):
            if persist_profile(genres, updated):
                st.session_state.pop(PENDING_RATING_KEY, None)
                st.session_state[NEXT_PAGE_KEY] = "Recommendations"
                st.rerun()
    else:
        remaining_to_start = MIN_RATINGS - len(ratings)
        movie_label = "movie" if remaining_to_start == 1 else "movies"
        st.info(
            f"Rate {remaining_to_start} more {movie_label} in Onboarding to see recommendations."
        )
        if st.button("Save edits", type="primary", key="onboarding_save_edits"):
            if persist_profile(genres, updated):
                st.session_state.pop(PENDING_RATING_KEY, None)
                st.rerun()
        st.button(
            "Go to onboarding",
            on_click=go_to,
            args=("Onboarding",),
            key="onboarding_my_ratings_to_onboarding",
        )


def main() -> None:
    st.set_page_config(page_title="Movie Recommender", layout="wide")
    st.markdown(PAGE_STYLE, unsafe_allow_html=True)
    render_credits()

    if not render_auth_gate():
        return

    client = RecommenderAPIClient(BACKEND_URL)
    genres = st.session_state.get(GENRES_KEY, [])
    ratings = st.session_state.get(RATINGS_KEY, {})

    default_page = "Recommendations" if genres and len(ratings) >= MIN_RATINGS else "Onboarding"
    next_page = st.session_state.pop(NEXT_PAGE_KEY, None)
    if next_page is not None:
        st.session_state[PAGE_KEY] = next_page
    else:
        st.session_state.setdefault(PAGE_KEY, default_page)

    page = st.sidebar.radio("Go to", PAGES, key=PAGE_KEY)

    if page == "Onboarding":
        render_onboarding(client, genres, ratings)
    elif page == "Recommendations":
        render_dashboard(client, genres, ratings)
    else:
        render_my_ratings(genres, ratings)


if __name__ == "__main__":
    main()
