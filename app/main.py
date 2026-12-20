from __future__ import annotations

import json
import os
import re
from base64 import b64encode
from html import escape
from io import BytesIO
from pathlib import Path
from typing import Any

import streamlit as st
from PIL import Image

try:
    from app.api_client import APIError, RecommenderAPIClient
    from app.onboarding_auth import (
        AUTH_TOKEN_KEY,
        GENRES_KEY,
        RATINGS_KEY,
        STREAMING_PROVIDERS_KEY,
        STREAMING_REGION_KEY,
        WATCHLIST_KEY,
        add_to_watchlist,
        delete_rating,
        get_api_client,
        remove_from_watchlist,
        render_auth_gate,
        render_sidebar_account,
        render_sidebar_brand,
        save_genres,
        save_rating,
        save_streaming_preferences,
        sign_out,
        update_rating,
        watchlist_list_to_map,
    )
except ModuleNotFoundError:  # When launched directly from app/
    from api_client import APIError, RecommenderAPIClient
    from onboarding_auth import (
        AUTH_TOKEN_KEY,
        GENRES_KEY,
        RATINGS_KEY,
        STREAMING_PROVIDERS_KEY,
        STREAMING_REGION_KEY,
        WATCHLIST_KEY,
        add_to_watchlist,
        delete_rating,
        get_api_client,
        remove_from_watchlist,
        render_auth_gate,
        render_sidebar_account,
        render_sidebar_brand,
        save_genres,
        save_rating,
        save_streaming_preferences,
        sign_out,
        update_rating,
        watchlist_list_to_map,
    )

BACKEND_URL = os.getenv("API_URL", "http://localhost:8000")
MIN_RATINGS = 3
DEFAULT_RECOMMENDATION_LIMIT = 20
QUICK_RATE_BATCH_SIZE = 20
QUICK_RATE_REFILL_THRESHOLD = 5
QUICK_RATE_PER_GENRE_TIERS = (25, 100, 500, 5000)
SUPPORTED_REGIONS = ("DE", "AT", "CH", "US", "GB", "FR", "ES")
DEFAULT_REGION = "DE"

PAGE_KEY = "onboarding_page"
NEXT_PAGE_KEY = "onboarding_next_page"
GENRE_INPUT_KEY = "onboarding_genre_input"
LIMIT_KEY = "onboarding_recommendation_limit"
PENDING_RATING_KEY = "onboarding_pending_rating"
SEARCH_QUERY_KEY = "onboarding_search_query"
QUICK_RATE_SKIPPED_KEY = "onboarding_quick_rate_skipped"
QUICK_RATE_ORDER_KEY = "onboarding_quick_rate_order"
REGION_INPUT_KEY = "onboarding_region_input"
PROVIDERS_INPUT_KEY = "onboarding_providers_input"
PAGES = ("Recommendations", "Rate Movies", "Watchlist", "My Ratings")
GRID_ASSETS = Path(__file__).parent / "recommendation_grid"
SCORING_EXPLANATIONS = {
    "movie_factors": "Learned movie factors from MovieLens, scored using your rating history.",
    "genre_estimate": "Genre-based estimate scored using your rating history. "
    "This movie has no learned movie factors yet.",
}

PAGE_STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
.stApp,
.stApp p,
.stApp li,
.stApp label,
.stApp input,
.stApp button,
.stApp h1,
.stApp h2,
.stApp h3 {
    font-family: 'IBM Plex Sans', system-ui, -apple-system, sans-serif;
}
.stApp {
    background: #0b0d14;
    color: #eef0f5;
}
.block-container {
    max-width: 1280px;
    padding-top: 3.5rem;
    padding-bottom: 3rem;
}
header[data-testid="stHeader"] {
    background: rgba(11, 13, 20, 0.85);
    backdrop-filter: blur(8px);
}
/* Productive 248px Dark Ink App Sidebar (Option 3: Screening Room) */
[data-testid="stSidebar"] {
    background: #07080d;
    border-right: 1px solid rgba(238, 240, 245, 0.08);
}
[data-testid="stSidebar"][data-collapsed="false"],
[data-testid="stSidebar"][aria-expanded="true"] {
    min-width: 248px;
    max-width: 248px;
}
[data-testid="stSidebar"][data-collapsed="true"],
[data-testid="stSidebar"][aria-expanded="false"] {
    min-width: 0 !important;
    max-width: 0 !important;
    width: 0 !important;
    border-right: 0 !important;
    overflow: hidden !important;
}
[data-testid="stSidebar"] > div:first-child {
    padding: 0.75rem 1rem 1.25rem;
}
[data-testid="stSidebarHeader"] {
    display: flex !important;
    align-items: center !important;
    justify-content: flex-start !important;
    padding: 0.25rem 0 0.5rem !important;
    height: auto !important;
    min-height: 0 !important;
}
[data-testid="stSidebarHeader"] [data-testid="stLogoSpacer"] {
    display: none !important;
}
[data-testid="stSidebarCollapseButton"] {
    visibility: visible !important;
    opacity: 1 !important;
    margin-left: 0 !important;
    display: flex !important;
}
[data-testid="stSidebarCollapseButton"] button,
[data-testid="stExpandSidebarButton"] button {
    background: #11141c !important;
    border: 1px solid rgba(238, 240, 245, 0.12) !important;
    border-radius: 8px !important;
    color: #eef0f5 !important;
    width: 32px !important;
    height: 32px !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
}
[data-testid="stSidebarCollapseButton"] button:hover,
[data-testid="stExpandSidebarButton"] button:hover {
    background: #1a1e28 !important;
    border-color: rgba(238, 240, 245, 0.24) !important;
}
.brand-glyph {
    width: 16px;
    height: 16px;
    border-radius: 3px;
    border: 1.5px solid #4e9af1;
    display: inline-block;
    position: relative;
    flex-shrink: 0;
    box-sizing: border-box;
}
.brand-glyph::before {
    content: "";
    position: absolute;
    inset: 2px 3px;
    border-left: 1.5px solid #4e9af1;
    border-right: 1.5px solid #4e9af1;
}
.sidebar-brand {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 4px 8px 16px;
    border-bottom: 1px solid rgba(238, 240, 245, 0.08);
    margin-bottom: 16px;
    font-size: 15px;
    font-weight: 500;
    color: #eef0f5;
}
.sidebar-section-label {
    font-size: 12px;
    line-height: 16px;
    font-weight: 400;
    color: #7a8296;
    padding: 16px 8px 6px;
    margin: 0;
}
.st-key-sidebar_account {
    margin-top: 24px;
    padding-top: 16px;
    border-top: 1px solid rgba(238, 240, 245, 0.08);
}
.sidebar-user {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 8px;
    padding: 0 4px 10px;
}
.sidebar-user-label {
    font-size: 12px;
    color: #7a8296;
}
.sidebar-user-name {
    font-size: 13px;
    font-weight: 500;
    color: #eef0f5;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}
/* Vertical sidebar navigation rows (equal full-width buttons, 36px height, 4px gap) */
.st-key-film_navigation,
.st-key-film_navigation [data-testid="stVerticalBlock"],
.st-key-film_navigation [data-testid="stElementContainer"] {
    width: 100% !important;
    align-items: stretch !important;
}
.st-key-film_navigation [data-testid="stVerticalBlock"] {
    gap: 4px !important;
}
.st-key-film_navigation button {
    width: 100% !important;
    min-width: 100% !important;
    max-width: 100% !important;
    height: 36px !important;
    min-height: 36px !important;
    box-sizing: border-box !important;
    justify-content: flex-start !important;
    text-align: left !important;
    padding: 6px 12px !important;
    border-radius: 8px !important;
    background: transparent !important;
    border: 1px solid transparent !important;
    box-shadow: none !important;
    color: #a3a9b8 !important;
    font-size: 14px !important;
    font-weight: 400 !important;
    transition: background-color 140ms cubic-bezier(0.22, 1, 0.36, 1), color 140ms cubic-bezier(0.22, 1, 0.36, 1), border-color 140ms cubic-bezier(0.22, 1, 0.36, 1);
}
.st-key-film_navigation button::before {
    content: "";
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: transparent;
    margin-right: 10px;
    flex-shrink: 0;
}
.st-key-film_navigation button > div,
.st-key-film_navigation button [data-testid="stMarkdownContainer"] {
    display: flex !important;
    align-items: center !important;
    justify-content: flex-start !important;
    width: 100% !important;
    text-align: left !important;
}
.st-key-film_navigation button p {
    margin: 0 !important;
    color: inherit !important;
    font-size: 14px !important;
    font-weight: inherit !important;
    text-align: left !important;
}
.st-key-film_navigation button:hover {
    background: #11141c !important;
    border-color: rgba(238, 240, 245, 0.06) !important;
    color: #eef0f5 !important;
}
.st-key-film_navigation [class*="st-key-nav_item_"][class*="_active"] button,
.st-key-film_navigation [class*="st-key-nav_item_"][class*="_active"] button:hover {
    background: #1a1e28 !important;
    border: 1px solid rgba(238, 240, 245, 0.1) !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08) !important;
    color: #eef0f5 !important;
    font-weight: 500 !important;
}
.st-key-film_navigation [class*="st-key-nav_item_"][class*="_active"] button::before {
    background: #4e9af1;
}
/* Primary (off-white on dark) & secondary (raised hairline) buttons */
button[kind="primary"],
button[data-testid="stBaseButton-primary"],
button[data-testid="stBaseButton-primaryFormSubmit"],
[data-testid="stFormSubmitButton"] button[kind="primary"] {
    background: #eef0f5;
    color: #0b0d14 !important;
    border: 1px solid #eef0f5;
    font-weight: 500;
    border-radius: 8px;
    transition: background-color 140ms cubic-bezier(0.22, 1, 0.36, 1), transform 120ms cubic-bezier(0.22, 1, 0.36, 1);
}
button[kind="primary"] *,
button[data-testid="stBaseButton-primary"] *,
button[data-testid="stBaseButton-primaryFormSubmit"] *,
[data-testid="stFormSubmitButton"] button[kind="primary"] * {
    color: #0b0d14 !important;
    font-weight: 500;
}
button[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover,
button[data-testid="stBaseButton-primaryFormSubmit"]:hover,
[data-testid="stFormSubmitButton"] button[kind="primary"]:hover {
    background: #ffffff;
    border-color: #ffffff;
    color: #0b0d14 !important;
}
button[kind="secondary"],
button[data-testid="stBaseButton-secondary"] {
    background: #1a1e28;
    border: 1px solid rgba(238, 240, 245, 0.1);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08);
    color: #eef0f5;
    border-radius: 8px;
}
button[kind="secondary"]:hover,
button[data-testid="stBaseButton-secondary"]:hover {
    background: #222736;
    border-color: rgba(238, 240, 245, 0.2);
    color: #eef0f5;
}
/* Quiet card surfaces & numeric stat cards */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: #11141c;
    border: 1px solid rgba(238, 240, 245, 0.08) !important;
    border-radius: 12px !important;
}
[data-testid="stMetric"] {
    background: #11141c;
    border: 1px solid rgba(238, 240, 245, 0.08);
    border-radius: 12px;
    padding: 16px 20px;
    min-height: 84px;
}
[data-testid="stMetricLabel"] {
    color: #7a8296;
    font-size: 13px;
}
[data-testid="stMetricValue"] {
    font-family: 'IBM Plex Mono', ui-monospace, monospace;
    font-variant-numeric: tabular-nums;
    font-size: 28px;
    font-weight: 500;
    color: #eef0f5;
}
[data-testid="stMetricValue"] > div {
    white-space: normal;
    overflow-wrap: anywhere;
}
/* Quiet page headers — zero radial washes */
.page-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 16px;
    margin-bottom: 8px;
}
.page-head h1 {
    font-size: 26px;
    font-weight: 500;
    line-height: 1.18;
    letter-spacing: -0.015em;
    color: #eef0f5;
    margin: 0;
    padding: 0;
}
.taste-header {
    background: #11141c;
    border: 1px solid rgba(238, 240, 245, 0.08);
    color: #eef0f5;
    border-radius: 14px;
    padding: 20px 24px;
    margin-bottom: 16px;
}
.taste-header h1 {
    font-size: 28px;
    font-weight: 500;
    line-height: 1.15;
    letter-spacing: -0.015em;
    color: #eef0f5;
    margin: 0 0 6px;
    padding: 0;
}
.taste-header p {
    color: #a3a9b8;
    margin: 0;
    font-size: 14px;
    line-height: 20px;
}
/* Unslopped Login 1 — Grounded Dark Ink Card + Un-tilted Poster Strip */
.login-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 0 16px;
    margin-bottom: 24px;
    border-bottom: 1px solid rgba(238, 240, 245, 0.08);
}
.login-brand {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    font-size: 16px;
    font-weight: 500;
    color: #eef0f5;
}
.login-meta {
    font-family: 'IBM Plex Mono', ui-monospace, monospace;
    font-size: 12px;
    color: #7a8296;
}
.st-key-auth_card {
    background: #11141c;
    border: 1px solid rgba(238, 240, 245, 0.08);
    border-radius: 14px;
    padding: 28px;
}
.auth-heading {
    font-size: 24px;
    font-weight: 500;
    line-height: 1.2;
    letter-spacing: -0.015em;
    color: #eef0f5;
    margin: 0 0 8px;
    padding: 0;
}
.auth-tagline {
    color: #a3a9b8;
    font-size: 14px;
    line-height: 1.5;
    margin: 0 0 16px;
}
.auth-facts {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin-top: 20px;
    padding-top: 16px;
    border-top: 1px solid rgba(238, 240, 245, 0.08);
}
.auth-facts strong {
    display: block;
    font-family: 'IBM Plex Mono', ui-monospace, monospace;
    font-variant-numeric: tabular-nums;
    font-size: 14px;
    font-weight: 500;
    color: #4e9af1;
    margin-bottom: 2px;
}
.auth-facts span {
    display: block;
    font-size: 12px;
    color: #7a8296;
}
.login-poster-strip {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin-top: 20px;
}
.login-poster-tile {
    aspect-ratio: 2 / 3;
    border-radius: 8px;
    overflow: hidden;
    background: #11141c;
    border: 1px solid rgba(238, 240, 245, 0.08);
}
.login-poster-tile img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
}
/* Diary & Watchlist cards */
.diary-cover {
    width: min(100%, 88px);
    aspect-ratio: 2 / 3;
    border-radius: 6px;
    overflow: hidden;
    border: 1px solid rgba(238, 240, 245, 0.08);
    background: #1a1e28;
}
.diary-cover img { width: 100%; height: 100%; object-fit: cover; display: block; }
.diary-title {
    font-size: 16px;
    font-weight: 500;
    line-height: 1.3;
    min-height: 2.6em;
    margin: 0;
    color: #eef0f5;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
}
/* Unslopped Taste Profile (My Ratings) — varied widths, sentence case, single accent */
.taste-grid {
    display: grid;
    grid-template-columns: 1.35fr 1fr 1fr;
    gap: 16px;
    margin: 16px 0 24px;
}
.taste-card {
    background: #11141c;
    border: 1px solid rgba(238, 240, 245, 0.08);
    border-radius: 12px;
    padding: 20px;
    display: flex;
    flex-direction: column;
    gap: 12px;
}
.taste-card-title {
    color: #eef0f5;
    font-size: 14px;
    font-weight: 500;
    line-height: 20px;
    margin: 0;
}
.taste-card-sub {
    color: #7a8296;
    font-size: 12.5px;
    margin: -8px 0 0;
}
.hist-bars {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 10px;
    align-items: end;
    height: 184px;
    padding-top: 8px;
    margin: auto 0;
}
.hist-col {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 6px;
    height: 100%;
    justify-content: flex-end;
}
.hist-count {
    font-family: 'IBM Plex Mono', ui-monospace, monospace;
    font-size: 12px;
    color: #a3a9b8;
    font-variant-numeric: tabular-nums;
}
.hist-track {
    width: 100%;
    height: 128px;
    display: flex;
    align-items: flex-end;
    background: #0b0d14;
    border: 1px solid rgba(238, 240, 245, 0.06);
    border-radius: 6px;
    overflow: hidden;
    padding: 3px;
}
.hist-fill {
    width: 100%;
    border-radius: 4px;
    background: #252c3d;
    min-height: 4px;
}
.hist-fill.is-lead {
    background: #4e9af1;
}
.hist-fill.is-empty {
    background: rgba(238, 240, 245, 0.05);
    min-height: 3px;
}
.hist-label {
    font-family: 'IBM Plex Mono', ui-monospace, monospace;
    font-size: 12px;
    color: #7a8296;
}
.affinity-list {
    display: flex;
    flex-direction: column;
    gap: 12px;
}
.affinity-row {
    display: flex;
    flex-direction: column;
    gap: 4px;
}
.affinity-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 8px;
    font-size: 13px;
}
.affinity-name {
    color: #eef0f5;
    font-weight: 500;
}
.affinity-stat {
    font-family: 'IBM Plex Mono', ui-monospace, monospace;
    color: #7a8296;
    font-size: 12px;
    font-variant-numeric: tabular-nums;
}
.affinity-stat strong {
    color: #a3a9b8;
    font-weight: 500;
}
.affinity-row.is-lead .affinity-stat strong {
    color: #4e9af1;
}
.affinity-track {
    width: 100%;
    height: 6px;
    background: #1a1e28;
    border-radius: 4px;
    overflow: hidden;
}
.affinity-fill {
    height: 100%;
    border-radius: 4px;
    background: #333c52;
}
.affinity-row.is-lead .affinity-fill {
    background: #4e9af1;
}
.credit-list {
    display: flex;
    flex-direction: column;
    gap: 6px;
}
.credit-item {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 8px;
    font-size: 13px;
    padding: 6px 10px;
    border-radius: 6px;
    background: #0b0d14;
    border: 1px solid rgba(238, 240, 245, 0.06);
}
.credit-name {
    color: #eef0f5;
    font-weight: 400;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}
.credit-stat {
    font-family: 'IBM Plex Mono', ui-monospace, monospace;
    color: #7a8296;
    font-size: 12px;
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
}
.credit-stat strong {
    color: #4e9af1;
    font-weight: 500;
}
.cast-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
}
.cast-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 8px;
    border-radius: 6px;
    font-size: 12px;
    color: #a3a9b8;
    background: #1a1e28;
    border: 1px solid rgba(238, 240, 245, 0.08);
}
.cast-pill strong {
    font-family: 'IBM Plex Mono', ui-monospace, monospace;
    color: #eef0f5;
    font-weight: 500;
}
.taste-empty {
    color: #7a8296;
    font-size: 13px;
    line-height: 1.45;
    margin: 0;
}
/* Shared Footer */
.st-key-editorial_footer {
    margin-top: 32px;
    padding-top: 16px;
    border-top: 1px solid rgba(238, 240, 245, 0.08);
}
@media(min-width: 641px) {
    [class*="st-key-diary_entry_"] [data-testid="stCaptionContainer"] { min-height: 3.3em; }
}
@media(max-width: 960px) {
    .taste-grid { grid-template-columns: 1fr; }
}
@media(max-width: 768px) {
    .block-container { padding-top: 3.4rem; }
    .st-key-auth_card { padding: 20px; }
    .login-poster-strip { gap: 8px; }
}
</style>
"""


@st.cache_data(ttl=3600, max_entries=512, show_spinner=False)
def fetch_poster(base_url: str, movie_id: int, poster_url: str | None) -> bytes | None:
    return RecommenderAPIClient(base_url).get_poster_bytes(movie_id, poster_url)


@st.cache_data(show_spinner=False)
def artwork_ids() -> dict:
    path = Path(__file__).parent / "assets" / "movie-artwork-ids.json"
    return json.loads(path.read_text(encoding="utf-8"))


def alternate_poster(movie: dict[str, Any]) -> str | None:
    match = artwork_ids().get(str(movie["movie_id"]))
    if match and str(match[0]) == str(movie.get("release_year")):
        return f"https://images.metahub.space/poster/medium/tt{match[1]}/img"
    return None


def render_poster(movie: dict[str, Any], client: RecommenderAPIClient):
    """Return a details container even when optional artwork is unavailable."""
    poster = None
    if movie.get("poster_url") or movie.get("has_poster"):
        poster = fetch_poster(client.base_url, int(movie["movie_id"]), movie.get("poster_url"))
    poster = poster or alternate_poster(movie)
    if poster:
        image_column, details = st.columns([1, 5])
        image_column.image(poster, width=95)
        return details
    return st.container()


@st.cache_data(ttl=3600, max_entries=512, show_spinner=False)
def grid_poster(base_url: str, movie_id: int, poster_url: str | None) -> str | None:
    poster = fetch_poster(base_url, movie_id, poster_url)
    if not poster:
        return None

    with Image.open(BytesIO(poster)) as image:
        image.thumbnail((220, 330))
        output = BytesIO()
        image.convert("RGB").save(output, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + b64encode(output.getvalue()).decode("ascii")


@st.cache_resource
def load_recommendation_grid():
    bundle = GRID_ASSETS / "dist" / "grid.js"
    if not bundle.is_file() or not hasattr(st.components, "v2"):
        return None
    return st.components.v2.component(
        "recsys_recommendation_grid",
        html='<div class="movie-grid"></div>',
        css=(GRID_ASSETS / "grid.css").read_text(encoding="utf-8"),
        js=bundle.read_text(encoding="utf-8"),
    )


def recommendation_evidence(movie: dict[str, Any], genres: list[str]) -> dict[str, Any]:
    source = SCORING_EXPLANATIONS.get(
        movie.get("scoring_method"),
        "The recommender estimates a score using your saved ratings.",
    )
    return {
        "matched_genres": [genre for genre in genres if genre in (movie.get("genres") or [])],
        "scoring_explanation": source,
        "training_rating_count": movie.get("training_rating_count"),
    }


def render_credits() -> None:
    with st.expander("Credits"):
        st.image(str(Path(__file__).parent / "assets" / "tmdb.svg"), width=130)
        st.write("This product uses the TMDB API but is not endorsed or certified by TMDB.")
        st.markdown(
            "Poster sources: [TMDB](https://www.themoviedb.org) and MetaHub. "
            "Alternate posters use MovieLens-to-IMDb identifiers."
        )
        st.markdown(
            "Streaming availability data provided by "
            "[JustWatch](https://www.justwatch.com) via TMDB."
        )


def go_to(page: str) -> None:
    st.session_state[PAGE_KEY] = page


def _handle_api_error(error: APIError, fallback_message: str) -> None:
    if error.status_code == 401:
        sign_out(revoke=False)
        st.error("Your session expired. Please log in again.")
        return
    st.error(fallback_message)


def persist_genres(
    genres: list[str],
    *,
    client: RecommenderAPIClient | None = None,
) -> bool:
    try:
        saved = save_genres(genres, client=client)
    except APIError as error:
        _handle_api_error(error, "Your changes couldn’t be saved. Please try again.")
        return False

    st.session_state[GENRES_KEY] = saved
    return True


def persist_streaming_preferences(
    region: str,
    providers: list[str],
    *,
    client: RecommenderAPIClient | None = None,
) -> bool:
    try:
        saved_region, saved_providers = save_streaming_preferences(region, providers, client=client)
    except APIError as error:
        _handle_api_error(error, "Your streaming preferences couldn’t be saved. Please try again.")
        return False

    st.session_state[STREAMING_REGION_KEY] = saved_region
    st.session_state[STREAMING_PROVIDERS_KEY] = saved_providers
    return True


def _clear_rating_widget_state(movie_id: int) -> None:
    mid = int(movie_id)
    st.session_state.pop(f"onboarding_edit_rating:{mid}", None)
    st.session_state.pop(f"onboarding_actual_rating:{mid}", None)
    st.session_state.pop(f"onboarding_search_rating:{mid}", None)
    st.session_state.pop(f"onboarding_watchlist_rating:{mid}", None)


def _remove_from_session_watchlist(movie_id: int) -> None:
    if WATCHLIST_KEY not in st.session_state:
        return
    watchlist = dict(st.session_state[WATCHLIST_KEY])
    if watchlist.pop(int(movie_id), None) is not None:
        st.session_state[WATCHLIST_KEY] = watchlist


def persist_watchlist_add(
    movie_id: int,
    title: str,
    *,
    region: str | None = None,
    client: RecommenderAPIClient | None = None,
) -> bool:
    mid = int(movie_id)
    api = client or get_api_client()
    if getattr(api, "token", None):
        try:
            saved = add_to_watchlist(mid, title=title, region=region, client=api)
        except APIError as error:
            _handle_api_error(error, "Could not update your watchlist. Please try again.")
            return False
        entry = {
            "movie_id": mid,
            "title": str(saved.get("title") or title),
            "added_at": str(saved.get("added_at", "")),
        }
    else:
        entry = {"movie_id": mid, "title": str(title), "added_at": ""}

    current = dict(st.session_state.get(WATCHLIST_KEY, {}))
    updated = {mid: entry}
    for existing_id, existing_entry in current.items():
        if int(existing_id) != mid:
            updated[int(existing_id)] = existing_entry
    st.session_state[WATCHLIST_KEY] = updated
    return True


def persist_watchlist_remove(
    movie_id: int,
    *,
    client: RecommenderAPIClient | None = None,
) -> bool:
    mid = int(movie_id)
    api = client or get_api_client()
    if getattr(api, "token", None):
        try:
            remove_from_watchlist(mid, client=api)
        except APIError as error:
            if error.status_code != 404:
                _handle_api_error(error, "Could not update your watchlist. Please try again.")
                return False

    _remove_from_session_watchlist(mid)
    return True


def render_watchlist_toggle_button(
    movie_id: int,
    title: str,
    watchlist: dict[int, dict[str, Any]],
    *,
    key_prefix: str,
    region: str | None = None,
    client: RecommenderAPIClient | None = None,
) -> None:
    mid = int(movie_id)
    in_watchlist = mid in watchlist
    label = "✓ In Watchlist" if in_watchlist else "+ Watchlist"
    if st.button(label, key=f"{key_prefix}:{mid}"):
        changed = (
            persist_watchlist_remove(mid, client=client)
            if in_watchlist
            else persist_watchlist_add(mid, title, region=region, client=client)
        )
        if changed:
            st.rerun()


def persist_new_ratings(
    new_ratings: dict[int, dict[str, Any]],
    *,
    client: RecommenderAPIClient | None = None,
) -> bool:
    current = dict(st.session_state.get(RATINGS_KEY, {}))
    for movie_id, entry in new_ratings.items():
        try:
            saved = save_rating(
                movie_id,
                int(entry["rating"]),
                str(entry["title"]),
                predicted_rating=entry.get("predicted_rating"),
                client=client,
            )
        except APIError as error:
            _handle_api_error(error, "Your changes couldn’t be saved. Please try again.")
            st.session_state[RATINGS_KEY] = current
            return False
        current[int(movie_id)] = saved
        _clear_rating_widget_state(int(movie_id))
        _remove_from_session_watchlist(int(movie_id))

    st.session_state[RATINGS_KEY] = current
    return True


def persist_rating_updates(
    updated_ratings: dict[int, dict[str, Any]],
    *,
    client: RecommenderAPIClient | None = None,
) -> bool:
    current = dict(st.session_state.get(RATINGS_KEY, {}))
    for movie_id, entry in updated_ratings.items():
        existing = current.get(int(movie_id))
        if existing is not None and int(existing["rating"]) == int(entry["rating"]):
            continue
        try:
            saved = update_rating(
                int(movie_id),
                int(entry["rating"]),
                title=str(entry["title"]),
                predicted_rating=entry.get("predicted_rating"),
                client=client,
            )
        except APIError as error:
            _handle_api_error(error, "Your changes couldn’t be saved. Please try again.")
            st.session_state[RATINGS_KEY] = current
            return False
        current[int(movie_id)] = saved
        _clear_rating_widget_state(int(movie_id))
        _remove_from_session_watchlist(int(movie_id))

    st.session_state[RATINGS_KEY] = current
    return True


def save_or_update_card_rating(
    movie_id: int,
    title: str,
    rating: int,
    ratings: dict[int, dict[str, Any]],
    *,
    predicted_rating: float | None = None,
    client: RecommenderAPIClient | None = None,
) -> bool:
    """Create a new rating or update an existing rating from a card action."""
    if movie_id in ratings:
        existing = ratings[movie_id]
        if int(existing["rating"]) == rating:
            return False
        return persist_rating_updates({movie_id: {**existing, "rating": rating}}, client=client)

    entry: dict[str, Any] = {
        "title": title,
        "rating": rating,
    }
    if predicted_rating is not None:
        entry["predicted_rating"] = predicted_rating
    return persist_new_ratings({movie_id: entry}, client=client)


def delete_saved_rating(
    movie_id: int,
    *,
    client: RecommenderAPIClient | None = None,
) -> bool:
    """Persist removal of a single rated movie via FastAPI and update session state."""
    try:
        remaining = delete_rating(movie_id, client=client)
    except APIError as error:
        _handle_api_error(error, "Your changes couldn’t be saved. Please try again.")
        return False

    st.session_state[RATINGS_KEY] = remaining
    _clear_rating_widget_state(movie_id)
    st.session_state.pop(PENDING_RATING_KEY, None)
    return True


def update_genres() -> None:
    selected = list(st.session_state[GENRE_INPUT_KEY])
    if persist_genres(selected):
        st.session_state.pop(PENDING_RATING_KEY, None)
    else:
        st.session_state[GENRE_INPUT_KEY] = st.session_state.get(GENRES_KEY, [])


def render_watch_providers(movie: dict[str, Any]) -> None:
    """Render regional streaming availability and TMDB/JustWatch link when present."""
    wp = movie.get("watch_providers")
    if not isinstance(wp, dict):
        return
    stream_names: list[str] = []
    seen_stream: set[str] = set()
    for bucket in ("flatrate", "free"):
        for name in wp.get(bucket) or []:
            cleaned = str(name).strip()
            if cleaned and cleaned.casefold() not in seen_stream:
                seen_stream.add(cleaned.casefold())
                stream_names.append(cleaned)

    rent_buy_names: list[str] = []
    seen_rb: set[str] = set(seen_stream)
    for bucket in ("rent", "buy"):
        for name in wp.get(bucket) or []:
            cleaned = str(name).strip()
            if cleaned and cleaned.casefold() not in seen_rb:
                seen_rb.add(cleaned.casefold())
                rent_buy_names.append(cleaned)

    parts: list[str] = []
    if stream_names:
        parts.append(f"**Stream on:** {', '.join(stream_names[:5])}")
    if rent_buy_names:
        parts.append(f"**Rent/Buy:** {', '.join(rent_buy_names[:4])}")
    raw_link = wp.get("link")
    if isinstance(raw_link, str) and raw_link.startswith("https://www.themoviedb.org/movie/"):
        parts.append(f"[Watch options]({raw_link})")

    if parts:
        st.markdown(" · ".join(parts))


def render_movie_metadata(movie: dict[str, Any]) -> None:
    """Render genres, runtime, credits, streaming availability, and collapsible synopsis."""
    metadata = list(movie.get("genres") or [])
    if movie.get("runtime_minutes"):
        metadata.append(f"{int(movie['runtime_minutes'])} min")
    if movie.get("is_new_release"):
        metadata.append("New to catalog")
    if metadata:
        st.caption(" · ".join(metadata))

    credits_parts: list[str] = []
    directors = [str(name) for name in (movie.get("directors") or []) if str(name).strip()]
    if directors:
        label = "Director" if len(directors) == 1 else "Directors"
        credits_parts.append(f"**{label}:** {', '.join(directors[:3])}")
    cast = [str(name) for name in (movie.get("cast") or []) if str(name).strip()]
    if cast:
        credits_parts.append(f"**Cast:** {', '.join(cast[:4])}")
    if credits_parts:
        st.markdown(" · ".join(credits_parts))

    render_watch_providers(movie)

    overview = movie.get("overview")
    if isinstance(overview, str) and overview.strip():
        with st.expander("Synopsis"):
            st.write(overview.strip())


def render_catalog_search(
    client: RecommenderAPIClient,
    ratings: dict[int, dict[str, Any]],
) -> None:
    """Search the catalog by title, director, actor, or keyword and rate matches inline."""
    query = st.text_input(
        "Search by title, director, actor, or keyword",
        placeholder="e.g. Christopher Nolan, Leonardo DiCaprio, Inception",
        key=SEARCH_QUERY_KEY,
    )
    clean_query = query.strip()
    if not clean_query:
        return

    try:
        response = client.search_catalog(clean_query, limit=10)
    except APIError as error:
        st.error(f"Could not search movies. {error.detail}")
        return

    matches = response.get("movies", [])
    if not matches:
        st.info(f"No movies matched “{clean_query}”.")
        return

    active_region = (
        st.session_state.get(REGION_INPUT_KEY)
        or st.session_state.get(STREAMING_REGION_KEY)
        or DEFAULT_REGION
    )
    if active_region not in SUPPORTED_REGIONS:
        active_region = DEFAULT_REGION

    match_word = "match" if len(matches) == 1 else "matches"
    watchlist = st.session_state.get(WATCHLIST_KEY, {})
    component = load_recommendation_grid()
    if component is not None:
        cards = []
        movies_by_id: dict[int, dict[str, Any]] = {}
        for rank, movie in enumerate(matches, start=1):
            movie_id = int(movie["movie_id"])
            movies_by_id[movie_id] = movie
            saved_rating = int(ratings[movie_id]["rating"]) if movie_id in ratings else None
            cards.append(
                _build_unified_grid_card(
                    movie,
                    rank=rank,
                    client=client,
                    user_rating=saved_rating,
                    in_watchlist=movie_id in watchlist,
                    stamp_label=(
                        f"Rated · {saved_rating}/5" if saved_rating is not None else f"#{rank:02d}"
                    ),
                    stamp_accent=saved_rating is not None,
                )
            )
        result = _mount_recommendation_grid(
            component,
            key=f"catalog_search_grid:{clean_query.casefold()}",
            data={
                "layout": "grid",
                "columns": 5,
                "description": f"Showing {len(matches)} {match_word} · Click any poster to Inspect",
                "movies": cards,
            },
        )
        if _handle_grid_watchlist_event(
            getattr(result, "watchlist", None),
            movies_by_id,
            watchlist,
            region=active_region,
            client=client,
        ):
            st.rerun()
        event = getattr(result, "rating", None)
        if isinstance(event, dict):
            mid, value = event.get("movie_id"), event.get("rating")
            if type(mid) is int and type(value) is int and 1 <= value <= 5:
                movie = movies_by_id.get(mid)
                if movie and save_or_update_card_rating(
                    mid, movie["title"], value, ratings, client=client
                ):
                    st.session_state.pop(PENDING_RATING_KEY, None)
                    st.rerun()
        return

    st.caption(f"Showing {len(matches)} {match_word}")
    for movie in matches:
        movie_id = int(movie["movie_id"])
        search_rating_key = f"onboarding_search_rating:{movie_id}"
        with st.container(border=True):
            with render_poster(movie, client):
                st.markdown(f"**{movie['title']}**")
                render_movie_metadata(movie)
                render_watchlist_toggle_button(
                    movie_id,
                    movie["title"],
                    watchlist,
                    key_prefix="onboarding_search_watchlist",
                    client=client,
                )
                if movie_id in ratings:
                    saved_rating = int(ratings[movie_id]["rating"])
                    st.session_state.setdefault(search_rating_key, saved_rating - 1)
                    selected_star = st.feedback("stars", key=search_rating_key)
                    st.caption(f"Your rating: {saved_rating} / 5")
                    if selected_star is not None and selected_star + 1 != saved_rating:
                        if save_or_update_card_rating(
                            movie_id,
                            movie["title"],
                            selected_star + 1,
                            ratings,
                            client=client,
                        ):
                            st.session_state.pop(PENDING_RATING_KEY, None)
                            st.rerun()
                else:
                    selected_star = st.feedback("stars", key=search_rating_key)
                    st.caption("Click a star to rate this movie.")
                    if selected_star is not None:
                        if save_or_update_card_rating(
                            movie_id,
                            movie["title"],
                            selected_star + 1,
                            ratings,
                            client=client,
                        ):
                            st.session_state.pop(PENDING_RATING_KEY, None)
                            st.rerun()


@st.cache_data(ttl=300, max_entries=32, show_spinner=False)
def quick_rate_candidates(
    base_url: str,
    version: str,
    genres: tuple[str, ...],
    region: str,
    _client: RecommenderAPIClient,
    *,
    per_genre: int = 25,
) -> list[dict[str, Any]]:
    """Fetch popular rateable films for the selected genres, depth tier, and region."""
    response = _client.get_rating_options(genres=list(genres), per_genre=per_genre, region=region)
    if not isinstance(response, dict) or not isinstance(response.get("movies"), list):
        return []
    return [item for item in response["movies"] if isinstance(item, dict) and "movie_id" in item]


def _fetch_quick_rate_stage(
    client: RecommenderAPIClient,
    model_version: str,
    genres: tuple[str, ...],
    region: str,
    per_genre: int,
) -> list[dict[str, Any]]:
    if isinstance(client, RecommenderAPIClient):
        return quick_rate_candidates(
            client.base_url,
            model_version,
            genres,
            region,
            client,
            per_genre=per_genre,
        )
    raw = client.get_rating_options(genres=list(genres), per_genre=per_genre, region=region)
    return (
        [item for item in raw["movies"] if isinstance(item, dict) and "movie_id" in item]
        if isinstance(raw, dict) and isinstance(raw.get("movies"), list)
        else []
    )


def _quick_rate_stages(
    target_genres: tuple[str, ...],
    available_genres: list[str],
) -> list[tuple[tuple[str, ...], int]]:
    """Build progressive depth tiers for selected genres, then widen to the full catalog."""
    stages: list[tuple[tuple[str, ...], int]] = [
        (target_genres, tier) for tier in QUICK_RATE_PER_GENRE_TIERS
    ]
    target_set = set(target_genres)
    other_genres = tuple(genre for genre in available_genres if genre not in target_set)
    if other_genres:
        stages.extend((other_genres, tier) for tier in QUICK_RATE_PER_GENRE_TIERS)
    return stages


def build_quick_rate_queue(
    movies: list[dict[str, Any]],
    selected_genres: list[str],
    ratings: dict[int, dict[str, Any]],
    watchlist: dict[int, dict[str, Any]],
    skipped_ids: set[int],
    *,
    limit: int = QUICK_RATE_BATCH_SIZE,
) -> list[dict[str, Any]]:
    """Filter out rated/watchlist/skipped films and interleave across selected genres."""
    excluded = {int(mid) for mid in ratings} | {int(mid) for mid in watchlist} | set(skipped_ids)
    deduped: list[dict[str, Any]] = []
    seen: set[int] = set()
    for movie in movies:
        mid = int(movie["movie_id"])
        if mid in excluded or mid in seen:
            continue
        seen.add(mid)
        deduped.append(movie)

    if selected_genres and len(selected_genres) > 1:
        buckets: dict[str, list[dict[str, Any]]] = {genre: [] for genre in selected_genres}
        overflow: list[dict[str, Any]] = []
        for movie in deduped:
            movie_genres = set(movie.get("genres") or [])
            placed = False
            for genre in selected_genres:
                if genre in movie_genres:
                    buckets[genre].append(movie)
                    placed = True
                    break
            if not placed:
                overflow.append(movie)
        interleaved: list[dict[str, Any]] = []
        max_len = max((len(items) for items in buckets.values()), default=0)
        for idx in range(max_len):
            for genre in selected_genres:
                if idx < len(buckets[genre]):
                    interleaved.append(buckets[genre][idx])
        interleaved.extend(overflow)
        pool = interleaved
    else:
        pool = deduped

    return pool[:limit]


def render_quick_rate(
    client: RecommenderAPIClient,
    available_genres: list[str],
    selected_genres: list[str],
    ratings: dict[int, dict[str, Any]],
    *,
    model_version: str = "",
) -> None:
    """Render a 1-by-1 Quick-Rate Card with dynamic full-catalog refill when search is empty."""
    component = load_recommendation_grid()
    if component is None:
        return

    target_genres = tuple(selected_genres or available_genres)
    if not target_genres:
        return

    active_region = (
        st.session_state.get(REGION_INPUT_KEY)
        or st.session_state.get(STREAMING_REGION_KEY)
        or DEFAULT_REGION
    )
    if active_region not in SUPPORTED_REGIONS:
        active_region = DEFAULT_REGION

    stages = _quick_rate_stages(target_genres, available_genres)
    scope = (target_genres, active_region)

    watchlist = st.session_state.get(WATCHLIST_KEY, {})
    skipped_raw = st.session_state.get(QUICK_RATE_SKIPPED_KEY, set())
    skipped: set[int] = {int(mid) for mid in skipped_raw}
    rated_or_saved = {int(mid) for mid in ratings} | {int(mid) for mid in watchlist}
    excluded = rated_or_saved | skipped

    state = st.session_state.get(QUICK_RATE_ORDER_KEY)
    if not (
        isinstance(state, dict)
        and state.get("scope") == scope
        and isinstance(state.get("pinned_ids"), list)
        and isinstance(state.get("movies_by_id"), dict)
    ):
        state = {
            "scope": scope,
            "stage_index": -1,
            "pinned_ids": [],
            "movies_by_id": {},
        }

    pinned_ids: list[int] = state["pinned_ids"]
    known_movies: dict[int, dict[str, Any]] = state["movies_by_id"]
    pinned_set = set(pinned_ids)
    stage_index = int(state.get("stage_index", -1))

    def _remaining_ids(blocked: set[int]) -> list[int]:
        return [mid for mid in pinned_ids if mid not in blocked and mid in known_movies]

    remaining = _remaining_ids(excluded)
    while len(remaining) < QUICK_RATE_REFILL_THRESHOLD and stage_index + 1 < len(stages):
        stage_index += 1
        stage_genres, per_genre = stages[stage_index]
        try:
            fetched = _fetch_quick_rate_stage(
                client, model_version, stage_genres, active_region, per_genre
            )
        except APIError:
            if not remaining:
                return
            break

        unseen_batch = [movie for movie in fetched if int(movie["movie_id"]) not in pinned_set]
        ordered_new = build_quick_rate_queue(
            unseen_batch,
            list(stage_genres),
            ratings,
            watchlist,
            skipped,
            limit=len(unseen_batch),
        )
        for movie in ordered_new:
            mid = int(movie["movie_id"])
            known_movies[mid] = movie
            if mid not in pinned_set:
                pinned_ids.append(mid)
                pinned_set.add(mid)
        for movie in fetched:
            mid = int(movie["movie_id"])
            known_movies.setdefault(mid, movie)
        remaining = _remaining_ids(excluded)

    if not remaining and skipped:
        # All catalog movies were visited; recycle skipped films for infinite browsing.
        skipped = set()
        st.session_state[QUICK_RATE_SKIPPED_KEY] = set()
        recycled_ids = [
            mid for mid in pinned_ids if mid not in rated_or_saved and mid in known_movies
        ]
        for mid in known_movies:
            if mid not in rated_or_saved and mid not in pinned_set:
                pinned_ids.append(mid)
                pinned_set.add(mid)
                recycled_ids.append(mid)
        remaining = recycled_ids

    state["stage_index"] = stage_index
    state["pinned_ids"] = pinned_ids
    state["movies_by_id"] = known_movies
    st.session_state[QUICK_RATE_ORDER_KEY] = state

    queue = [known_movies[mid] for mid in remaining[:QUICK_RATE_BATCH_SIZE]]
    if not queue:
        st.info("You’ve rated or saved every movie in the catalog.")
        return

    selected_set = set(selected_genres)
    cards = []
    movies_by_id: dict[int, dict[str, Any]] = {}
    for rank, movie in enumerate(queue, start=1):
        movie_id = int(movie["movie_id"])
        movies_by_id[movie_id] = movie
        card = _build_unified_grid_card(
            movie,
            rank=rank,
            client=client,
            user_rating=None,
            in_watchlist=False,
            can_watchlist=True,
            stamp_label="Quick rate",
        )
        card["matched_genres"] = [g for g in (movie.get("genres") or []) if g in selected_set]
        cards.append(card)

    result = _mount_recommendation_grid(
        component,
        key=f"quick_rate_card:{'|'.join(target_genres)}",
        data={
            "layout": "quick_rate",
            "movies": cards,
        },
    )

    skip_event = getattr(result, "skip", None)
    if isinstance(skip_event, dict):
        skip_id = skip_event.get("movie_id")
        if type(skip_id) is int and skip_id in movies_by_id and skip_id not in skipped:
            skipped.add(skip_id)
            st.session_state[QUICK_RATE_SKIPPED_KEY] = skipped
            st.rerun()

    if _handle_grid_watchlist_event(
        getattr(result, "watchlist", None),
        movies_by_id,
        watchlist,
        region=active_region,
        client=client,
    ):
        st.rerun()

    rating_event = getattr(result, "rating", None)
    if isinstance(rating_event, dict):
        mid, value = rating_event.get("movie_id"), rating_event.get("rating")
        if type(mid) is int and type(value) is int and 1 <= value <= 5:
            movie = movies_by_id.get(mid)
            if movie and save_or_update_card_rating(
                mid, str(movie["title"]), value, ratings, client=client
            ):
                st.session_state.pop(PENDING_RATING_KEY, None)
                st.rerun()


def render_onboarding(
    client: RecommenderAPIClient,
    genres: list[str],
    ratings: dict[int, dict[str, Any]],
) -> None:
    st.html(
        '<header class="taste-header"><h1>Rate movies</h1>'
        "<p>Search for a specific title, or flip through popular films below to calibrate your "
        "taste.</p></header>"
    )

    try:
        catalog = client.get_genres()
        available = catalog.get("genres", [])
    except APIError as error:
        st.error(f"Could not load genres. {error.detail}")
        return

    if not available:
        st.info("The movie catalog is currently unavailable.")
        return

    genre_col, progress_col = st.columns([2, 1])
    with genre_col.container(border=True, height="stretch"):
        st.subheader("Genre preferences")
        if GENRE_INPUT_KEY not in st.session_state:
            st.session_state[GENRE_INPUT_KEY] = [genre for genre in genres if genre in available]

        selected = list(
            st.multiselect(
                "Genres you enjoy",
                options=available,
                key=GENRE_INPUT_KEY,
                on_change=update_genres,
                help=(
                    "Optional. Choose genres to tailor your recommendations and Quick rate deck. "
                    "Movie search covers all genres."
                ),
            )
        )

    with progress_col.container(border=True, height="stretch"):
        st.metric("Movies rated", len(ratings))
        if len(ratings) < MIN_RATINGS:
            st.progress(len(ratings) / MIN_RATINGS)
            st.caption(f"Rate {MIN_RATINGS - len(ratings)} more to get your first recommendations.")
        else:
            st.caption("Your saved ratings power your recommendations.")
    st.subheader("Search the movie catalog")
    render_catalog_search(client, ratings)

    if not st.session_state.get(SEARCH_QUERY_KEY, "").strip():
        render_quick_rate(
            client,
            available,
            selected,
            ratings,
            model_version=str(catalog.get("model_version", "")),
        )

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
    genre_column.metric("Favorite genre", genres[0] if genres else "Any genre")


def render_card_rating(
    movie: dict[str, Any],
    genres: list[str],
    ratings: dict[int, dict[str, Any]],
    *,
    client: RecommenderAPIClient | None = None,
) -> None:
    movie_id = int(movie["movie_id"])
    rating_key = f"onboarding_actual_rating:{movie_id}"

    if movie_id in ratings:
        saved_rating = int(ratings[movie_id]["rating"])
        st.session_state.setdefault(rating_key, saved_rating - 1)
        selected_star = st.feedback("stars", key=rating_key)
        st.caption(f"Your rating: {saved_rating} / 5")
        if selected_star is not None and selected_star + 1 != saved_rating:
            if save_or_update_card_rating(
                movie_id,
                movie["title"],
                selected_star + 1,
                ratings,
                predicted_rating=float(movie["score"]),
                client=client,
            ):
                st.session_state.pop(PENDING_RATING_KEY, None)
                st.rerun()
        return

    selected_star = st.feedback("stars", key=rating_key)
    st.caption("Click a star to rate this movie.")

    if selected_star is None:
        return

    if save_or_update_card_rating(
        movie_id,
        movie["title"],
        selected_star + 1,
        ratings,
        predicted_rating=float(movie["score"]),
        client=client,
    ):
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
            render_movie_metadata(movie)
            st.write(f"**Predicted rating:** {float(movie['score']):.2f}")
            evidence = recommendation_evidence(movie, genres)
            with st.expander("Why this movie?"):
                if evidence["matched_genres"]:
                    st.write(
                        "Matches your selected genres: " + ", ".join(evidence["matched_genres"])
                    )
                st.write(evidence["scoring_explanation"])
                if evidence["training_rating_count"] is not None:
                    st.caption(
                        f"{evidence['training_rating_count']:,} ratings in the training data."
                    )
            render_card_rating(movie, genres, ratings, client=client)
            render_watchlist_toggle_button(
                int(movie["movie_id"]),
                movie["title"],
                st.session_state.get(WATCHLIST_KEY, {}),
                key_prefix="onboarding_card_watchlist",
                client=client,
            )


def _resolve_card_poster(
    client: RecommenderAPIClient,
    movie_id: int,
    movie: dict[str, Any],
) -> str | None:
    url = movie.get("poster_url") or ""
    if re.fullmatch(r"https://image\.tmdb\.org/t/p/w185/[A-Za-z0-9]+\.(jpg|png)", url):
        return url.replace("/w185/", "/w500/")
    if movie.get("has_poster"):
        return grid_poster(client.base_url, movie_id, None)
    return None


@st.cache_data(show_spinner=False)
def community_ranking():
    path = Path(__file__).parent / "assets" / "top-rated.json"
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(ttl=300, max_entries=16, show_spinner=False)
def available_providers(
    base_url: str,
    region: str,
    _client: RecommenderAPIClient,
) -> list[str]:
    response = _client.get_providers(region=region)
    if not isinstance(response, dict) or not isinstance(response.get("providers"), list):
        return []
    return [str(item) for item in response["providers"] if str(item).strip()]


@st.cache_data(ttl=300, max_entries=8, show_spinner=False)
def community_metadata(
    base_url: str,
    movie_ids: tuple[int, ...],
    region: str,
    _client: RecommenderAPIClient,
) -> dict[int, dict[str, Any]]:
    if not movie_ids:
        return {}
    response = _client.get_catalog_movies(list(movie_ids), region=region)
    if not isinstance(response, dict) or not isinstance(response.get("movies"), list):
        return {}
    return {
        int(item["movie_id"]): item
        for item in response["movies"]
        if isinstance(item, dict) and "movie_id" in item
    }


def _build_unified_grid_card(
    movie: dict[str, Any],
    *,
    rank: int,
    client: RecommenderAPIClient | None = None,
    user_rating: int | None = None,
    in_watchlist: bool = False,
    can_watchlist: bool = True,
    can_delete: bool = False,
    stamp_label: str | None = None,
    stamp_accent: bool = False,
    rating_hint: str = "",
    predicted_rating: float | None = None,
) -> dict[str, Any]:
    movie_id = int(movie["movie_id"])
    poster = _resolve_card_poster(client, movie_id, movie) if client is not None else None
    card: dict[str, Any] = {
        "movie_id": movie_id,
        "rank": rank,
        "title": str(movie["title"]),
        "genres": list(movie.get("genres") or []),
        "release_year": movie.get("release_year"),
        "directors": list(movie.get("directors") or []),
        "cast": list(movie.get("cast") or []),
        "runtime_minutes": movie.get("runtime_minutes"),
        "overview": movie.get("overview"),
        "watch_providers": movie.get("watch_providers"),
        "is_new_release": bool(movie.get("is_new_release", False)),
        "poster": poster,
        "alternate_poster": alternate_poster(movie),
        "user_rating": user_rating,
        "can_rate": True,
        "in_watchlist": in_watchlist,
        "can_watchlist": can_watchlist,
        "can_delete": can_delete,
        "stamp_label": stamp_label,
        "stamp_accent": stamp_accent,
        "rating_hint": rating_hint,
    }
    if predicted_rating is not None:
        card["predicted_rating"] = float(predicted_rating)
    return card


def _mount_recommendation_grid(component, *, key: str, data: dict[str, Any]):
    try:
        return component(
            key=key,
            data=data,
            on_rating_change=lambda: None,
            on_watchlist_change=lambda: None,
            on_delete_rating_change=lambda: None,
            on_skip_change=lambda: None,
        )
    except TypeError:
        try:
            return component(
                key=key,
                data=data,
                on_rating_change=lambda: None,
                on_watchlist_change=lambda: None,
                on_delete_rating_change=lambda: None,
            )
        except TypeError:
            try:
                return component(
                    key=key,
                    data=data,
                    on_rating_change=lambda: None,
                    on_watchlist_change=lambda: None,
                )
            except TypeError:
                return component(
                    key=key,
                    data=data,
                    on_rating_change=lambda: None,
                )


def _handle_grid_watchlist_event(
    event: Any,
    movies_by_id: dict[int, dict[str, Any]],
    watchlist: dict[int, dict[str, Any]],
    *,
    region: str | None = None,
    client: RecommenderAPIClient | None = None,
) -> bool:
    if not isinstance(event, dict):
        return False
    movie_id = event.get("movie_id")
    action = event.get("action")
    if type(movie_id) is not int or action not in {"add", "remove"}:
        return False
    movie = movies_by_id.get(movie_id)
    if movie is None:
        return False
    if action == "add":
        if movie_id in watchlist:
            return False
        return persist_watchlist_add(movie_id, str(movie["title"]), region=region, client=client)
    if movie_id not in watchlist:
        return False
    return persist_watchlist_remove(movie_id, client=client)


def render_community_shelf(client, ratings, *, region: str | None = None):
    active_region = (
        region
        or st.session_state.get(REGION_INPUT_KEY)
        or st.session_state.get(STREAMING_REGION_KEY)
        or DEFAULT_REGION
    )
    if active_region not in SUPPORTED_REGIONS:
        active_region = DEFAULT_REGION
    ranking = community_ranking()
    description = (
        f"At least {ranking['minimum_votes']:,} ratings per film. Rankings give more weight "
        "to averages supported by more votes."
    )
    movies = ranking["movies"]
    component = load_recommendation_grid()
    if component is None:
        st.subheader("Top rated on MovieLens")
        st.caption(description)
        for movie in movies:
            st.write(
                f"{movie['rank']}. {movie['title']} · {movie['average']:.2f}/5 "
                f"from {movie['votes']:,} ratings"
            )
        return

    movie_ids = tuple(int(movie["movie_id"]) for movie in movies)
    try:
        if isinstance(client, RecommenderAPIClient):
            enriched_by_id = community_metadata(client.base_url, movie_ids, active_region, client)
        else:
            raw_meta = client.get_catalog_movies(list(movie_ids), region=active_region)
            enriched_by_id = (
                {
                    int(item["movie_id"]): item
                    for item in raw_meta["movies"]
                    if isinstance(item, dict) and "movie_id" in item
                }
                if isinstance(raw_meta, dict) and isinstance(raw_meta.get("movies"), list)
                else {}
            )
    except APIError:
        enriched_by_id = {}

    watchlist = st.session_state.get(WATCHLIST_KEY, {})
    cards = []
    movies_by_id = {}
    for movie in movies:
        movie_id = int(movie["movie_id"])
        movies_by_id[movie_id] = movie
        enriched = enriched_by_id.get(movie_id, {})
        cards.append(
            {
                **movie,
                "directors": list(enriched.get("directors") or []),
                "cast": list(enriched.get("cast") or []),
                "runtime_minutes": enriched.get("runtime_minutes"),
                "overview": enriched.get("overview"),
                "watch_providers": enriched.get("watch_providers"),
                "is_new_release": bool(enriched.get("is_new_release", False)),
                "poster": _resolve_card_poster(client, movie_id, enriched),
                "alternate_poster": alternate_poster(movie),
                "user_rating": int(ratings[movie_id]["rating"]) if movie_id in ratings else None,
                "can_rate": True,
                "in_watchlist": movie_id in watchlist,
            }
        )
    result = _mount_recommendation_grid(
        component,
        key="community_ranking",
        data={"community": True, "movies": cards, "description": description},
    )
    if _handle_grid_watchlist_event(
        getattr(result, "watchlist", None),
        movies_by_id,
        watchlist,
        region=active_region,
        client=client,
    ):
        st.rerun()

    event = getattr(result, "rating", None)
    if not isinstance(event, dict):
        return
    mid, value = event.get("movie_id"), event.get("rating")
    if type(mid) is not int or type(value) is not int or not 1 <= value <= 5:
        return
    movie = next((item for item in movies if item["movie_id"] == mid), None)
    if movie and save_or_update_card_rating(mid, movie["title"], value, ratings, client=client):
        st.rerun()


def render_dashboard(
    client: RecommenderAPIClient,
    genres: list[str],
    ratings: dict[int, dict[str, Any]],
) -> None:
    st.html('<div class="page-head"><h1>Recommendations</h1></div>')
    st.caption(
        "The more movies you rate—whether good or bad—the better your recommendations become."
    )

    saved_region = st.session_state.get(STREAMING_REGION_KEY, DEFAULT_REGION)
    if saved_region not in SUPPORTED_REGIONS:
        saved_region = DEFAULT_REGION
    saved_providers = list(st.session_state.get(STREAMING_PROVIDERS_KEY, []))

    if len(ratings) < MIN_RATINGS:
        st.info(f"Rate {MIN_RATINGS - len(ratings)} more to get your first recommendations.")
        st.button(
            "Rate movies",
            type="primary",
            on_click=go_to,
            args=("Rate Movies",),
        )
        render_community_shelf(client, ratings)
        return

    if REGION_INPUT_KEY not in st.session_state:
        st.session_state[REGION_INPUT_KEY] = saved_region
    if PROVIDERS_INPUT_KEY not in st.session_state:
        st.session_state[PROVIDERS_INPUT_KEY] = list(saved_providers)

    current_region = st.session_state.get(REGION_INPUT_KEY, saved_region)
    if current_region not in SUPPORTED_REGIONS:
        current_region = DEFAULT_REGION
    try:
        if isinstance(client, RecommenderAPIClient):
            region_providers = available_providers(client.base_url, current_region, client)
        else:
            raw_providers = client.get_providers(region=current_region)
            region_providers = (
                [str(item) for item in raw_providers["providers"] if str(item).strip()]
                if isinstance(raw_providers, dict)
                and isinstance(raw_providers.get("providers"), list)
                else []
            )
    except APIError:
        region_providers = []
    provider_options = list(
        dict.fromkeys([*region_providers, *st.session_state.get(PROVIDERS_INPUT_KEY, [])])
    )

    with st.sidebar:
        st.html('<p class="sidebar-section-label">Streaming filter</p>')
        selected_region = st.selectbox(
            "Region",
            options=list(SUPPORTED_REGIONS),
            key=REGION_INPUT_KEY,
            help="Show streaming availability and filter subscriptions for this country.",
        )
        selected_providers = list(
            st.multiselect(
                "My streaming services",
                options=provider_options,
                key=PROVIDERS_INPUT_KEY,
                placeholder="All services",
                help="Filter recommendations to movies currently streamable on your subscriptions.",
            )
        )

    limit = DEFAULT_RECOMMENDATION_LIMIT

    if selected_region != saved_region or selected_providers != saved_providers:
        if client.token:
            persist_streaming_preferences(selected_region, selected_providers, client=client)
        else:
            st.session_state[STREAMING_REGION_KEY] = selected_region
            st.session_state[STREAMING_PROVIDERS_KEY] = selected_providers

    try:
        candidates = genres or client.get_genres()["genres"]
        if client.token:
            response = client.recommend_for_me(
                top_k=limit,
                genres=candidates,
                region=selected_region,
                providers=selected_providers,
            )
        else:
            response = client.recommend_new_user(
                genres=candidates,
                ratings={movie_id: entry["rating"] for movie_id, entry in ratings.items()},
                top_k=limit,
                region=selected_region,
                providers=selected_providers,
            )
    except APIError as error:
        _handle_api_error(error, error.detail)
        return

    movies = response.get("recommendations", [])
    if not movies:
        if selected_providers:
            st.info(
                f"No unrated recommendations match your selected genres on "
                f"{', '.join(selected_providers)} in {selected_region}."
            )
        else:
            st.info("No unrated movies match your selected genres.")
        render_community_shelf(client, ratings)
        return

    component = load_recommendation_grid()
    if component is None:
        for rank, movie in enumerate(movies, start=1):
            render_movie_card(rank, movie, client, genres, ratings)
        render_community_shelf(client, ratings)
        return

    watchlist = st.session_state.get(WATCHLIST_KEY, {})
    cards = []
    movies_by_id = {}
    for rank, movie in enumerate(movies, start=1):
        movie_id = int(movie["movie_id"])
        movies_by_id[movie_id] = movie
        poster = _resolve_card_poster(client, movie_id, movie)
        cards.append(
            {
                **recommendation_evidence(movie, genres),
                "movie_id": movie_id,
                "rank": rank,
                "title": movie["title"],
                "score": float(movie["score"]),
                "genres": movie.get("genres") or [],
                "release_year": movie.get("release_year"),
                "directors": list(movie.get("directors") or []),
                "cast": list(movie.get("cast") or []),
                "runtime_minutes": movie.get("runtime_minutes"),
                "overview": movie.get("overview"),
                "watch_providers": movie.get("watch_providers"),
                "is_new_release": bool(movie.get("is_new_release", False)),
                "poster": poster,
                "alternate_poster": alternate_poster(movie),
                "user_rating": int(ratings[movie_id]["rating"]) if movie_id in ratings else None,
                "can_rate": True,
                "in_watchlist": movie_id in watchlist,
            }
        )

    result = _mount_recommendation_grid(
        component,
        key="onboarding_recommendation_grid",
        data={"movies": cards},
    )
    st.caption(
        f"Scores estimate your rating out of 5 · Model {response.get('model_version', 'unknown')}"
    )
    render_community_shelf(client, ratings)

    if _handle_grid_watchlist_event(
        getattr(result, "watchlist", None),
        movies_by_id,
        watchlist,
        region=selected_region,
        client=client,
    ):
        st.rerun()

    event = getattr(result, "rating", None)
    if not isinstance(event, dict):
        return

    movie_id, rating = event.get("movie_id"), event.get("rating")
    if type(movie_id) is not int or type(rating) is not int or not 1 <= rating <= 5:
        return
    movie = movies_by_id.get(movie_id)
    if movie is None:
        return

    if save_or_update_card_rating(
        movie_id,
        movie["title"],
        rating,
        ratings,
        predicted_rating=float(movie["score"]),
        client=client,
    ):
        st.rerun()


def render_watchlist(
    client: RecommenderAPIClient,
    ratings: dict[int, dict[str, Any]],
    watchlist: dict[int, dict[str, Any]],
) -> None:
    st.html(
        '<header class="taste-header"><h1>Watchlist</h1>'
        "<p>Movies you want to watch next. Rate a film to move it to My Ratings.</p></header>"
    )

    active_region = (
        st.session_state.get(REGION_INPUT_KEY)
        or st.session_state.get(STREAMING_REGION_KEY)
        or DEFAULT_REGION
    )
    if active_region not in SUPPORTED_REGIONS:
        active_region = DEFAULT_REGION

    items: list[dict[str, Any]]
    if getattr(client, "token", None):
        try:
            response = client.get_watchlist(region=active_region)
            raw_items = response.get("items")
            if isinstance(raw_items, list):
                items = raw_items
                st.session_state[WATCHLIST_KEY] = watchlist_list_to_map(items)
            else:
                items = list(watchlist.values())
        except APIError as error:
            _handle_api_error(error, "Could not load your watchlist. Please try again.")
            items = list(watchlist.values())
    else:
        items = list(watchlist.values())

    if not items:
        st.info(
            "Your watchlist is empty. Save movies from Recommendations or Rate Movies to watch next."
        )
        col1, col2 = st.columns(2)
        if len(ratings) >= MIN_RATINGS:
            col1.button(
                "Browse recommendations",
                type="primary",
                on_click=go_to,
                args=("Recommendations",),
                key="onboarding_watchlist_to_recs",
            )
            col2.button(
                "Rate movies",
                on_click=go_to,
                args=("Rate Movies",),
                key="onboarding_watchlist_to_rate",
            )
        else:
            col1.button(
                "Rate movies",
                type="primary",
                on_click=go_to,
                args=("Rate Movies",),
                key="onboarding_watchlist_to_rate",
            )
        return

    st.metric("Saved to watch", len(items))
    component = load_recommendation_grid()
    if component is not None:
        cards = []
        items_by_id: dict[int, dict[str, Any]] = {}
        for rank, item in enumerate(items, start=1):
            movie_id = int(item["movie_id"])
            items_by_id[movie_id] = item
            cards.append(
                _build_unified_grid_card(
                    item,
                    rank=rank,
                    client=client,
                    user_rating=None,
                    in_watchlist=True,
                    can_watchlist=True,
                    stamp_label=f"#{rank:02d} · Saved",
                    rating_hint="Rate when watched",
                )
            )
        result = _mount_recommendation_grid(
            component,
            key="watchlist_grid",
            data={
                "layout": "grid",
                "columns": 5,
                "title": "Up next",
                "description": (
                    "Click bookmark to remove · Click stars once watched · "
                    "Click poster for streaming & credits"
                ),
                "movies": cards,
            },
        )
        if _handle_grid_watchlist_event(
            getattr(result, "watchlist", None),
            items_by_id,
            st.session_state.get(WATCHLIST_KEY, watchlist),
            region=active_region,
            client=client,
        ):
            st.rerun()
        event = getattr(result, "rating", None)
        if isinstance(event, dict):
            mid, chosen = event.get("movie_id"), event.get("rating")
            if type(mid) is int and type(chosen) is int and 1 <= chosen <= 5:
                item = items_by_id.get(mid)
                if item is not None:
                    changed = save_or_update_card_rating(
                        mid,
                        str(item["title"]),
                        chosen,
                        ratings,
                        client=client,
                    )
                    if not changed and mid in ratings and int(ratings[mid]["rating"]) == chosen:
                        changed = persist_watchlist_remove(mid, client=client)
                        _clear_rating_widget_state(mid)
                    if changed:
                        st.session_state.pop(PENDING_RATING_KEY, None)
                        st.rerun()
        return

    for i, item in enumerate(items):
        if i % 2 == 0:
            columns = st.columns(2)
        movie_id = int(item["movie_id"])
        title = str(item["title"])
        with columns[i % 2].container(
            border=True, height="stretch", key=f"watchlist_entry_{movie_id}"
        ):
            with render_poster(item, client):
                st.subheader(title)
                render_movie_metadata(item)
                st.caption("Watched it? Rate now")
                selected_star = st.feedback(
                    "stars",
                    key=f"onboarding_watchlist_rating:{movie_id}",
                )
                if selected_star is not None:
                    chosen = selected_star + 1
                    changed = save_or_update_card_rating(
                        movie_id,
                        title,
                        chosen,
                        ratings,
                        client=client,
                    )
                    if (
                        not changed
                        and movie_id in ratings
                        and int(ratings[movie_id]["rating"]) == chosen
                    ):
                        changed = persist_watchlist_remove(movie_id, client=client)
                        _clear_rating_widget_state(movie_id)
                    if changed:
                        st.session_state.pop(PENDING_RATING_KEY, None)
                        st.rerun()
                if st.button("Remove", key=f"onboarding_watchlist_remove:{movie_id}"):
                    if persist_watchlist_remove(movie_id, client=client):
                        st.rerun()


def build_taste_profile_stats(
    ratings: dict[int, dict[str, Any]],
    metadata_by_id: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Compute rating distribution, top genres, favorite directors, and recurring cast."""
    distribution = {star: 0 for star in range(1, 6)}
    genre_totals: dict[str, list[float]] = {}
    director_totals: dict[str, list[float]] = {}
    cast_totals: dict[str, list[float]] = {}

    for movie_id, entry in ratings.items():
        score = int(entry["rating"])
        if 1 <= score <= 5:
            distribution[score] += 1

        meta = metadata_by_id.get(int(movie_id)) or {}
        for genre in meta.get("genres") or []:
            name = str(genre).strip()
            if name:
                bucket = genre_totals.setdefault(name, [0.0, 0.0])
                bucket[0] += score
                bucket[1] += 1

        for director in (meta.get("directors") or [])[:3]:
            name = str(director).strip()
            if name:
                bucket = director_totals.setdefault(name, [0.0, 0.0])
                bucket[0] += score
                bucket[1] += 1

        for actor in (meta.get("cast") or [])[:5]:
            name = str(actor).strip()
            if name:
                bucket = cast_totals.setdefault(name, [0.0, 0.0])
                bucket[0] += score
                bucket[1] += 1

    def _rank_bucket(totals: dict[str, list[float]], limit: int) -> list[dict[str, Any]]:
        rows = [
            {
                "name": name,
                "avg_rating": round(total_score / count, 2),
                "count": int(count),
            }
            for name, (total_score, count) in totals.items()
            if count > 0
        ]
        rows.sort(
            key=lambda item: (
                0 if item["count"] >= 2 else 1,
                -item["avg_rating"],
                -item["count"],
                item["name"].casefold(),
            )
        )
        return rows[:limit]

    return {
        "distribution": distribution,
        "top_genres": _rank_bucket(genre_totals, limit=5),
        "top_directors": _rank_bucket(director_totals, limit=4),
        "top_cast": _rank_bucket(cast_totals, limit=6),
    }


def _load_rated_movie_metadata(
    client: RecommenderAPIClient | None,
    movie_ids: tuple[int, ...],
    *,
    region: str = DEFAULT_REGION,
) -> dict[int, dict[str, Any]]:
    if client is None or not movie_ids:
        return {}
    try:
        if isinstance(client, RecommenderAPIClient):
            return community_metadata(client.base_url, movie_ids, region, client)
        raw = client.get_catalog_movies(list(movie_ids), region=region)
        if isinstance(raw, dict) and isinstance(raw.get("movies"), list):
            return {
                int(item["movie_id"]): item
                for item in raw["movies"]
                if isinstance(item, dict) and "movie_id" in item
            }
    except APIError:
        return {}
    return {}


def render_taste_profile(
    genres: list[str],
    ratings: dict[int, dict[str, Any]],
    *,
    client: RecommenderAPIClient | None = None,
) -> None:
    """Render the Editorial Cinema Taste Profile bento inside My Ratings."""
    if not ratings:
        return

    movie_ids = tuple(sorted(int(mid) for mid in ratings))
    metadata_by_id = _load_rated_movie_metadata(client, movie_ids)
    stats = build_taste_profile_stats(ratings, metadata_by_id)

    dist = stats["distribution"]
    max_count = max(dist.values()) if dist else 0
    hist_cols: list[str] = []
    for star in range(1, 6):
        count = dist[star]
        pct = round((count / max_count) * 100) if max_count > 0 else 0
        if count == 0:
            fill_cls = "hist-fill is-empty"
        elif count == max_count:
            fill_cls = "hist-fill is-lead"
        else:
            fill_cls = "hist-fill"
        height_style = f"height:{max(pct, 8)}%" if count > 0 else "height:4%"
        hist_cols.append(
            f'<div class="hist-col">'
            f'<span class="hist-count">{count}</span>'
            f'<div class="hist-track"><div class="{fill_cls}" style="{height_style}"></div></div>'
            f'<span class="hist-label">{star}★</span>'
            f"</div>"
        )

    top_genres = stats["top_genres"]
    if top_genres:
        genre_rows = []
        for idx, item in enumerate(top_genres):
            width_pct = min(100, max(10, round((item["avg_rating"] / 5.0) * 100)))
            film_word = "film" if item["count"] == 1 else "films"
            row_cls = "affinity-row is-lead" if idx == 0 else "affinity-row"
            genre_rows.append(
                f'<div class="{row_cls}">'
                f'<div class="affinity-head">'
                f'<span class="affinity-name">{escape(item["name"])}</span>'
                f'<span class="affinity-stat"><strong>{item["avg_rating"]:.1f}</strong> · '
                f"{item['count']} {film_word}</span>"
                f"</div>"
                f'<div class="affinity-track">'
                f'<div class="affinity-fill" style="width:{width_pct}%"></div>'
                f"</div>"
                f"</div>"
            )
        genres_body = f'<div class="affinity-list">{"".join(genre_rows)}</div>'
    elif genres:
        pills = "".join(f'<span class="cast-pill">{escape(g)}</span>' for g in genres[:6])
        genres_body = (
            f'<p class="taste-empty">Selected genres</p><div class="cast-pills">{pills}</div>'
        )
    else:
        genres_body = '<p class="taste-empty">Rate more movies to see your top-rated genres.</p>'

    top_directors = stats["top_directors"]
    top_cast = stats["top_cast"]
    if top_directors:
        director_rows = []
        for item in top_directors:
            film_word = "film" if item["count"] == 1 else "films"
            director_rows.append(
                f'<div class="credit-item">'
                f'<span class="credit-name">{escape(item["name"])}</span>'
                f'<span class="credit-stat"><strong>{item["avg_rating"]:.1f}</strong> · '
                f"{item['count']} {film_word}</span>"
                f"</div>"
            )
        directors_html = f'<div class="credit-list">{"".join(director_rows)}</div>'
    else:
        directors_html = (
            '<p class="taste-empty">Director insights appear once rated films have metadata.</p>'
        )

    if top_cast:
        cast_html = (
            '<p class="taste-card-title" style="margin-top:4px">Recurring cast</p>'
            '<div class="cast-pills">'
            + "".join(
                f'<span class="cast-pill">{escape(item["name"])} '
                f"<strong>{item['avg_rating']:.1f}</strong></span>"
                for item in top_cast
            )
            + "</div>"
        )
    else:
        cast_html = ""

    st.subheader("Your taste profile")
    st.html(
        f"""
        <section class="taste-grid" aria-label="Your taste profile">
          <div class="taste-card">
            <p class="taste-card-title">Rating distribution</p>
            <p class="taste-card-sub">Spread across your {len(ratings)} saved ratings</p>
            <div class="hist-bars">{"".join(hist_cols)}</div>
          </div>
          <div class="taste-card">
            <p class="taste-card-title">Top genres</p>
            <p class="taste-card-sub">Ranked by average rating and film count</p>
            {genres_body}
          </div>
          <div class="taste-card">
            <p class="taste-card-title">Favorite directors</p>
            <p class="taste-card-sub">Filmmakers and cast you rate highest</p>
            {directors_html}
            {cast_html}
          </div>
        </section>
        """
    )


def render_my_ratings(
    genres: list[str],
    ratings: dict[int, dict[str, Any]],
    *,
    client: RecommenderAPIClient | None = None,
) -> None:
    st.html(
        '<header class="taste-header"><h1>My Ratings</h1>'
        "<p>Your taste profile and film diary. Revisit a score or compare it with the original "
        "prediction.</p></header>"
    )

    if not ratings:
        st.info("Your saved ratings will appear here.")
        st.button("Rate movies", on_click=go_to, args=("Rate Movies",))
        return

    scores = [entry["rating"] for entry in ratings.values()]
    total, average, highest = st.columns(3)
    total.metric("Films rated", len(scores))
    average.metric("Average rating", f"{sum(scores) / len(scores):.1f} / 5")
    highest.metric("Highest rating", f"{max(scores)} / 5")

    render_taste_profile(genres, ratings, client=client)

    ordered = sorted(ratings.items(), key=lambda item: item[1]["title"].casefold())
    component = load_recommendation_grid()
    if component is not None:
        active_region = (
            st.session_state.get(REGION_INPUT_KEY)
            or st.session_state.get(STREAMING_REGION_KEY)
            or DEFAULT_REGION
        )
        if active_region not in SUPPORTED_REGIONS:
            active_region = DEFAULT_REGION
        movie_ids = tuple(sorted(int(mid) for mid in ratings))
        metadata_by_id = _load_rated_movie_metadata(client, movie_ids, region=active_region)
        cards = []
        entries_by_id: dict[int, dict[str, Any]] = {}
        for rank, (movie_id, entry) in enumerate(ordered, start=1):
            mid = int(movie_id)
            entries_by_id[mid] = entry
            meta = metadata_by_id.get(mid, {})
            year_match = re.search(r"\((\d{4})\)\s*$", entry["title"])
            merged_movie = {
                **meta,
                "movie_id": mid,
                "title": entry["title"],
                "release_year": meta.get("release_year")
                or (int(year_match[1]) if year_match else None),
            }
            saved_score = int(entry["rating"])
            predicted = entry.get("predicted_rating")
            stamp = (
                f"{saved_score}/5 · pred {float(predicted):.1f}"
                if predicted is not None
                else f"{saved_score}/5"
            )
            cards.append(
                _build_unified_grid_card(
                    merged_movie,
                    rank=rank,
                    client=client,
                    user_rating=saved_score,
                    in_watchlist=False,
                    can_watchlist=False,
                    can_delete=True,
                    stamp_label=stamp,
                    stamp_accent=True,
                    predicted_rating=float(predicted) if predicted is not None else None,
                )
            )
        result = _mount_recommendation_grid(
            component,
            key="my_ratings_grid",
            data={
                "layout": "grid",
                "columns": 5,
                "title": "Your rated films",
                "description": (
                    "Click any star to update instantly · Trash icon removes rating · "
                    "Click poster to Inspect"
                ),
                "movies": cards,
            },
        )
        delete_event = getattr(result, "delete_rating", None)
        if isinstance(delete_event, dict):
            del_id = delete_event.get("movie_id")
            if type(del_id) is int and del_id in entries_by_id:
                if delete_saved_rating(del_id, client=client):
                    st.rerun()
        rating_event = getattr(result, "rating", None)
        if isinstance(rating_event, dict):
            mid, value = rating_event.get("movie_id"), rating_event.get("rating")
            if type(mid) is int and type(value) is int and 1 <= value <= 5:
                entry = entries_by_id.get(mid)
                if entry is not None and save_or_update_card_rating(
                    mid,
                    str(entry["title"]),
                    value,
                    ratings,
                    predicted_rating=entry.get("predicted_rating"),
                    client=client,
                ):
                    st.session_state.pop(PENDING_RATING_KEY, None)
                    st.rerun()

        if len(ratings) >= MIN_RATINGS:
            st.button(
                "View recommendations",
                type="primary",
                on_click=go_to,
                args=("Recommendations",),
                key="onboarding_my_ratings_to_recs",
            )
        else:
            remaining_to_start = MIN_RATINGS - len(ratings)
            movie_label = "movie" if remaining_to_start == 1 else "movies"
            st.info(
                f"Rate {remaining_to_start} more {movie_label} in Rate Movies to see recommendations."
            )
            st.button(
                "Rate movies",
                type="primary",
                on_click=go_to,
                args=("Rate Movies",),
                key="onboarding_my_ratings_to_onboarding",
            )
        return

    st.subheader("Your rated films")

    updated: dict[int, dict[str, Any]] = {}
    for i, (movie_id, entry) in enumerate(ordered):
        if i % 2 == 0:
            columns = st.columns(2)
        with columns[i % 2].container(border=True, height="stretch", key=f"diary_entry_{movie_id}"):
            art_col, rating_col = st.columns([1, 3])
            year = re.search(r"\((\d{4})\)\s*$", entry["title"])
            poster = alternate_poster(
                {"movie_id": movie_id, "release_year": year[1] if year else None}
            )
            image = (
                f'<img src="{escape(poster, quote=True)}" alt="" loading="lazy">' if poster else ""
            )
            art_col.html(
                f'<div class="diary-cover" style="--h:{int(movie_id) * 47 % 360}">{image}</div>'
            )
            with rating_col:
                title = escape(entry["title"], quote=True)
                st.html(f'<h3 class="diary-title" title="{title}">{title}</h3>')
                edit_key = f"onboarding_edit_rating:{movie_id}"
                st.session_state.setdefault(edit_key, int(entry["rating"]) - 1)
                selected_star = st.feedback("stars", key=edit_key)
                rating = int(entry["rating"]) if selected_star is None else selected_star + 1

                predicted = entry.get("predicted_rating")
                if predicted is not None:
                    difference = entry["rating"] - predicted
                    st.caption(
                        f"Original prediction: {predicted:.2f} · "
                        f"Your saved rating: {entry['rating']}/5 · "
                        f"Difference: {difference:+.2f}"
                    )

                else:
                    st.caption("Rated without a prediction")

                if st.button("Delete", key=f"onboarding_delete_rating:{movie_id}"):
                    if delete_saved_rating(movie_id, client=client):
                        st.rerun()

            updated[movie_id] = {**entry, "rating": rating}

    if len(ratings) >= MIN_RATINGS:
        if st.button(
            "Save edits and view recommendations",
            type="primary",
            key="onboarding_save_edits",
        ):
            if persist_rating_updates(updated, client=client):
                st.session_state.pop(PENDING_RATING_KEY, None)
                st.session_state[NEXT_PAGE_KEY] = "Recommendations"
                st.rerun()
    else:
        remaining_to_start = MIN_RATINGS - len(ratings)
        movie_label = "movie" if remaining_to_start == 1 else "movies"
        st.info(
            f"Rate {remaining_to_start} more {movie_label} in Rate Movies to see recommendations."
        )
        if st.button("Save edits", type="primary", key="onboarding_save_edits"):
            if persist_rating_updates(updated, client=client):
                st.session_state.pop(PENDING_RATING_KEY, None)
                st.rerun()
        st.button(
            "Rate movies",
            on_click=go_to,
            args=("Rate Movies",),
            key="onboarding_my_ratings_to_onboarding",
        )


def render_footer_credits() -> None:
    with st.container(key="editorial_footer"):
        render_credits()


def main() -> None:
    st.set_page_config(
        page_title="Movie Recommender",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(PAGE_STYLE, unsafe_allow_html=True)

    if not render_auth_gate(show_account=False):
        render_footer_credits()
        return

    client = get_api_client(
        base_url=os.getenv("API_URL", BACKEND_URL),
        token=st.session_state.get(AUTH_TOKEN_KEY),
    )
    genres = st.session_state.get(GENRES_KEY, [])
    ratings = st.session_state.get(RATINGS_KEY, {})
    watchlist = st.session_state.get(WATCHLIST_KEY, {})

    default_page = "Recommendations" if len(ratings) >= MIN_RATINGS else "Rate Movies"
    next_page = st.session_state.pop(NEXT_PAGE_KEY, None)
    if next_page is not None:
        st.session_state[PAGE_KEY] = next_page
    else:
        st.session_state.setdefault(PAGE_KEY, default_page)

    if st.session_state[PAGE_KEY] not in PAGES:
        st.session_state[PAGE_KEY] = default_page

    def _format_nav(option: str) -> str:
        if option == "Watchlist" and watchlist:
            return f"Watchlist · {len(watchlist)}"
        if option == "My Ratings" and ratings:
            return f"My Ratings · {len(ratings)}"
        return option

    page = st.session_state[PAGE_KEY]

    with st.sidebar:
        render_sidebar_brand()
        st.html('<p class="sidebar-section-label">Library</p>')
        with st.container(key="film_navigation"):
            for option in PAGES:
                slug = option.lower().replace(" ", "_")
                state_suffix = "active" if page == option else "idle"
                with st.container(key=f"nav_item_{slug}_{state_suffix}"):
                    st.button(
                        _format_nav(option),
                        key=f"nav_btn_{slug}",
                        use_container_width=True,
                        on_click=go_to,
                        args=(option,),
                    )

    if page == "Rate Movies":
        render_onboarding(client, genres, ratings)
    elif page == "Recommendations":
        render_dashboard(client, genres, ratings)
    elif page == "Watchlist":
        render_watchlist(client, ratings, watchlist)
    else:
        render_my_ratings(genres, ratings, client=client)

    with st.sidebar:
        render_sidebar_account()

    render_footer_credits()


if __name__ == "__main__":
    main()
