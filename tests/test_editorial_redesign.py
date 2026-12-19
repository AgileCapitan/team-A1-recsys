from __future__ import annotations

import tomllib
from pathlib import Path

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from api.auth_db import UserStore
from api.main import app, get_user_store
from app import main as app_main
from app import onboarding_auth
from app.api_client import RecommenderAPIClient

ROOT = Path(__file__).resolve().parents[1]
GRID_DIR = ROOT / "app" / "recommendation_grid"


class _FastAPISessionAdapter:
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


def test_streamlit_config_uses_screening_room_dark_ink_tokens():
    config = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    theme = config["theme"]
    assert theme["base"] == "dark"
    assert theme["primaryColor"] == "#4e9af1"
    assert theme["backgroundColor"] == "#0b0d14"
    assert theme["secondaryBackgroundColor"] == "#07080d"
    assert theme["textColor"] == "#eef0f5"


def test_screening_room_grid_jsx_and_css_unslop_contracts():
    jsx = (GRID_DIR / "grid.jsx").read_text(encoding="utf-8")
    css = (GRID_DIR / "grid.css").read_text(encoding="utf-8")

    # Screening Room archival hero ledger & quiet streaming dot (no rainbow pills or radial glows)
    assert "radial-gradient" not in css
    assert "provider-netflix" not in css
    assert "text-transform:uppercase" not in css
    assert ".hero-ledger" in css
    assert ".card-index-stamp" in css
    assert ".card-stream-quiet" in css
    assert ".service-dot" in css
    assert ".watchlist-icon" in css
    assert "BookmarkIcon" in jsx

    # Accessible Movie Details Modal
    assert "MovieDetailModal" in jsx
    assert 'role="dialog"' in jsx
    assert 'aria-modal="true"' in jsx
    assert "Inspect" in jsx
    assert "Why this pick" in jsx
    assert "Why this movie?" in jsx
    assert ".modal-backdrop" in css
    assert ".modal-card" in css

    # Zero-jitter star hover & long streaming label truncation guards
    assert "{captionText && <span" not in jsx
    assert "star-caption is-empty" in jsx
    assert ".star-caption.is-empty" in css
    assert ".card-stream-label" in css
    assert "text-overflow:ellipsis" in css


def test_login_mosaic_posters_returns_curated_urls():
    posters = onboarding_auth._login_mosaic_posters()
    assert len(posters) == 12
    assert all(
        url.startswith("https://images.metahub.space/poster/medium/tt") for url, _ in posters
    )


def _run_login_and_footer() -> None:
    import streamlit as st

    from app.main import PAGE_STYLE, render_footer_credits
    from app.onboarding_auth import render_auth_gate

    st.markdown(PAGE_STYLE, unsafe_allow_html=True)
    render_auth_gate()
    render_footer_credits()


def test_split_screen_login_and_footer_credits_render_cleanly(tmp_path, monkeypatch):
    store = UserStore(tmp_path / "redesign_auth.sqlite3")
    app.dependency_overrides[get_user_store] = lambda: store
    try:
        adapter = _FastAPISessionAdapter(TestClient(app))
        monkeypatch.setattr(
            onboarding_auth,
            "get_api_client",
            lambda *, base_url=None, token=None: RecommenderAPIClient(
                "http://backend:8000",
                session=adapter,
                token=token
                if token is not None
                else onboarding_auth.st.session_state.get(onboarding_auth.AUTH_TOKEN_KEY),
            ),
        )

        at = AppTest.from_function(_run_login_and_footer)
        at.run()
        assert not at.exception
        assert len(at.text_input) == 5
        assert any("JustWatch" in md.value for md in at.markdown)
        assert any("not endorsed or certified by TMDB" in md.value for md in at.markdown)

        # Registering transitions to the authenticated Screening Room sidebar with Log out.
        at.text_input[2].input("cinephile")
        at.text_input[3].input("super-secure-passphrase")
        at.text_input[4].input("super-secure-passphrase")
        next(btn for btn in at.button if btn.label == "Create account").click().run()

        assert not at.exception
        assert at.session_state[onboarding_auth.AUTH_KEY] == "cinephile"
        assert any(btn.label == "Log out" for btn in at.sidebar.button)
    finally:
        app.dependency_overrides.clear()


def test_main_page_style_enforces_unslop_dark_ink_shell():
    assert "#0f766e" not in app_main.PAGE_STYLE
    assert "#55394b" not in app_main.PAGE_STYLE
    assert "radial-gradient" not in app_main.PAGE_STYLE
    assert "text-transform: uppercase" not in app_main.PAGE_STYLE
    assert "background: #0b0d14;" in app_main.PAGE_STYLE
    assert "background: #07080d;" in app_main.PAGE_STYLE
    assert "grid-template-columns: 1.35fr 1fr 1fr;" in app_main.PAGE_STYLE
    assert ".hist-fill.is-lead" in app_main.PAGE_STYLE


def test_build_taste_profile_stats_computes_distribution_genres_directors_and_cast():
    ratings = {
        1: {"title": "Blade Runner 2049 (2017)", "rating": 5},
        2: {"title": "Arrival (2016)", "rating": 4},
        3: {"title": "Interstellar (2014)", "rating": 5},
        4: {"title": "Obscure Western (1975)", "rating": 5},
        5: {"title": "Average Comedy (2005)", "rating": 2},
    }
    metadata_by_id = {
        1: {
            "genres": ["Sci-Fi", "Thriller"],
            "directors": ["Denis Villeneuve"],
            "cast": ["Ryan Gosling", "Ana de Armas"],
        },
        2: {
            "genres": ["Sci-Fi", "Drama"],
            "directors": ["Denis Villeneuve"],
            "cast": ["Amy Adams", "Jeremy Renner"],
        },
        3: {
            "genres": ["Sci-Fi", "Adventure"],
            "directors": ["Christopher Nolan"],
            "cast": ["Matthew McConaughey", "Anne Hathaway"],
        },
        4: {
            "genres": ["Western"],
            "directors": ["Solo Director"],
            "cast": ["Solo Star"],
        },
        5: {
            "genres": ["Comedy"],
            "directors": ["Comedy Director"],
            "cast": ["Ryan Gosling"],
        },
    }

    stats = app_main.build_taste_profile_stats(ratings, metadata_by_id)
    assert stats["distribution"] == {1: 0, 2: 1, 3: 0, 4: 1, 5: 3}
    # Multi-film genre Sci-Fi (3 films, 4.67 avg) ranks ahead of single-film 5.0 Western.
    assert stats["top_genres"][0] == {"name": "Sci-Fi", "avg_rating": 4.67, "count": 3}
    # Multi-film director Denis Villeneuve (2 films, 4.5 avg) ranks ahead of single-film 5.0 directors.
    assert stats["top_directors"][0] == {"name": "Denis Villeneuve", "avg_rating": 4.5, "count": 2}
    # Recurring actor Ryan Gosling (2 films, 3.5 avg) ranks ahead of single-film actors.
    assert stats["top_cast"][0] == {"name": "Ryan Gosling", "avg_rating": 3.5, "count": 2}


def test_dashboard_omits_recommendation_count_slider_and_taste_profile(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    subheaders: list[str] = []
    slider_mock = Mock(side_effect=AssertionError("slider should not be called"))

    monkeypatch.setattr(app_main.st, "sidebar", Mock(__enter__=Mock(), __exit__=Mock()))
    monkeypatch.setattr(app_main.st, "slider", slider_mock)
    monkeypatch.setattr(app_main.st, "subheader", subheaders.append)
    monkeypatch.setattr(
        app_main,
        "load_recommendation_grid",
        lambda: lambda *, key, data, on_rating_change, on_watchlist_change: SimpleNamespace(),
    )
    monkeypatch.setattr(app_main, "render_community_shelf", lambda client, ratings: None)
    monkeypatch.setattr(app_main, "alternate_poster", lambda movie: None)

    client = Mock(base_url="http://backend", token="tok")
    client.get_providers.return_value = {"providers": ["Netflix"]}
    client.recommend_for_me.return_value = {
        "model_version": "v1",
        "recommendations": [
            {
                "movie_id": 30,
                "title": "Recommended Pick (2001)",
                "score": 4.4,
                "genres": ["Action"],
                "release_year": 2001,
            }
        ],
    }
    ratings = {
        1: {"title": "One (1995)", "rating": 5},
        2: {"title": "Two (1996)", "rating": 4},
        3: {"title": "Three (1997)", "rating": 4},
    }

    app_main.render_dashboard(client, ["Action"], ratings)

    slider_mock.assert_not_called()
    assert (
        client.recommend_for_me.call_args.kwargs["top_k"] == app_main.DEFAULT_RECOMMENDATION_LIMIT
    )
    assert "Your taste profile" not in subheaders


def _run_my_ratings_with_profile() -> None:
    import streamlit as st

    from app.main import render_my_ratings
    from app.onboarding_auth import GENRES_KEY, RATINGS_KEY, get_api_client

    render_my_ratings(
        st.session_state.get(GENRES_KEY, []),
        st.session_state.get(RATINGS_KEY, {}),
        client=get_api_client(),
    )


def test_my_ratings_renders_taste_profile_section(tmp_path, monkeypatch):
    store = UserStore(tmp_path / "taste_profile.sqlite3")
    app.dependency_overrides[get_user_store] = lambda: store
    app_main.community_metadata.clear()
    try:
        token, profile = store.register_user("profileuser", "profile-secret-password")
        store.save_rating(profile["id"], 10, 5, "Toy Action (1995)")
        store.save_rating(profile["id"], 20, 4, "Space Drama (2016)")
        adapter = _FastAPISessionAdapter(TestClient(app))
        monkeypatch.setattr(
            onboarding_auth,
            "get_api_client",
            lambda *, base_url=None, token=None: RecommenderAPIClient(
                "http://backend:8000",
                session=adapter,
                token=token
                if token is not None
                else onboarding_auth.st.session_state.get(onboarding_auth.AUTH_TOKEN_KEY),
            ),
        )
        monkeypatch.setattr(
            RecommenderAPIClient,
            "get_catalog_movies",
            lambda self, movie_ids, region=None: {
                "movies": [
                    {
                        "movie_id": 10,
                        "title": "Toy Action (1995)",
                        "genres": ["Sci-Fi", "Action"],
                        "directors": ["Denis Villeneuve"],
                        "cast": ["Ryan Gosling"],
                    },
                    {
                        "movie_id": 20,
                        "title": "Space Drama (2016)",
                        "genres": ["Sci-Fi", "Drama"],
                        "directors": ["Denis Villeneuve"],
                        "cast": ["Amy Adams"],
                    },
                ]
            },
        )

        at = AppTest.from_function(_run_my_ratings_with_profile)
        at.session_state[onboarding_auth.AUTH_KEY] = "profileuser"
        at.session_state[onboarding_auth.AUTH_TOKEN_KEY] = token
        at.session_state[onboarding_auth.GENRES_KEY] = ["Sci-Fi"]
        at.session_state[onboarding_auth.RATINGS_KEY] = {
            10: {"title": "Toy Action (1995)", "rating": 5},
            20: {"title": "Space Drama (2016)", "rating": 4},
        }
        at.run()

        assert not at.exception
        assert any("Your taste profile" in sh.value for sh in at.subheader)
        assert any("Your rated films" in sh.value for sh in at.subheader)
    finally:
        app_main.community_metadata.clear()
        app.dependency_overrides.clear()
