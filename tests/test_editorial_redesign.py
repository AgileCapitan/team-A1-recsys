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

        def _make_client(*, base_url=None, token=None):
            return RecommenderAPIClient(
                "http://backend:8000",
                session=adapter,
                token=token
                if token is not None
                else onboarding_auth.st.session_state.get(onboarding_auth.AUTH_TOKEN_KEY),
            )

        monkeypatch.setattr(onboarding_auth, "get_api_client", _make_client)
        monkeypatch.setattr(app_main, "get_api_client", _make_client)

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

        def _make_client(*, base_url=None, token=None):
            return RecommenderAPIClient(
                "http://backend:8000",
                session=adapter,
                token=token
                if token is not None
                else onboarding_auth.st.session_state.get(onboarding_auth.AUTH_TOKEN_KEY),
            )

        monkeypatch.setattr(onboarding_auth, "get_api_client", _make_client)
        monkeypatch.setattr(app_main, "get_api_client", _make_client)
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


def test_sidebar_toggle_css_is_always_visible_on_left_and_collapses_cleanly():
    style = app_main.PAGE_STYLE
    assert '[data-testid="stSidebar"][data-collapsed="false"]' in style
    assert '[data-testid="stSidebar"][data-collapsed="true"]' in style
    assert "min-width: 0 !important;" in style
    assert "justify-content: flex-start !important;" in style
    assert '[data-testid="stSidebarHeader"] [data-testid="stLogoSpacer"]' in style
    assert "visibility: visible !important;" in style
    assert ".st-key-film_navigation button" in style
    assert "align-items: stretch !important;" in style
    assert "min-width: 100% !important;" in style


def test_unified_five_column_grid_jsx_and_css_contracts():
    jsx = (GRID_DIR / "grid.jsx").read_text(encoding="utf-8")
    css = (GRID_DIR / "grid.css").read_text(encoding="utf-8")

    assert "export function CardGrid" in jsx
    assert 'data?.layout === "grid"' in jsx
    assert "TrashIcon" in jsx
    assert 'setTriggerValue("delete_rating"' in jsx
    assert ".poster-grid" in css
    assert "--grid-columns" in css
    assert ".delete-icon" in css
    assert "radial-gradient" not in css


def test_search_watchlist_and_my_ratings_mount_unified_five_column_grid(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    captured: list[tuple[str, dict]] = []
    next_result: dict[str, object] = {}
    reruns: list[bool] = []

    def fake_component(
        *,
        key,
        data,
        on_rating_change=None,
        on_watchlist_change=None,
        on_delete_rating_change=None,
    ):
        captured.append((key, data))
        return SimpleNamespace(**next_result)

    monkeypatch.setattr(app_main, "load_recommendation_grid", lambda: fake_component)
    monkeypatch.setattr(app_main, "alternate_poster", lambda movie: None)
    monkeypatch.setattr(app_main.st, "rerun", lambda: reruns.append(True))

    client = Mock(base_url="http://backend", token=None)
    client.search_catalog.return_value = {
        "movies": [
            {
                "movie_id": i,
                "title": f"Film {i} (2020)",
                "genres": ["Sci-Fi"],
                "release_year": 2020,
                "watch_providers": {"flatrate": ["Netflix"]},
            }
            for i in range(1, 11)
        ]
    }
    client.get_catalog_movies.return_value = {
        "movies": [
            {
                "movie_id": 1,
                "title": "Film 1 (2020)",
                "genres": ["Sci-Fi"],
                "release_year": 2020,
                "watch_providers": {"flatrate": ["Netflix"]},
            }
        ]
    }

    # 1. Search mounts a 5-column grid (5+5 for 10 matches) and handles star rating events.
    monkeypatch.setattr(app_main.st, "text_input", lambda *args, **kwargs: "Film")
    saved_calls: list[tuple] = []
    monkeypatch.setattr(
        app_main,
        "save_or_update_card_rating",
        lambda *args, **kwargs: saved_calls.append((args, kwargs)) or True,
    )
    next_result.clear()
    next_result["rating"] = {"movie_id": 2, "rating": 5}
    app_main.render_catalog_search(client, {1: {"title": "Film 1 (2020)", "rating": 4}})

    search_key, search_data = captured[-1]
    assert search_key == "catalog_search_grid:film"
    assert search_data["layout"] == "grid"
    assert search_data["columns"] == 5
    assert len(search_data["movies"]) == 10
    assert search_data["movies"][0]["stamp_label"] == "Rated · 4/5"
    assert search_data["movies"][1]["stamp_label"] == "#02"
    assert len(saved_calls) == 1
    assert saved_calls[0][0][:3] == (2, "Film 2 (2020)", 5)
    assert reruns

    # 2. Watchlist mounts a 5-column grid and handles bookmark removal.
    removed_wl: list[int] = []
    monkeypatch.setattr(
        app_main,
        "persist_watchlist_remove",
        lambda movie_id, client=None: removed_wl.append(movie_id) or True,
    )
    next_result.clear()
    next_result["watchlist"] = {"movie_id": 1, "action": "remove"}
    watchlist = {
        1: {
            "movie_id": 1,
            "title": "Film 1 (2020)",
            "genres": ["Sci-Fi"],
            "release_year": 2020,
        }
    }
    monkeypatch.setitem(app_main.st.session_state, onboarding_auth.WATCHLIST_KEY, watchlist)
    app_main.render_watchlist(client, {}, watchlist)

    wl_key, wl_data = captured[-1]
    assert wl_key == "watchlist_grid"
    assert wl_data["layout"] == "grid"
    assert wl_data["columns"] == 5
    assert wl_data["movies"][0]["rating_hint"] == "Rate when watched"
    assert removed_wl == [1]

    # 3. My Ratings mounts a 5-column grid with delete_rating support.
    deleted_ratings: list[int] = []
    monkeypatch.setattr(
        app_main,
        "delete_saved_rating",
        lambda movie_id, client=None: deleted_ratings.append(movie_id) or True,
    )
    next_result.clear()
    next_result["delete_rating"] = {"movie_id": 1}
    app_main.render_my_ratings(
        ["Sci-Fi"],
        {1: {"title": "Film 1 (2020)", "rating": 5, "predicted_rating": 4.6}},
        client=client,
    )

    mr_key, mr_data = captured[-1]
    assert mr_key == "my_ratings_grid"
    assert mr_data["layout"] == "grid"
    assert mr_data["columns"] == 5
    assert mr_data["movies"][0]["can_delete"] is True
    assert mr_data["movies"][0]["stamp_label"] == "5/5 · pred 4.6"
    assert deleted_ratings == [1]


def _run_full_app_for_nav_test() -> None:
    from app.main import main

    main()


def test_back_to_back_deletes_on_my_ratings_keep_user_on_my_ratings(tmp_path, monkeypatch):
    store = UserStore(tmp_path / "b2b_delete.sqlite3")
    app.dependency_overrides[get_user_store] = lambda: store
    app_main.community_metadata.clear()
    try:
        token, profile = store.register_user("b2buser", "b2b-secret-password")
        initial_ratings = {
            10: {"title": "Film Alpha (1995)", "rating": 5},
            20: {"title": "Film Beta (1998)", "rating": 4},
            30: {"title": "Film Gamma (2001)", "rating": 3},
            40: {"title": "Film Delta (2004)", "rating": 5},
        }
        for mid, entry in initial_ratings.items():
            store.save_rating(profile["id"], mid, entry["rating"], entry["title"])

        adapter = _FastAPISessionAdapter(TestClient(app))

        def _make_client(*, base_url=None, token=None):
            return RecommenderAPIClient(
                "http://backend:8000",
                session=adapter,
                token=token
                if token is not None
                else onboarding_auth.st.session_state.get(onboarding_auth.AUTH_TOKEN_KEY),
            )

        monkeypatch.setattr(onboarding_auth, "get_api_client", _make_client)
        monkeypatch.setattr(app_main, "get_api_client", _make_client)
        monkeypatch.setattr(app_main, "load_recommendation_grid", lambda: None)
        monkeypatch.setattr(app_main, "render_dashboard", lambda *args, **kwargs: None)
        monkeypatch.setattr(
            RecommenderAPIClient,
            "get_catalog_movies",
            lambda self, movie_ids, region=None: {"movies": []},
        )

        at = AppTest.from_function(_run_full_app_for_nav_test)
        at.session_state[onboarding_auth.AUTH_KEY] = "b2buser"
        at.session_state[onboarding_auth.AUTH_TOKEN_KEY] = token
        at.session_state[onboarding_auth.GENRES_KEY] = ["Action"]
        at.session_state[onboarding_auth.RATINGS_KEY] = dict(initial_ratings)
        at.session_state[onboarding_auth.WATCHLIST_KEY] = {}
        at.run()

        assert not at.exception
        assert at.session_state[app_main.PAGE_KEY] == "Recommendations"

        # Navigate to My Ratings via sidebar nav button.
        next(btn for btn in at.sidebar.button if btn.key == "nav_btn_my_ratings").click().run()
        assert not at.exception
        assert at.session_state[app_main.PAGE_KEY] == "My Ratings"
        assert next(b for b in at.sidebar.button if b.key == "nav_btn_my_ratings").label == (
            "My Ratings · 4"
        )

        # Delete first rating -> must stay on My Ratings with updated badge count.
        next(btn for btn in at.button if btn.key == "onboarding_delete_rating:10").click().run()
        assert not at.exception
        assert at.session_state[app_main.PAGE_KEY] == "My Ratings"
        assert set(at.session_state[onboarding_auth.RATINGS_KEY]) == {20, 30, 40}
        assert next(b for b in at.sidebar.button if b.key == "nav_btn_my_ratings").label == (
            "My Ratings · 3"
        )

        # Delete second rating back-to-back -> must STILL stay on My Ratings!
        next(btn for btn in at.button if btn.key == "onboarding_delete_rating:20").click().run()
        assert not at.exception
        assert at.session_state[app_main.PAGE_KEY] == "My Ratings"
        assert set(at.session_state[onboarding_auth.RATINGS_KEY]) == {30, 40}
        assert next(b for b in at.sidebar.button if b.key == "nav_btn_my_ratings").label == (
            "My Ratings · 2"
        )

        # Delete third rating back-to-back -> still stays on My Ratings!
        next(btn for btn in at.button if btn.key == "onboarding_delete_rating:30").click().run()
        assert not at.exception
        assert at.session_state[app_main.PAGE_KEY] == "My Ratings"
        assert set(at.session_state[onboarding_auth.RATINGS_KEY]) == {40}
    finally:
        app_main.community_metadata.clear()
        app.dependency_overrides.clear()


def test_quick_rate_queue_interleaves_genres_and_excludes_rated_watchlist_skipped():
    movies = [
        {"movie_id": 1, "title": "Action 1 (2000)", "genres": ["Action"]},
        {"movie_id": 2, "title": "Action 2 (2001)", "genres": ["Action"]},
        {"movie_id": 3, "title": "Action 3 (2002)", "genres": ["Action"]},
        {"movie_id": 4, "title": "SciFi 1 (2010)", "genres": ["Sci-Fi"]},
        {"movie_id": 5, "title": "SciFi 2 (2014)", "genres": ["Sci-Fi"]},
        {"movie_id": 6, "title": "Drama 1 (2018)", "genres": ["Drama"]},
        {"movie_id": 7, "title": "Rated Film (1999)", "genres": ["Action"]},
        {"movie_id": 8, "title": "Watchlisted Film (2005)", "genres": ["Sci-Fi"]},
        {"movie_id": 9, "title": "Skipped Film (2008)", "genres": ["Drama"]},
    ]
    queue = app_main.build_quick_rate_queue(
        movies,
        ["Action", "Sci-Fi", "Drama"],
        ratings={7: {"title": "Rated Film (1999)", "rating": 5}},
        watchlist={8: {"movie_id": 8, "title": "Watchlisted Film (2005)"}},
        skipped_ids={9},
        seed=0,
        limit=10,
    )
    ids = [m["movie_id"] for m in queue]
    assert set(ids) == {1, 2, 3, 4, 5, 6}
    # First three should interleave one per selected genre: Action, Sci-Fi, Drama.
    assert ids[:3] == [1, 4, 6]

    shuffled = app_main.build_quick_rate_queue(
        movies,
        ["Action", "Sci-Fi", "Drama"],
        ratings={7: {"title": "Rated Film (1999)", "rating": 5}},
        watchlist={8: {"movie_id": 8, "title": "Watchlisted Film (2005)"}},
        skipped_ids={9},
        seed=2,
        limit=10,
    )
    assert set(m["movie_id"] for m in shuffled) == {1, 2, 3, 4, 5, 6}
    assert [m["movie_id"] for m in shuffled] != ids


def test_render_quick_rate_mounts_component_and_handles_skip_shuffle_rate_watchlist(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    captured: list[tuple[str, dict]] = []
    next_result: dict[str, object] = {}
    reruns: list[bool] = []

    def fake_component(
        *,
        key,
        data,
        on_rating_change=None,
        on_watchlist_change=None,
        on_delete_rating_change=None,
        on_skip_change=None,
        on_shuffle_change=None,
    ):
        captured.append((key, data))
        return SimpleNamespace(**next_result)

    monkeypatch.setattr(app_main, "load_recommendation_grid", lambda: fake_component)
    monkeypatch.setattr(app_main, "alternate_poster", lambda movie: None)
    monkeypatch.setattr(app_main.st, "rerun", lambda: reruns.append(True))
    monkeypatch.setitem(app_main.st.session_state, onboarding_auth.WATCHLIST_KEY, {})
    monkeypatch.setitem(app_main.st.session_state, app_main.QUICK_RATE_SKIPPED_KEY, set())
    monkeypatch.setitem(app_main.st.session_state, app_main.QUICK_RATE_SEED_KEY, 0)

    client = Mock(base_url="http://backend", token=None)
    client.get_rating_options.return_value = {
        "movies": [
            {"movie_id": 10, "title": "Inception (2010)", "genres": ["Action", "Sci-Fi"]},
            {"movie_id": 20, "title": "The Matrix (1999)", "genres": ["Action", "Sci-Fi"]},
        ]
    }

    # 1. Skip adds movie_id to session skipped set and reruns.
    next_result.clear()
    next_result["skip"] = {"movie_id": 10}
    app_main.render_quick_rate(client, ["Action", "Sci-Fi"], ["Action", "Sci-Fi"], {})
    _, data = captured[-1]
    assert data["layout"] == "quick_rate"
    assert data["movies"][0]["matched_genres"] == ["Action", "Sci-Fi"]
    assert 10 in app_main.st.session_state[app_main.QUICK_RATE_SKIPPED_KEY]
    assert len(reruns) == 1

    # 2. Shuffle increments QUICK_RATE_SEED_KEY and reruns.
    next_result.clear()
    next_result["shuffle"] = {"nonce": 123}
    app_main.render_quick_rate(client, ["Action", "Sci-Fi"], ["Action", "Sci-Fi"], {})
    assert app_main.st.session_state[app_main.QUICK_RATE_SEED_KEY] == 1
    assert len(reruns) == 2

    # 3. Rating calls save_or_update_card_rating and reruns.
    saved: list[tuple] = []
    monkeypatch.setattr(
        app_main,
        "save_or_update_card_rating",
        lambda *args, **kwargs: saved.append(args) or True,
    )
    next_result.clear()
    next_result["rating"] = {"movie_id": 20, "rating": 5}
    app_main.render_quick_rate(client, ["Action", "Sci-Fi"], ["Action", "Sci-Fi"], {})
    assert saved == [(20, "The Matrix (1999)", 5, {})]
    assert len(reruns) == 3

    # JSX & CSS contracts
    jsx = (GRID_DIR / "grid.jsx").read_text(encoding="utf-8")
    css = (GRID_DIR / "grid.css").read_text(encoding="utf-8")
    assert "export function QuickRateCard" in jsx
    assert 'data?.layout === "quick_rate"' in jsx
    assert "Haven't seen" in jsx
    assert ".qr-card" in css
    assert ".qr-queue" in css
