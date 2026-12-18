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


def test_streamlit_config_uses_editorial_cinema_theme_tokens():
    config = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    theme = config["theme"]
    assert theme["base"] == "dark"
    assert theme["primaryColor"] == "#e8ad60"
    assert theme["backgroundColor"] == "#111217"
    assert theme["secondaryBackgroundColor"] == "#181a21"
    assert theme["textColor"] == "#f7f3eb"


def test_editorial_grid_jsx_and_css_redesign_contracts():
    jsx = (GRID_DIR / "grid.jsx").read_text(encoding="utf-8")
    css = (GRID_DIR / "grid.css").read_text(encoding="utf-8")

    # Provider pills & floating corner bookmark icon
    assert "provider-netflix" in css
    assert "provider-prime" in css
    assert "provider-disney" in css
    assert ".watchlist-icon" in css
    assert "BookmarkIcon" in jsx

    # Accessible Movie Details Modal
    assert "MovieDetailModal" in jsx
    assert 'role="dialog"' in jsx
    assert 'aria-modal="true"' in jsx
    assert "Details ›" in jsx
    assert "Full cast &amp; details" in jsx
    assert "Why this movie?" in jsx
    assert ".modal-backdrop" in css
    assert ".modal-card" in css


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

        # Registering transitions to the authenticated Editorial Top Bar with Log out.
        at.text_input[2].input("cinephile")
        at.text_input[3].input("super-secure-passphrase")
        at.text_input[4].input("super-secure-passphrase")
        next(btn for btn in at.button if btn.label == "Create account").click().run()

        assert not at.exception
        assert at.session_state[onboarding_auth.AUTH_KEY] == "cinephile"
        assert any(btn.label == "Log out" for btn in at.button)
        assert not at.sidebar.button
    finally:
        app.dependency_overrides.clear()


def test_main_page_style_hides_empty_sidebar_and_removes_teal_metric_clash():
    assert "#0f766e" not in app_main.PAGE_STYLE
    assert "#55394b" not in app_main.PAGE_STYLE
    assert "border-left: 3px solid #e8ad60" in app_main.PAGE_STYLE
    assert '[data-testid="stSidebar"]' in app_main.PAGE_STYLE
