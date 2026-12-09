from __future__ import annotations

from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests
from fastapi.testclient import TestClient
from PIL import Image
from streamlit.testing.v1 import AppTest

from api.auth_db import UserStore
from api.main import app, get_user_store
from app import main, onboarding_auth
from app.api_client import RecommenderAPIClient

FIXTURE = Path(__file__).parent / "fixtures/posters"
URL = "https://image.tmdb.org/t/p/w185/fixture10.jpg"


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


@pytest.mark.parametrize(
    "failure", ["404", "timeout", "html", "corrupt", "bad_png", "truncated", "external"]
)
def test_client_handles_unavailable_or_invalid_images(failure):
    session = Mock()
    image = (FIXTURE / "thumbnail.jpg").read_bytes()
    session.request.return_value = Mock(status_code=200, content=image)
    if failure == "404":
        session.request.return_value.status_code = 404
    elif failure == "timeout":
        session.request.side_effect = requests.Timeout()
    elif failure == "html":
        session.request.return_value.content = b"<html>Service unavailable</html>"
    elif failure == "corrupt":
        session.request.return_value.content = b"\xff\xd8\xff\xe0bad jpeg"
    elif failure == "bad_png":
        buffer = BytesIO()
        Image.new("RGB", (10, 20)).save(buffer, format="PNG")
        png = bytearray(buffer.getvalue())
        png[png.index(b"IDAT") + 4] ^= 1  # Break the data checksum, preserving the PNG header.
        session.request.return_value.content = bytes(png)
    elif failure == "truncated":
        session.request.return_value.content = image[:-20]
    client = RecommenderAPIClient("http://backend", session=session)
    url = "http://example.com/image.jpg" if failure == "external" else URL
    assert client.get_poster_bytes(10, url) is None
    if failure == "external":
        session.request.assert_not_called()


def _card_page():
    import streamlit as st

    from app.main import render_credits, render_movie_card
    from app.onboarding_auth import RATINGS_KEY, get_api_client

    render_movie_card(
        1,
        st.session_state["movie"],
        get_api_client(),
        ["Action"],
        st.session_state[RATINGS_KEY],
    )
    render_credits()


@pytest.mark.parametrize("artwork", ["matched", "missing", "unavailable", "corrupt"])
def test_card_keeps_title_and_persists_rating_for_every_poster_state(
    artwork, tmp_path, monkeypatch
):
    store = UserStore(tmp_path / "users.sqlite3")
    token, _ = store.register_user("viewer", "fixture-password")
    app.dependency_overrides[get_user_store] = lambda: store
    try:
        adapter = _FastAPISessionAdapter(TestClient(app))
        monkeypatch.setattr(
            onboarding_auth,
            "get_api_client",
            lambda *, base_url=None, token=None: RecommenderAPIClient(
                "http://fixture",
                session=adapter,
                token=token
                if token is not None
                else onboarding_auth.st.session_state.get(onboarding_auth.AUTH_TOKEN_KEY),
            ),
        )

        poster = (FIXTURE / "thumbnail.jpg").read_bytes()
        response = Mock(status_code=200, content=poster)
        if artwork == "unavailable":
            response.status_code = 404
        elif artwork == "corrupt":
            response.content = b"corrupt bytes"
        request = Mock(return_value=response)
        monkeypatch.setattr(requests.Session, "request", request)
        main.fetch_poster.clear()

        movie = {
            "movie_id": 10,
            "title": "Toy Action (1995)",
            "score": 4.25,
            "genres": ["Action"],
            "poster_url": URL if artwork != "missing" else None,
        }
        at = AppTest.from_function(_card_page)
        at.session_state["movie"] = movie
        at.session_state[onboarding_auth.AUTH_KEY] = "viewer"
        at.session_state[onboarding_auth.AUTH_TOKEN_KEY] = token
        at.session_state[onboarding_auth.RATINGS_KEY] = {}
        at.run()
        assert not at.exception
        assert not at.selectbox
        assert any("Toy Action (1995)" in heading.value for heading in at.subheader)
        # Credits always has the logo; valid artwork adds a second image.
        # Streamlit 1.67 adds a typed image element; earlier versions expose raw imgs.
        images = at.get("image") or at.get("imgs")
        assert len(images) == (2 if artwork == "matched" else 1)
        assert any("not endorsed or certified by TMDB" in text.value for text in at.markdown)
        at.feedback[0].set_value(4).run()
        assert not at.exception

        _, account = store.login_user("viewer", "fixture-password")
        saved = onboarding_auth.ratings_list_to_map(account["ratings"])
        assert saved[10] == {
            "title": movie["title"],
            "rating": 5,
            "predicted_rating": 4.25,
        }
        assert at.feedback[0].value == 4
        assert at.feedback[0].proto.disabled is False
        assert any(cap.value == "Your rating: 5 / 5" for cap in at.caption)

        # Clicking another star on the same card edits the rating directly.
        at.feedback[0].set_value(2).run()
        assert not at.exception
        _, account = store.login_user("viewer", "fixture-password")
        saved = onboarding_auth.ratings_list_to_map(account["ratings"])
        assert saved[10] == {
            "title": movie["title"],
            "rating": 3,
            "predicted_rating": 4.25,
        }
        assert at.feedback[0].value == 2
        assert at.feedback[0].proto.disabled is False
        assert any(cap.value == "Your rating: 3 / 5" for cap in at.caption)
        if artwork == "missing":
            request.assert_not_called()
        else:
            assert request.call_count == 1  # Cached across rating reruns.
        main.fetch_poster.clear()
    finally:
        app.dependency_overrides.clear()
