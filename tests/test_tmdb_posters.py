import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests

from src.data.storage import sha256_hex
from src.data.tmdb_posters import TMDBClient, build_mapping, mapping_key, publish, stage
from src.serving.posters import decode_mapping, load_poster_urls

FIXTURE = Path(__file__).parent / "fixtures/posters"
CATALOG_KEY = "processed/movielens-1m/v1/movies.csv"


def movie(tmdb_id, title, year="1995", poster="/poster.jpg"):
    return {
        "id": tmdb_id,
        "title": title,
        "original_title": title,
        "release_date": f"{year}-01-01",
        "poster_path": poster,
    }


def test_conservative_matching_and_movielens_title_variants():
    catalog = b'movie_id,title\n1,"President, The (1995)"\n2,Same (1995)\n3,Remake (1995)\n4,No Year\n5,No Poster (1995)\n6,English (Original) (1995)\n7,No Match (1995)\n'
    results = {
        "President, The": [movie(10, "The President")],
        "Same": [movie(20, "Same"), movie(21, "Same", poster=None)],
        "Remake": [movie(30, "Remake", "1994"), movie(31, "Remake")],
        "No Poster": [movie(50, "No Poster", poster=None)],
        "English": [movie(60, "Original")],
        "Original": [movie(60, "Original")],
        "No Match": [movie(70, "Different")],
    }
    tmdb = Mock()
    tmdb.search.side_effect = lambda title, year: results[title]
    mapping = build_mapping(catalog, CATALOG_KEY, tmdb)
    assert [(row["movie_id"], row["tmdb_id"]) for row in mapping["posters"]] == [
        (1, 10),
        (3, 31),
        (6, 60),
    ]
    assert mapping["counts"] == {
        "matched": 3,
        "ambiguous": 1,
        "missing_poster": 1,
        "missing_year_or_title": 1,
        "unmatched": 1,
    }
    assert mapping["catalog_sha256"] == sha256_hex(catalog)


def response(status=200, payload=None, headers=None):
    value = Mock(status_code=status, headers=headers or {})
    value.json.return_value = payload
    if status >= 400:
        value.raise_for_status.side_effect = requests.HTTPError(str(status))
    return value


def test_tmdb_auth_pagination_and_bounded_retry():
    session = Mock()
    session.get.side_effect = [
        response(429, headers={"Retry-After": "120"}),
        response(payload={"total_pages": 2, "results": [movie(1, "Same")]}),
        response(payload={"results": [movie(2, "Same")]}),
    ]
    sleep = Mock()
    tmdb = TMDBClient("fixture-token", session=session, sleep=sleep)
    assert len(tmdb.search("Same", 1995)) == 2
    assert session.get.call_args.kwargs["headers"]["Authorization"] == "Bearer fixture-token"
    assert session.get.call_args.kwargs["params"]["page"] == 2
    assert session.get.call_args.kwargs["params"]["primary_release_year"] == 1995
    assert (30,) in [call.args for call in sleep.call_args_list]
    session.get.side_effect = [response(401)]
    with pytest.raises(requests.HTTPError):
        tmdb.search("Same", 1995)
    with pytest.raises(ValueError, match="TMDB_READ_TOKEN"):
        TMDBClient("")


def seed_catalog(s3):
    catalog = (FIXTURE / "movie-catalog.csv").read_bytes()
    s3.put_object(Bucket="bucket", Key=CATALOG_KEY, Body=catalog)
    manifest = {
        "outputs": [{"key": CATALOG_KEY, "sha256": sha256_hex(catalog), "size_bytes": len(catalog)}]
    }
    s3.put_object(
        Bucket="bucket",
        Key=CATALOG_KEY.replace("movies.csv", "manifest.json"),
        Body=json.dumps(manifest).encode(),
    )
    return catalog


def test_verified_immutable_publish_and_stage(s3, tmp_path):
    catalog = seed_catalog(s3)
    tmdb = Mock()
    tmdb.search.side_effect = lambda title, year: (
        [movie(9001, "Toy Action")] if title == "Toy Action" else []
    )
    result = publish(s3, "bucket", CATALOG_KEY, tmdb)
    key = mapping_key(CATALOG_KEY)
    assert result["mapping"]["key"] == key
    assert result["counts"]["matched"] == 1
    assert publish(s3, "bucket", CATALOG_KEY, tmdb) == result
    assert s3.put_order.count(key) == 1
    catalog_path = tmp_path / "movies.csv"
    catalog_path.write_bytes(catalog)
    output = tmp_path / "movie-posters.json"
    assert stage(s3, "bucket", CATALOG_KEY, catalog_path, output)["available"] is True
    assert load_poster_urls(output, catalog_path)[10].endswith("poster.jpg")
    tmdb.search.side_effect = lambda title, year: []
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        publish(s3, "bucket", CATALOG_KEY, tmdb)
    del s3.objects[("bucket", key)]
    assert stage(s3, "bucket", CATALOG_KEY, catalog_path, output)["available"] is False
    assert load_poster_urls(output, catalog_path) == {}
    s3.objects[("bucket", CATALOG_KEY)] = b"tampered"
    with pytest.raises(ValueError, match="manifest"):
        publish(s3, "bucket", CATALOG_KEY, tmdb)


@pytest.mark.parametrize(
    "change",
    ["stale", "duplicate", "external_url", "unknown_id", "corrupt", "null", "wrong_schema"],
)
def test_invalid_mapping_falls_back_without_breaking_catalog(change, tmp_path):
    catalog = (FIXTURE / "movie-catalog.csv").read_bytes()
    payload = json.loads((FIXTURE / "movie-posters.json").read_bytes())
    if change == "stale":
        payload["catalog_sha256"] = "0" * 64
    elif change == "duplicate":
        payload["posters"].append(payload["posters"][0])
    elif change == "external_url":
        payload["posters"][0]["poster_url"] = "https://example.com/image.jpg"
    elif change == "unknown_id":
        payload["posters"][0]["movie_id"] = 999999
    elif change == "null":
        payload = None
    elif change == "wrong_schema":
        payload["schema_version"] = 2
    data = b"broken json" if change == "corrupt" else json.dumps(payload).encode()
    catalog_path, mapping_path = tmp_path / "movies.csv", tmp_path / "posters.json"
    catalog_path.write_bytes(catalog)
    mapping_path.write_bytes(data)
    assert load_poster_urls(mapping_path, catalog_path) == {}
    mapping_path.unlink()
    assert load_poster_urls(mapping_path, catalog_path) == {}


def test_stage_rejects_mismatched_catalog_and_access_errors(s3, tmp_path):
    catalog_path = tmp_path / "movies.csv"
    catalog_path.write_bytes(b"other catalog")
    s3.put_object(
        Bucket="bucket",
        Key=mapping_key(CATALOG_KEY),
        Body=(FIXTURE / "movie-posters.json").read_bytes(),
    )
    with pytest.raises(ValueError, match="does not match"):
        stage(s3, "bucket", CATALOG_KEY, catalog_path, tmp_path / "output.json")
    forbidden = Mock()
    forbidden.head_object.side_effect = RuntimeError("access denied")
    with pytest.raises(RuntimeError, match="access denied"):
        stage(forbidden, "bucket", CATALOG_KEY, catalog_path, tmp_path / "output.json")


def test_fixture_mapping_contract():
    urls = decode_mapping(
        (FIXTURE / "movie-posters.json").read_bytes(), (FIXTURE / "movie-catalog.csv").read_bytes()
    )
    assert set(urls) == {10, 20}
