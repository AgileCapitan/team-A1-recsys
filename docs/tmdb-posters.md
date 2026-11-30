# Movie posters (US7.1, #121)

Alan owns catalog automation and the FastAPI/Streamlit integration.

## Shared contract

The optional immutable sidecar defaults to `processed/movielens-1m/v1/posters.json`,
beside its `movies.csv`. It does not change the existing dataset manifest or CSV.
Schema version 1 contains:

```json
{
  "schema_version": 1,
  "catalog_key": "processed/movielens-1m/v1/movies.csv",
  "catalog_sha256": "<SHA-256 of the exact catalog bytes>",
  "posters": [
    {"movie_id": 1, "tmdb_id": 862, "poster_url": "https://image.tmdb.org/t/p/w185/<path>.jpg"}
  ],
  "counts": {"matched": 1}
}
```

`movie_id` is the MovieLens ID; `tmdb_id` supports auditing. Unmatched, ambiguous,
undated and posterless movies have no entry. `counts` reports encountered categories.
FastAPI adds nullable `poster_url` to both recommendation flows and rating options.
`has_poster` remains compatible with local JPEGs; an advertised URL may later fail.
Fixtures in `tests/fixtures/posters/` implement this contract without credentials.

## Automation and credentials

In GitHub **Settings → Secrets and variables → Actions**, add repository secret
`TMDB_READ_TOKEN` using the **API Read Access Token** from the owner's TMDB API
settings. Enter it directly in GitHub, never in chat, files, workflow inputs or logs.
The job uses a Bearer header. It also needs existing secrets `B2_KEY_ID` and
`B2_APPLICATION_KEY` (read/write), and variables `B2_ENDPOINT`, `B2_REGION`, `B2_BUCKET`.

Run **Publish TMDB poster mapping** manually or via its Monday 05:00 UTC schedule.
`catalog_key` defaults to `SERVING_CATALOG_KEY`, then the v1 catalog. The job verifies
the catalog against its published release manifest before matching. Searches use
title and year. Normalization handles accents, punctuation, trailing articles and
parenthetical translations/aka titles. Only exact normalized title (translated or
original) and exact release year qualify. All result pages are considered; multiple
distinct candidates are skipped even when only one has artwork. No popularity or
fuzzy-match selection is used. API errors prevent publication; 429/5xx responses
get bounded retries and requests are paced.

Publication reads back the object and verifies SHA-256 and size. An identical rerun
verifies the existing object. Changed output is never overwritten: publish a new
`mapping_key`, e.g. `processed/movielens-1m/v1/posters-r2.json`, and stage that key.
The job prints coverage counts and the published checksum.

Local equivalents with credentials supplied through the environment:

```bash
python -m src.data.tmdb_posters publish --catalog-key processed/movielens-1m/v1/movies.csv
python -m src.data.tmdb_posters stage \
  --catalog-key processed/movielens-1m/v1/movies.csv \
  --catalog artifacts/movie-catalog.csv --output artifacts/movie-posters.json
```

## Serving and deployment

**Deploy to Cloud VM** validates the mapping against the staged catalog, includes
it in transfer checksums and promotes it into `artifacts/movie-posters.json`.
Use input `poster_mapping_key` or variable `SERVING_POSTER_MAPPING_KEY` for revisions;
otherwise it derives `posters.json` beside the selected catalog. A missing B2 object
stages an empty mapping, replacing any previous one. Permission errors and invalid
objects fail staging. Set `SERVING_MODEL_KEY` or input `model_key` to enable artifact
staging. After publishing, deploy the matching catalog and mapping to make it live.
The publishing workflow does not deploy the application itself.

FastAPI reads `POSTER_MAPPING_PATH` (Compose default `/app/artifacts/movie-posters.json`)
and validates against `CATALOG_PATH`. Missing or invalid local mappings yield null
URLs while recommendations continue. Artifact replacement refreshes the cache.
No TMDB credentials or API calls are needed at serving time. `POSTERS_DIR` and
`/posters/{movie_id}` continue supporting local JPEGs.

Streamlit fetches thumbnails with a three second timeout and caches results for an
hour (512 entries maximum). It fully decodes JPEG/PNG bytes before display. Missing,
HTTP-error, timeout and corrupt images use a text card with title, score and rating
controls. Onboarding choices use the same behavior. Existing rating persistence and
original predictions are preserved. Credits includes the bundled official logo and
required notice, including on the sign-in screen.

## Validation and remaining live acceptance

`pytest` covers matching, ambiguity, pagination, retries, immutable B2 readback,
optional staging, catalog mismatch, API fields and Streamlit rating persistence
with matched, missing, unavailable and corrupt images, without live credentials.

After merge and credential setup, run publication, inspect coverage counts, and
deploy the matching artifacts. In the deployed app, verify a known title/year shows
the correct poster. Verify an unmapped movie and an unavailable image still show
their titles and can be rated, and saved ratings/original predictions survive
navigation and sign-in. Fixtures cannot establish correctness of real catalog art.

References: [movie search](https://developer.themoviedb.org/reference/search-movie),
[authentication](https://developer.themoviedb.org/docs/authentication-application),
[image URLs](https://developer.themoviedb.org/docs/image-basics),
[attribution](https://developer.themoviedb.org/docs/faq),
[approved logos](https://www.themoviedb.org/about/logos-attribution).
