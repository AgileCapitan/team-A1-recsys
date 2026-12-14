# Streaming availability (JustWatch via TMDB) & subscription filter (US6.8, #143)

Publishes compact per-region streaming availability (`flatrate`, `free`, `rent`, `buy`, and TMDB's
watch-options link) powered by JustWatch via TMDB (`GET /3/movie/{tmdb_id}/watch/providers`) for
configured ISO regions (`DE`, `AT`, `CH`, `US`, `GB`, `FR`, `ES`).

## B2 layout & weekly refresh

Immutable sidecars live under `catalog/watch-providers/v1.json`, `v2.json`, ... and are never
overwritten. Each run collects matched `tmdb_id`s from `posters.json` and
`catalog/tmdb-additions/vN.json`, compares normalized regional availability against the previous
highest `vN.json`, and skips publication when nothing changed.

## Running the workflow

- **Initial or manual refresh:** Run **Actions → `Enrich TMDB watch providers` → Run workflow**
  (leave `limit` blank to refresh all matched movies, or use `limit` + `only_missing` for batched
  initial backfill).
- **Weekly schedule:** Runs automatically every Monday at `08:00 UTC`.
- **Deploy to Oracle:** Run **Deploy to Cloud VM** to stage `artifacts/watch-providers.json` onto
  Oracle alongside `movie-catalog.csv`, `movie-posters.json`, `tmdb-additions.json`, and
  `movie-metadata.json`. No TMDB credentials are ever placed on the Oracle VM.

Local CLI equivalents:

```bash
python -m src.data.enrich_watch_providers publish --limit 500 --only-missing
python -m src.data.enrich_watch_providers stage --output artifacts/watch-providers.json
```

## Serving, persistence & attribution

- `GET /catalog/providers?region=DE` returns the sorted canonical list of subscription/free
  streaming providers available in that region.
- `/recommend/me`, `/recommend/new-user`, and `/recommend` accept optional `region` (default `DE`)
  and `providers` parameters, filtering candidate movies by `flatrate`/`free` availability before
  slicing `top_k`.
- Authenticated users persist their preferred `streaming_region` and `streaming_providers` via
  `PUT /auth/me/streaming` (returned in `GET /auth/me`).
- Recommendation and catalog payloads include optional `watch_providers` metadata, and the
  Streamlit Credits expander includes the required JustWatch attribution alongside TMDB.
