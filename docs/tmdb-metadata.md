# TMDB rich metadata enrichment & catalog search (US6.6, #132)

Enriches matched MovieLens films (from `posters.json`) and curated imported films (from
`catalog/tmdb-additions/vN.json`) with directors, top billed cast, runtime, keywords, and
a concise plot overview via a single TMDB call per movie.

## B2 layout & incremental updates

Immutable sidecars live under `catalog/tmdb-metadata/v1.json`, `v2.json`, ... and are
never overwritten. Each run loads the previous highest `vN.json`, fetches only newly added
`tmdb_id`s not yet enriched, and skips publication if nothing changed.

## Running the workflow

- **One-time initial enrichment:** Run **Actions → `Enrich TMDB movie metadata` → Run workflow**
  (leave `limit` blank to enrich all ~4,500 matched movies in ~15–20 minutes, or set `limit`
  to enrich in smaller incremental batches).
- **Weekly schedule:** Runs automatically every Monday at `07:00 UTC` (one hour after
  `Ingest curated TMDB movies`) and only fetches newly imported films (~6 seconds).
- **Deploy to Oracle:** Run **Deploy to Cloud VM** to stage `artifacts/movie-metadata.json`
  onto Oracle alongside `movie-catalog.csv`, `movie-posters.json`, and `tmdb-additions.json`.
  No TMDB credentials are ever placed on the Oracle VM.

Local CLI equivalents:

```bash
python -m src.data.enrich_tmdb_metadata publish --limit 500
python -m src.data.enrich_tmdb_metadata stage --output artifacts/movie-metadata.json
```

## Serving & search

- `GET /catalog/search?q=<query>&limit=<n>` matches accent- and case-normalized terms across
  title, directors, cast, genres, keywords, and release year.
- `CatalogMovie` and `MovieRecommendation` include optional `directors`, `cast`,
  `runtime_minutes`, and `overview` fields, degrading cleanly when metadata is absent.
