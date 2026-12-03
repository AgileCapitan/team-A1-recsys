# Curated TMDB movie ingestion & genre cold-start (US6.4, #128)

MovieLens 1M stops at the year 2000 (3,706 rated movies). This pipeline imports a curated,
bounded slice of popular post-2000 movies plus weekly new releases from TMDB into immutable
Backblaze B2 sidecars so users can discover and rate modern films before retraining.

## B2 layout & contract

Immutable sidecars live under `catalog/tmdb-additions/v1.json`, `v2.json`, ... and are
never overwritten. Each movie receives a deterministic ID (`1_000_000 + tmdb_id`) so IDs
never collide with MovieLens and never shift across weekly runs.

Schema version 1:

```json
{
  "schema_version": 1,
  "base_catalog_key": "processed/movielens-1m/v1/movies.csv",
  "base_catalog_sha256": "<SHA-256 of base movies.csv>",
  "updated_at_utc": "2026-12-02T06:00:00+00:00",
  "movies": [
    {
      "movie_id": 1027205,
      "tmdb_id": 27205,
      "title": "Inception (2010)",
      "genres": ["Action", "Sci-Fi", "Thriller"],
      "release_year": 2010,
      "poster_url": "https://image.tmdb.org/t/p/w185/<path>.jpg",
      "vote_count": 35000,
      "popularity": 120.5
    }
  ],
  "counts": {"added": 1, "total": 1}
}
```

## Running the workflow

The **Ingest curated TMDB movies** workflow (`.github/workflows/ingest-tmdb-movies.yml`)
uses the existing `TMDB_READ_TOKEN` and Backblaze B2 secrets/variables:

- **One-time post-2000 backfill:** Run manually with `mode=backfill` (defaults: `min_year=2001`,
  `min_votes=500`, `limit=1000`, sorted by `vote_count.desc`).
- **Weekly incremental sync:** Runs every Monday at `06:00 UTC` with `mode=incremental`
  (defaults: last 30 days, `min_votes=100`, `limit=30`, sorted by `popularity.desc`).
- Total additions are bounded (`max_total=2500`), keeping the overall catalog around
  ~5,000–6,000 high-recognition movies. If a run finds no new movies, publication is skipped.

Local CLI equivalents:

```bash
python -m src.data.ingest_tmdb_movies publish --mode backfill --limit 1000 --min-votes 500
python -m src.data.ingest_tmdb_movies publish --mode incremental --limit 30 --min-votes 100
python -m src.data.ingest_tmdb_movies stage --output artifacts/tmdb-additions.json
```

## Staging & cold-start serving

- **Deploy to Cloud VM** stages the latest `catalog/tmdb-additions/vN.json` (or an explicit
  `additions_key` / `SERVING_ADDITIONS_KEY`) into `artifacts/tmdb-additions.json`. If no
  additions have been published yet, an empty v1 sidecar is staged safely.
- `NewUserRecommender` scores unrated imported movies using **genre-centroid MF vectors**
  (mean of trained movie vectors sharing those genres), caps them to at most 2 slots in Top-K
  when trained candidates are available, and clamps displayed predictions to `1.0–5.0`.
- Users can rate, edit, and delete imported movies immediately via `/ratings`. Once ratings
  are exported to B2 and retrained (`#122`), trained imported movies automatically graduate to
  their learned MF embeddings.
