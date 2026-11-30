# Poster fixtures

Synthetic catalog titles, TMDB IDs and URLs exercise the shared schema without a
token or live B2. The JPEG is a generated solid color test image, not TMDB art.
Movie 10 represents a match; movie 20 represents a matched URL returning 404;
movie 30 has no mapping. Tests substitute HTTP responses for these fake URLs.

For a local API schema preview, set `CATALOG_PATH` and `POSTER_MAPPING_PATH` to
the absolute paths of these CSV and JSON files. The synthetic TMDB URLs intentionally
do not serve real posters; use the test HTTP fixtures for image behavior.
