from __future__ import annotations

import argparse
import csv
import gzip
import math
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.sparse import csr_matrix

from src.models.recommender import update_factors
from src.serving.catalog_additions import load_catalog_additions

_YEAR_SUFFIX_RE = re.compile(r"\((\d{4})\)\s*$")
MIN_RATING_SCORE = 1.0
MAX_RATING_SCORE = 5.0
DEFAULT_MAX_COLD_START_SLOTS = 2


def clamp_predicted_rating(score: float) -> float:
    """Clamp a raw predicted rating to the valid 1.0-5.0 scale."""
    value = float(score)
    if not math.isfinite(value):
        raise ValueError(f"Predicted rating must be finite, got {value!r}.")
    return min(MAX_RATING_SCORE, max(MIN_RATING_SCORE, value))


def _parse_release_year(row: dict[str, str], title: str) -> int | None:
    """Extract release year from row metadata or trailing '(YYYY)' in title."""
    raw_year = (row.get("release_year") or "").strip()
    if raw_year:
        return int(float(raw_year))
    match = _YEAR_SUFFIX_RE.search(title)
    return int(match.group(1)) if match else None


class NewUserRecommender:
    """Cold-start onboarding recommender with optional genre-centroid item cold-start."""

    def __init__(
        self,
        model_path: Path,
        catalog_path: Path,
        regularization: float = 3.0,
        additions_path: Path | None = None,
        max_cold_start_slots: int = DEFAULT_MAX_COLD_START_SLOTS,
    ) -> None:
        bundle = joblib.load(model_path)
        self._init_from_bundle(
            bundle,
            catalog_path,
            regularization,
            additions_path=additions_path,
            max_cold_start_slots=max_cold_start_slots,
        )

    @classmethod
    def from_bundle(
        cls,
        bundle: dict[str, Any],
        catalog_path: Path,
        regularization: float = 3.0,
        additions_path: Path | None = None,
        max_cold_start_slots: int = DEFAULT_MAX_COLD_START_SLOTS,
    ) -> NewUserRecommender:
        """Create a NewUserRecommender from an already-loaded model bundle."""
        instance = cls.__new__(cls)
        instance._init_from_bundle(
            bundle,
            catalog_path,
            regularization,
            additions_path=additions_path,
            max_cold_start_slots=max_cold_start_slots,
        )
        return instance

    def _init_from_bundle(
        self,
        bundle: dict[str, Any],
        catalog_path: Path,
        regularization: float,
        *,
        additions_path: Path | None = None,
        max_cold_start_slots: int = DEFAULT_MAX_COLD_START_SLOTS,
    ) -> None:
        self.model = bundle["model"]
        self.model_version = bundle["model_version"]
        self.regularization = regularization
        self.max_cold_start_slots = max(0, int(max_cold_start_slots))

        self._trained_row_index: dict[int, int] = {
            int(movie_id): row for row, movie_id in enumerate(self.model.movie_ids)
        }
        self.catalog: dict[int, dict[str, Any]] = {}
        with Path(catalog_path).open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                movie_id = int(row["movie_id"])
                if movie_id not in self._trained_row_index:
                    continue

                title = str(bundle["titles"].get(movie_id) or row.get("title") or "")
                genres = tuple(
                    genre.strip() for genre in (row.get("genres") or "").split("|") if genre.strip()
                )
                self.catalog[movie_id] = {
                    "movie_id": movie_id,
                    "title": title,
                    "genres": genres,
                    "release_year": _parse_release_year(row, title),
                    "is_new_release": False,
                }

        missing = set(self._trained_row_index) - self.catalog.keys()
        if missing:
            raise ValueError(f"Catalog is missing {len(missing)} trained movies.")

        self.genres = sorted(
            {genre for movie in self.catalog.values() for genre in movie["genres"]}
        )
        self.training_rating_counts = bundle["popularity"].to_dict()
        self.popular_ids = [
            int(movie_id)
            for movie_id in bundle["popularity"].sort_values(ascending=False, kind="stable").index
        ]

        # Precompute mean MF (bias + latent factors) per genre for item cold-start scoring.
        self._genre_centroids: dict[str, np.ndarray] = {}
        for genre in self.genres:
            rows = [
                self._trained_row_index[movie_id]
                for movie_id, meta in self.catalog.items()
                if genre in meta["genres"]
            ]
            if rows:
                self._genre_centroids[genre] = np.mean(self.model.movies[rows], axis=0)

        self._cold_start_vectors: dict[int, np.ndarray] = {}
        self.addition_poster_urls: dict[int, str] = {}
        cold_start_entries: list[dict[str, Any]] = []

        for addition in load_catalog_additions(additions_path):
            movie_id = int(addition["movie_id"])
            # Graduate automatically once the movie has been trained into the MF model.
            if movie_id in self._trained_row_index:
                if addition.get("poster_url"):
                    self.addition_poster_urls[movie_id] = str(addition["poster_url"])
                continue
            matched_genres = tuple(
                genre for genre in addition["genres"] if genre in self._genre_centroids
            )
            if not matched_genres:
                continue

            centroid = np.mean([self._genre_centroids[genre] for genre in matched_genres], axis=0)
            self._cold_start_vectors[movie_id] = centroid
            if addition.get("poster_url"):
                self.addition_poster_urls[movie_id] = str(addition["poster_url"])

            entry = {
                "movie_id": movie_id,
                "title": str(addition["title"]),
                "genres": matched_genres,
                "release_year": int(addition["release_year"]),
                "is_new_release": True,
                "vote_count": int(addition.get("vote_count", 0)),
                "popularity": float(addition.get("popularity", 0.0)),
            }
            self.catalog[movie_id] = entry
            cold_start_entries.append(entry)

        cold_start_entries.sort(
            key=lambda item: (-item["vote_count"], -item["popularity"], item["movie_id"])
        )
        self.cold_start_ids = [int(item["movie_id"]) for item in cold_start_entries]

    def rating_options(self, genres: list[str], per_genre: int = 25) -> list[int]:
        """Offer popular films (and curated imported releases) from each selected genre."""
        options: dict[int, None] = {}
        for genre in genres:
            trained_matches = [
                movie_id
                for movie_id in self.popular_ids
                if genre in self.catalog[movie_id]["genres"]
            ]
            cold_matches = [
                movie_id
                for movie_id in self.cold_start_ids
                if genre in self.catalog[movie_id]["genres"]
            ]
            if not cold_matches:
                selected = trained_matches[:per_genre]
            else:
                cold_quota = min(len(cold_matches), max(1, per_genre // 3))
                trained_quota = max(0, per_genre - cold_quota)
                selected = trained_matches[:trained_quota] + cold_matches[:cold_quota]
                if len(selected) < per_genre:
                    remaining = per_genre - len(selected)
                    selected.extend(trained_matches[trained_quota : trained_quota + remaining])
                    if len(selected) < per_genre:
                        more = per_genre - len(selected)
                        selected.extend(cold_matches[cold_quota : cold_quota + more])
            for movie_id in selected:
                options[movie_id] = None
        return list(options)

    def _item_vector(self, movie_id: int) -> np.ndarray:
        row = self._trained_row_index.get(movie_id)
        if row is not None:
            return self.model.movies[row]
        return self._cold_start_vectors[movie_id]

    def _format_result(self, movie_id: int, raw_score: float) -> dict[str, Any]:
        meta = self.catalog[movie_id]
        return {
            "movie_id": meta["movie_id"],
            "title": meta["title"],
            "genres": meta["genres"],
            "release_year": meta["release_year"],
            "is_new_release": bool(meta.get("is_new_release", False)),
            "score": clamp_predicted_rating(raw_score),
            "scoring_method": (
                "movie_factors" if movie_id in self._trained_row_index else "genre_estimate"
            ),
            "training_rating_count": int(self.training_rating_counts.get(movie_id, 0)),
        }

    def recommend(
        self,
        genres: list[str],
        ratings: dict[int, int],
        top_k: int = 5,
        *,
        max_cold_start_slots: int | None = None,
        allowed_movie_ids: set[int] | None = None,
        excluded_movie_ids: set[int] | None = None,
    ) -> list[dict[str, Any]]:
        selected_genres = set(genres)
        if not selected_genres or selected_genres.difference(self.genres):
            raise ValueError("Choose at least one available genre.")
        if len(ratings) < 3:
            raise ValueError("Rate at least 3 different movies.")
        if any(type(rating) is not int or not 1 <= rating <= 5 for rating in ratings.values()):
            raise ValueError("Each rating must be a whole number from 1 to 5.")
        if not 1 <= top_k <= 20:
            raise ValueError("Choose between 1 and 20 recommendations.")
        if any(movie_id not in self.catalog for movie_id in ratings):
            raise ValueError("Every rated movie must be in the trained catalog.")
        if not any(
            not selected_genres.isdisjoint(self.catalog[movie_id]["genres"]) for movie_id in ratings
        ):
            raise ValueError("Rate at least one movie from the selected genres.")

        model = self.model
        rated_ids = list(ratings)
        rated_values = np.array([ratings[mid] for mid in rated_ids], dtype=float)
        rated_item_factors = np.vstack([self._item_vector(mid) for mid in rated_ids])
        observations = csr_matrix(
            (
                rated_values,
                (np.zeros(len(rated_ids), dtype=int), np.arange(len(rated_ids), dtype=int)),
            ),
            shape=(1, len(rated_ids)),
        )
        user = update_factors(observations, rated_item_factors, self.regularization, model.mean)[0]

        excluded_ids = {int(mid) for mid in ratings}
        if excluded_movie_ids:
            excluded_ids |= {int(mid) for mid in excluded_movie_ids}

        trained_scores = model.mean + user[0] + model.movies[:, 0] + model.movies[:, 1:] @ user[1:]
        trained_candidates = [
            (int(movie_id), float(score))
            for movie_id, score in zip(model.movie_ids, trained_scores, strict=True)
            if int(movie_id) not in excluded_ids
            and not selected_genres.isdisjoint(self.catalog[movie_id]["genres"])
            and (allowed_movie_ids is None or int(movie_id) in allowed_movie_ids)
        ]
        trained_candidates.sort(key=lambda item: (-item[1], item[0]))

        cold_candidates: list[tuple[int, float, int, float]] = []
        for movie_id in self.cold_start_ids:
            if int(movie_id) in excluded_ids:
                continue
            if allowed_movie_ids is not None and int(movie_id) not in allowed_movie_ids:
                continue
            meta = self.catalog[movie_id]
            if selected_genres.isdisjoint(meta["genres"]):
                continue
            vec = self._cold_start_vectors[movie_id]
            raw_score = float(model.mean + user[0] + vec[0] + vec[1:] @ user[1:])
            cold_candidates.append(
                (
                    movie_id,
                    raw_score,
                    int(meta.get("vote_count", 0)),
                    float(meta.get("popularity", 0.0)),
                )
            )
        cold_candidates.sort(key=lambda item: (-item[1], -item[2], -item[3], item[0]))

        slot_cap = (
            self.max_cold_start_slots
            if max_cold_start_slots is None
            else max(0, int(max_cold_start_slots))
        )
        slot_cap = min(slot_cap, top_k)

        merged: list[tuple[int, float]] = []
        t_idx = 0
        c_idx = 0
        cold_used = 0
        while len(merged) < top_k and (
            t_idx < len(trained_candidates) or c_idx < len(cold_candidates)
        ):
            has_trained = t_idx < len(trained_candidates)
            has_cold = c_idx < len(cold_candidates)
            can_take_cold = has_cold and (cold_used < slot_cap or not has_trained)

            if can_take_cold and (
                not has_trained or cold_candidates[c_idx][1] > trained_candidates[t_idx][1]
            ):
                mid, score, _, _ = cold_candidates[c_idx]
                merged.append((mid, score))
                c_idx += 1
                cold_used += 1
            elif has_trained:
                merged.append(trained_candidates[t_idx])
                t_idx += 1
            else:
                break

        return [self._format_result(movie_id, score) for movie_id, score in merged]


def build_movie_catalog(source_path: Path, output_path: Path) -> int:
    """Build a deduplicated movie catalog CSV from a ratings or movies CSV/CSV.GZ file."""
    source = Path(source_path)
    output = Path(output_path)

    opener = gzip.open if source.suffix == ".gz" else Path.open
    movies: dict[int, dict[str, Any]] = {}

    with opener(source, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            movie_id = int(row["movie_id"])
            if movie_id in movies:
                continue
            title = (row.get("title") or "").strip()
            genres = (row.get("genres") or "").strip()
            release_year = _parse_release_year(row, title)
            movies[movie_id] = {
                "movie_id": movie_id,
                "title": title,
                "genres": genres,
                "release_year": "" if release_year is None else str(release_year),
            }

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["movie_id", "title", "genres", "release_year"],
        )
        writer.writeheader()
        for movie_id in sorted(movies):
            writer.writerow(movies[movie_id])

    return len(movies)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a movie-catalog.csv file for NewUserRecommender."
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Input ratings/movies CSV or .csv.gz path.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination movie-catalog.csv path.",
    )
    args = parser.parse_args()
    count = build_movie_catalog(args.source, args.output)
    print(f"Wrote {count:,} movies to {args.output}")


if __name__ == "__main__":
    main()
