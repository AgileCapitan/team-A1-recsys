"""Rebuild the public MovieLens shelf from the project's cleaned ratings snapshot."""

import csv
import gzip
import json
from collections import Counter
from pathlib import Path

MIN_VOTES = 500
PRIOR_VOTES = 500
SHELF_SIZE = 20


def build(rows):
    counts, totals = Counter(), Counter()
    metadata = {}
    for row in rows:
        mid = int(row["movie_id"])
        counts[mid] += 1
        totals[mid] += int(row["rating"])
        if mid not in metadata:
            metadata[mid] = {
                "movie_id": mid,
                "title": row["title"],
                "genres": row["genres"].split("|"),
                "release_year": int(row["release_year"]),
            }
    mean = sum(totals.values()) / sum(counts.values())
    eligible = [mid for mid in counts if counts[mid] >= MIN_VOTES]

    def weighted(mid):
        return (totals[mid] + PRIOR_VOTES * mean) / (counts[mid] + PRIOR_VOTES)

    ordered = sorted(eligible, key=lambda mid: (-weighted(mid), -counts[mid], mid))
    return {
        "minimum_votes": MIN_VOTES,
        "prior_votes": PRIOR_VOTES,
        "movies": [
            {
                **metadata[mid],
                "rank": rank,
                "average": round(totals[mid] / counts[mid], 4),
                "votes": counts[mid],
            }
            for rank, mid in enumerate(ordered[:SHELF_SIZE], 1)
        ],
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    with gzip.open(root / "compressed_data.csv.gz", "rt", encoding="utf-8") as source:
        shelf = build(csv.DictReader(source))
    (root / "app/assets/top-rated.json").write_text(json.dumps(shelf, indent=2) + "\n")
