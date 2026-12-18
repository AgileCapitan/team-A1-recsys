# December 21 demo evidence

As of December 18, 2026, the [Product Backlog](https://github.com/orgs/AgileCapitan/projects/5) has 110 of 110 items Done, including the [interface redesign and its four tasks](https://github.com/AgileCapitan/team-A1-recsys/issues/162). All seven course epics are closed. [Sprint 3](https://github.com/orgs/AgileCapitan/projects/7) has five of five cards Done.

## Show the deployed recommendation

1. Open the [Streamlit app](https://team-a1-recsys.duckdns.org/). Sign in, rate a movie, inspect the refreshed recommendations, and edit the rating in My Ratings. Show the poster cards, streaming filters and watchlist.
2. Open [FastAPI health](https://team-a1-recsys.duckdns.org/api/health). The [December 18 Oracle deployment](https://github.com/AgileCapitan/team-A1-recsys/actions/runs/50323888373) verified model `movielens-v1`, ranking method `popularity`, loaded model and catalog, and `using_fallback=false`. The known-user check returned movie IDs **2858, 1196, 1210** in that order for user 1. New users follow the separate onboarding path.
3. Trace the model to [MLflow](https://team-a1-recsys.duckdns.org/mlflow/) and the [champion release](https://github.com/AgileCapitan/team-A1-recsys/actions/runs/50324441978). Registry entry `movie-recommender`, version 1, carries the `champion` alias. Both ranking methods share a bundle. The selected method determines the order of known-user recommendations.

## Evidence for the eight course goals

| Goal | What to show |
|---|---|
| G1 · Data understanding | Open the [profiling notebook](../notebooks/dataProfiling.ipynb) for schema, missing values, rating distributions and the temporal drift check. The saved rating PSI was 0.0017, below the 0.10 warning threshold. The profiling view lives in the notebook. |
| G2 · Data storage | [DVC stages](../dvc.yaml) and the [lockfile](../dvc.lock) track data preparation. [B2 ingestion](https://github.com/AgileCapitan/team-A1-recsys/pull/115) verifies the published dataset against its versioned manifest. |
| G3 · Cleaning and CI | Show the [cleaner](../src/data/cleaner.py), chronological split and training-only feature fitting in the root DVC pipeline. [CI checks](https://github.com/AgileCapitan/team-A1-recsys/actions/runs/50323466702) run the automated tests. Scheduled training uses a [separate DVC stage](../pipelines/retraining/dvc.yaml) on the published CSV. |
| G4 · MLflow training | [December 5 training](https://github.com/AgileCapitan/team-A1-recsys/actions/runs/47526303252) logged 1,000,209 ratings and the serving bundle. The [December 18 training check](https://github.com/AgileCapitan/team-A1-recsys/actions/runs/50324218005) reused the completed B2 v2 run and its evaluation. |
| G5 · MLflow evaluation | The [shared baseline job](https://github.com/AgileCapitan/team-A1-recsys/actions/runs/50316501658/job/155207854389) read back six metrics from the [MLflow run](https://team-a1-recsys.duckdns.org/mlflow/#/experiments/1/runs/67ecf67e0982429c9db35fd39f25d08a). See the scores below. |
| G6 · Registry and monitoring | Show the [offline warning rules](offline-quality.md) and [champion selection policy](champion-release.md). The [release workflow](https://github.com/AgileCapitan/team-A1-recsys/pull/170) registers the evaluated bundle, records the decision and publishes the selected version to B2. |
| G7 · Serving | The [Oracle deployment log](https://github.com/AgileCapitan/team-A1-recsys/actions/runs/50323888373) verifies B2 artifacts, FastAPI health and ordered recommendations. |
| G8 · Consumer app | Demonstrate [account and ratings persistence](https://github.com/AgileCapitan/team-A1-recsys/pull/127), [watchlists](https://github.com/AgileCapitan/team-A1-recsys/pull/159) and the [redesigned Streamlit interface](https://github.com/AgileCapitan/team-A1-recsys/pull/167). |

## Why popularity won

The [evaluation](../src/models/offline_evaluation.py) fits each candidate on the chronological training split. The full MovieLens benchmark used 800,164 training rows and 200,045 holdout rows at Unix cutoff 975768738. Of the holdout rows, 104,452 involved known users and movies. The averages cover 1,122 users with relevant held-out ratings.

| Candidate | Precision@10 | Recall@10 | NDCG@10 |
|---|---:|---:|---:|
| Popularity | 0.19946524 | 0.04932984 | **0.21443320** |
| Matrix factorization | 0.12798574 | 0.03609404 | 0.13944092 |

Popularity ranked relevant movies higher on this holdout and won on the primary metric, NDCG@10. A challenger must strictly improve on a comparable champion. A changed cohort requires comparable evidence before replacement.

The initial shared run recorded `first_baseline`. A drop of at least 0.02 in any tracked metric on comparable runs triggers a warning. The [monitor tests](../tests/test_quality_monitor.py) exercise the threshold. The [degraded candidate fixture](../tests/test_offline_evaluation.py) demonstrates a warning. Sprint 3 covered offline quality. Live prediction-distribution and user-behavior drift remain deferred.

## Production checks to capture

- **Ratings to training.** The [export trial](https://github.com/AgileCapitan/team-A1-recsys/actions/runs/50322220933) published 190 saved ratings under `test/noe/app-export/v2/`. The [merged workflow](../.github/workflows/train-recommender.yml) runs production export before scheduled training. Capture the first scheduled production manifest, verify a saved rating and match its dataset checksum to the MLflow run. Check edits, deletions and an unchanged rerun. The [release fixtures](../tests/test_retraining_releases.py) cover fresh and repeated inputs locally.
- **Oracle persistence.** Save a rating on a test account, then verify the same rating after a backend container restart and fresh login. Record the deployment or restart time and result. The [Compose configuration](../docker-compose.yml) mounts persistent storage and [API tests](../tests/test_api_auth_ratings.py) cover persistence and isolation.
