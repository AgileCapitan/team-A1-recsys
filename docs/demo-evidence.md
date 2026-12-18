# Dec 21 demo evidence

Reviewed the course guide (page 3) against main at `6b3c881` on Dec 18. [Product Backlog #5](https://github.com/orgs/AgileCapitan/projects/5) had 105 items. [Sprint 3 #7](https://github.com/orgs/AgileCapitan/projects/7) marked #17, #18 and deferred #122 Todo, and #98 and #121 Done. No open PRs appeared in the overlap check. Board status alone does not establish acceptance.

| Course goal | Evidence and demo limits |
|---|---|
| G1 · Data understanding | Use the saved analysis in `notebooks/dataProfiling.ipynb`. Commit `bbd5abe` removed the Streamlit profiling tab. |
| G2 · DVC storage | `dvc.yaml`, `dvc.lock` and PR #115 track verified B2 input through fetch, clean, chronological split and train-fitted features. B2 release manifests version the shared input. |
| G3 · Cleaning and Actions | `src/data/cleaner.py` and its edge-case tests run under CI. Scheduled training reads the published B2 CSV directly. A successful scheduled job does not demonstrate a full DVC run. |
| G4 · MLflow training | [Dec 5 training](https://github.com/AgileCapitan/team-A1-recsys/actions/runs/47526303252) logged 1,000,209 ratings and MLflow run `67ecf67e0982429c9db35fd39f25d08a`. [Dec 18 scheduled job](https://github.com/AgileCapitan/team-A1-recsys/actions/runs/50285486917) explicitly skipped completed B2 v2 input. |
| G5 · MLflow evaluation | The notebook supplies the ranking benchmark. The PR adds automated holdout scoring. A first successful shared run of the new evaluator still needs evidence after review. |
| G6 · Registry and monitoring | PR #112 provides a gated release consumer with validation tests. The release contract requires an evaluated winner, registered immutable artifact, evidence tags and champion alias. A quality warning or baseline alone cannot authorize release. |
| G7 · Serving | PRs #99, #110 and #112 implement API prediction, artifact staging and release consumption. Existing predictor and release tests exercise the boundaries without changing Oracle. |
| G8 · Consumer app | PRs #127, #150 and #151 cover accounts, ratings and star controls. PR #159 adds the watchlist. The #98 dashboard disclaimer is included in this PR. |

## Remaining acceptance

- **#17 / #41 / #73.** Offline ranking regressions cover the reduced scope. Historic inference-score distribution drift, click/rating behavior drift and corresponding alert validation remain open.
- **#18 / #42.** The scheduled path discovers the highest published B2 version. Its identity includes dataset URI, manifest digest and trainer digest. The root DVC pipeline prepares data through features. The scheduled job in this PR uses a separate DVC stage to check B2 and train/evaluate against its verified manifest. The first shared run after merge is still pending. Alan deferred #122 (publishing app ratings).
- **#38–40 / #109.** Main before this PR contains the consumer and its contract in `docs/champion-release.md`. The registry producer, promotion policy and live evidence for a champion handoff still need verification. Keep release gated pending an approved handoff.
- **#98.** `tests/test_api_auth_ratings.py` covers isolation, persistence and watched filtering. `tests/test_my_ratings.py` covers login and editing. `tests/test_star_ratings_ui.py` exercises rating actions and refresh. Compose mounts `onboarding-data:/app/user-data` for the backend SQLite database. An observed Oracle container-restart persistence check remains outstanding.

## Full MovieLens benchmark

On the repository's `compressed_data.csv.gz`, the automated evaluator reproduced all six saved notebook scores to four decimal places. At the Unix timestamp cutoff 975768738, there were 800,164 training rows and 200,045 holdout rows. Of those holdout rows, 104,452 involved known users and movies. The averages cover 1,122 users with relevant held-out ratings.

| Candidate | Precision@10 | Recall@10 | NDCG@10 |
|---|---:|---:|---:|
| Popularity | 0.1995 | 0.0493 | 0.2144 |
| Matrix factorization | 0.1280 | 0.0361 | 0.1394 |

The fresh-release fixture in `tests/test_retraining_releases.py` drives the trainer and evaluator with fake B2 and local SQLite-backed MLflow. The first release creates a finished model run and six metrics. The second invocation reads only the unchanged manifest. Publishing the next release creates a second model run and initializes a baseline for its new holdout.
