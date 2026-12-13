# Disaster Tweet Classification

**NextHikes IT Solutions · Project 7** · Srishti Sharma

Is a tweet reporting a real disaster, or only using disaster words? This project builds, tests and deploys a classifier that answers that for any tweet, with a calibrated probability and an *unsure* flag for the tweets the model cannot call with confidence.

- **Live app:** https://nexthikes-disaster-tweets.streamlit.app
- **Repository:** https://github.com/srishkyra/NEXTHIKES-IT-SOLUTIONS-Pvt.-Ltd.---PROJECT-7

## Results on the held-out test set

The test set (1,360 tweets) was sealed before any modelling and opened once, for the final evaluation.

| Metric | Value |
|---|---|
| Accuracy | 77.6% |
| Precision (disaster) | 70.9% |
| Recall (disaster) | 76.3% |
| F1 (disaster) | 73.5% |

| | Predicted: not a disaster | Predicted: disaster |
|---|---|---|
| **Actual: not a disaster** | TN 635 | FP 173 |
| **Actual: disaster** | FN 131 | TP 421 |

- **Model:** logistic regression (L2) with sigmoid calibration, model hash `a0a9c6c396eb`.
- **Decision rule:** a tweet is a disaster when its probability is above the threshold 0.42; between 0.107 and 0.737 it is flagged as unsure for a person to check.
- Every number comes from `reports/results.json`, the one authoritative results file; the app, this README and the report quote it.

## What is where

| Path | Contents |
|---|---|
| `NextHikes Solutions - Notebook - 1.ipynb` | Sections 1 to 7: objectives, data, cleaning, the sealed test split and exploratory analysis (including VADER sentiment) |
| `NextHikes Solutions - Notebook - 2.ipynb` | Sections 8 to 11: features, classical and neural models, evaluation and error analysis |
| `NextHikes Solutions - Notebook - 3.ipynb` | Section 12: package, service, tests, reproducibility, container, CI, deployment and monitoring |
| `src/tweetclf/` | the Python package: preprocessing, features, model loading, inference and the Flask service |
| `streamlit_app.py`, `static/`, `.streamlit/` | the public Streamlit app, its pictures and theme |
| `tests/` | unit, integration, property, UI and container-recipe tests |
| `scripts/` | reload check, reproduction, traceability, container verification, smoke test, drift check, consistency audit |
| `models/serving/` | the model file and its metadata (hash-pinned) |
| `reports/` | results.json, tables, figures and every check report |
| `Dockerfile`, `.github/workflows/ci.yml` | the container and the CI pipeline |

## Run it

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install --require-hashes -r requirements.txt     # the app's hash-locked packages
streamlit run streamlit_app.py
```

Checks (what CI runs on every push):

```bash
pip install --require-hashes --no-deps -r requirements-ci.lock
make test            # the test suite
make lint            # ruff, black, mypy, import contracts
make security        # bandit, pip-audit
make reload-check    # the model reloads bitwise in a fresh process
make docker-verify   # builds the container and runs its 14 checks (needs Docker)
```

## Quality assurance

- 94 QA gates passed across the three notebooks; each gate checks its Findings against the computed numbers.
- CI on every push: lint, security scans, tests with a 90% coverage floor, reload checks, container verification and consistency checks.
- The live app gives the same answers as the tested model: a browser smoke test types 50 golden tweets into the deployed page.
- Fresh-run reproduction of notebook 2 (AC-04, AC-05): pending: `make reproduce` runs notebook 2 twice from scratch (3 to 4 hours per run).

## Monitoring

`scripts/drift_check.py` compares a batch of new tweets with the reference set, on the inputs (length, words, links, hashtags, mentions, capitals, digits) and on the model's output (probability distribution, share predicted as disaster, share flagged unsure).

```bash
python scripts/drift_check.py --current new_tweets.csv --report reports/drift_report.json
```

| Status | Rule | Action |
|---|---|---|
| stable | every PSI up to 0.10, every share within 5 points | nothing to do |
| watch | a PSI between 0.10 and 0.25, or a share 5 to 10 points away | look at the statistic and check again with the next batch |
| alert | a PSI above 0.25, or a share more than 10 points away | label a sample of the new tweets by hand and measure precision and recall on it; if they fall, retrain with notebook 2 and re-run the Section 12 checks before redeploying |

`python scripts/drift_check.py --self-test` proves the alarm works: a clean control raises no alert, a format shift and a mix shift each raise one.

---
Project work by Srishti Sharma for NextHikes IT Solutions, December 2026.
