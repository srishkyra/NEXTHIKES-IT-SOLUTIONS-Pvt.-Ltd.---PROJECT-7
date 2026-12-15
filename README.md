# Disaster Tweet Classification

**NextHikes IT Solutions · Project 7** · Srishti Sharma

Is a tweet reporting a real disaster, or only using disaster words? This project builds, tests and deploys a classifier that answers that for any tweet, with a calibrated probability and an *unsure* flag for the tweets it cannot call with confidence.

- **Live app:** https://nexthikes-disaster-tweets.streamlit.app
- **Repository:** https://github.com/srishkyra/NEXTHIKES-IT-SOLUTIONS-Pvt.-Ltd.---PROJECT-7

![The Streamlit app](docs/app.png)

## Results

The test set (1,360 tweets) was sealed before any modelling and opened once, for the final evaluation.

|  | Predicted: not a disaster | Predicted: disaster |
|---|---|---|
| **Actual: not a disaster** | TN 635 | FP 173 |
| **Actual: disaster** | FN 131 | TP 421 |

| Measure | Value | Source |
|---|---|---|
| Accuracy | 0.776 (95% CI 0.750 to 0.802) | results.json (test set) |
| Precision, disaster class | 0.709 (95% CI 0.661 to 0.755) | results.json (test set) |
| Recall, disaster class | 0.763 (95% CI 0.727 to 0.800) | results.json (test set) |
| F1, disaster class | 0.735 (95% CI 0.703 to 0.768) | results.json (test set) |
| Specificity (ordinary tweets kept as ordinary) | 0.786 | results.json (test set) |
| False alarms | 173 of 808 ordinary tweets (21.4%) | confusion matrix |
| Missed disasters | 131 of 552 disaster tweets (23.7%) | confusion matrix |
| Test tweets in the uncertainty band (0.107 to 0.737) | 54.1% | test predictions |
| Accuracy outside the band (automatic decisions) | 0.896 | test predictions |
| Accuracy inside the band (sent to a person) | 0.675 | test predictions |
| Errors that fall inside the band | 239 of 304 (78.6%) | test predictions |
| PR-AUC over 15 grouped splits | 0.841 (0.826 to 0.856) | notebook 2, Findings 10.9 |
| PR-AUC on keyword families never seen in training | 0.794 (best network 0.773) | notebook 2, Findings 10.9 |
| Latency under load, p95 | 188 ms at 80 requests/s, no errors | 12.7 container report |

Every test metric with its bootstrap interval:

| Metric (test set) | Estimate (95% interval) |
|---|---|
| Brier | 0.147 |
| Cohen kappa | 0.542 |
| ECE (10 bins) | 0.041 |
| F1 | 0.735 |
| F2 | 0.751 |
| MCC | 0.543 |
| PR-AUC | 0.837 |
| ROC-AUC | 0.853 |
| accuracy | 0.776 |
| accuracy on automatic labels | 0.896 |
| coverage of automatic labels | 0.459 |
| false-positive rate | 0.214 |
| log-loss | 0.457 |
| precision | 0.709 |
| recall | 0.763 |
| specificity | 0.786 |

All numbers come from `reports/results.json`, the one authoritative results file. This README is generated from it by `scripts/build_docs.py`.

## The model

- **Input:** the tweet text only (no keyword, location or metadata).
- **Features:** word TF-IDF (unigrams) and character 2- to 5-gram TF-IDF, 10000 features kept.
- **Classifier:** logistic regression with L2 penalty (C = 1.0), sigmoid, three internal fits averaged.
- **Decision rule:** disaster when the probability is above the threshold 0.42; probabilities between 0.107 and 0.737 are flagged as unsure.
- **Version:** `nb2-LR-L2-sigmoid-a0a9c6c396eb`, model hash `a0a9c6c396eb`.

Sentiment, keyword, metadata, part-of-speech and Word2Vec features were tested and removed because none improved F1 significantly (notebook 2, §8.7); TextCNN and BiLSTM networks stayed below this model in all 15 splits (§10.9). See [MODEL_CARD.md](MODEL_CARD.md).

## What is where

| Path | Contents |
|---|---|
| `NextHikes Solutions - Notebook - 1.ipynb` | Sections 1 to 7: objectives, data, cleaning, the sealed test split, exploratory analysis (incl. VADER sentiment) |
| `NextHikes Solutions - Notebook - 2.ipynb` | Sections 8 to 11: features, classical and neural models, evaluation, error analysis |
| `NextHikes Solutions - Notebook - 3.ipynb` | Section 12: package, service, tests, reproducibility, container, CI, deployment, monitoring, conclusions |
| `src/tweetclf/` | the Python package: preprocessing, features, model loading, inference and the Flask service |
| `streamlit_app.py`, `static/`, `.streamlit/` | the public Streamlit app, its pictures and theme |
| `tests/` | unit, integration, property, UI and container-recipe tests |
| `scripts/` | reload check, reproduction, traceability, container verification, smoke test, drift check, audits, docs |
| `models/serving/` | the model file and its metadata (hash-pinned) |
| `data/` | the raw dataset and the processed tables ([DATA_STATEMENT.md](DATA_STATEMENT.md)) |
| `reports/` | results.json, tables, figures and every check report |
| `Dockerfile`, `.github/workflows/ci.yml` | the container and the CI pipeline |

## Quick start: the app

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install --require-hashes -r requirements.txt
streamlit run streamlit_app.py
```

## The API (Flask service)

```bash
export MODEL_ARTIFACT_SHA256=$(python -c "import json;print(json.load(open('models/serving/metadata.json'))['artifact_sha256'])")
make up                     # builds the container and serves on http://127.0.0.1:8000 (needs Docker)
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/version
curl -s -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{"text": "Forest fire near La Ronge Sask. Canada"}'
curl -s -X POST http://127.0.0.1:8000/predict_batch -F 'file=@tweets.csv' -o predictions.csv     # a CSV with a column named text
make down
```

`/predict` returns the label, the probability, the band (confident or uncertain) and the decision (automatic or needs human review). Errors come back as JSON with no stack trace.

Without Docker: `pip install --require-hashes -r requirements.lock`, then `PYTHONPATH=src TWEETCLF_MODEL_DIR=models/serving TWEETCLF_RESULTS_PATH=reports/results.json TWEETCLF_EXPECTED_SHA256=$MODEL_ARTIFACT_SHA256 gunicorn -c gunicorn.conf.py tweetclf.app.wsgi:app`.

## Configuration

| Variable | Meaning | Default in the container |
|---|---|---|
| `TWEETCLF_MODEL_DIR` | folder with the model file and metadata.json | `/app/models/serving` |
| `TWEETCLF_RESULTS_PATH` | results.json that /health and /about read | `/app/reports/results.json` |
| `TWEETCLF_EXPECTED_SHA256` | pinned hash of the model file; the service refuses any other file | set at build |
| `TWEETCLF_RATE_LIMIT`, `TWEETCLF_BATCH_RATE_LIMIT` | requests per window for /predict and /predict_batch (`off` disables) | `60/60`, `6/60` |
| `PORT`, `WEB_CONCURRENCY` | port and number of gunicorn workers | `8000`, `2` |

## Tests and checks (what CI runs on every push)

```bash
pip install --require-hashes --no-deps -r requirements-ci.lock
python -m playwright install chromium   # the browser the UI tests use (on Linux add --with-deps)
make test            # the test suite
make lint            # ruff, black, mypy, import contracts
make security        # bandit, pip-audit
make reload-check    # the model reloads bitwise in a fresh process
make docker-verify   # builds the container and runs its 14 checks (needs Docker)
```

## Full reproduction

1. Run the notebooks in order (1, 2, 3) in Python 3.13; each records its environment in Section 2 and checks every step with a QA gate.
2. `make lock-notebook` freezes the notebook environment; `make reproduce` runs notebook 2 twice from scratch and compares the results (3 to 4 hours per run on CPU; the neural parts have no fast mode).
3. `python scripts/build_docs.py` regenerates this README, the model card and the data statement from the results.

## Dataset

`data/raw/twitter_disaster.xlsx`: 7,613 labelled tweets, 3,271 disaster (43.0%) and 4,342 not a disaster; SHA-256 `e194926d32a006da46eb835f3e4b1e6ad56f354e3c98d88c5a49ec92a25ae519`. Source, licence, known biases and privacy notes: [DATA_STATEMENT.md](DATA_STATEMENT.md).

## Monitoring

`python scripts/drift_check.py --current new_tweets.csv` compares a batch of new tweets with the reference set on its inputs and on the model's output; up to PSI 0.10 is stable, 0.10 to 0.25 watch, above 0.25 alert (a share moving more than 10 points is also an alert). `--self-test` proves the alarm fires on a format shift and a mix shift and stays quiet on a clean sample.

## Quality assurance

- 95 QA gates passed across the three notebooks; each gate checks its Findings against the computed numbers.
- Acceptance criteria: 15 of 22 met, 4 pending with what is missing stated, none failed (`reports/scorecard.json`).
- CI on every push: lint, security scans, tests with a coverage floor, reload checks, container verification and consistency checks.
- The live app gives the same answers as the tested model: a browser smoke test types 50 golden tweets into the deployed page.

## Limitations

- Data size: 7,613 labelled tweets, not the 10,000 stated in the brief.
- Label noise: hand labels are inconsistent for some near-identical tweets, which caps the accuracy any model can reach.
- Keyword shortcut: disaster words drive many predictions, so figurative uses ('on fire', 'bombed my exam') cause false alarms.
- English only: other languages are accepted without error but are not modelled.
- No time or reliable location: the model cannot tell a current event from a past or remote one.
- Pre-trained GloVe and sentence-transformer embeddings were prepared but not run; Word2Vec was trained on the project data only.
- BERTweet and DistilBERT fine-tuning is written and unit-tested but was not executed (it needs a GPU).
- Neural results agree within a stated tolerance across seeds, not bit for bit.
- The fresh-run reproduction of notebook 2 (AC-04, AC-05) is pending.
- The public app runs on Streamlit Community Cloud's free tier, which sleeps when idle.
- Drift monitoring is validated on simulated drift only; there is no live traffic or labelled production sample yet.
- Review load: 54.1% of test tweets fall in the uncertainty band and go to a person.

## Licence

All rights reserved; see [LICENSE](LICENSE). The dataset keeps the terms of its source ([DATA_STATEMENT.md](DATA_STATEMENT.md)).
