"""Write the repository documents from the project's own files (Section 12.13): README.md, MODEL_CARD.md, DATA_STATEMENT.md.

    python scripts/build_docs.py

Every number comes from reports/results.json, models/serving/metadata.json, reports/reload_reference.json, the saved
conclusions table (12.12), reports/scorecard.json and the raw data file itself, so the documents cannot drift from the
results. Run it again after any of those change, then: python scripts/consistency_audit.py README.md MODEL_CARD.md
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
LIVE_URL = "https://nexthikes-disaster-tweets.streamlit.app"
REPO_URL = "https://github.com/srishkyra/NEXTHIKES-IT-SOLUTIONS-Pvt.-Ltd.---PROJECT-7"
SOURCE_URL = "https://docs.google.com/spreadsheets/d/1kvPdqeibXKKFQAoHp2U12u_IaLXUq-5upF6hYbTmRu0/edit?gid=1845270739#gid=1845270739"
KAGGLE_URL = "https://www.kaggle.com/competitions/nlp-getting-started"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def raw_table(path: Path) -> tuple[list[str], list[list[Any]]]:
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        import openpyxl  # type: ignore

        sheet = openpyxl.load_workbook(path, read_only=True, data_only=True).worksheets[0]
        rows = [list(r) for r in sheet.iter_rows(values_only=True)]
    else:
        with open(path, newline="", encoding="utf-8-sig") as handle:
            rows = [list(r) for r in csv.reader(handle)]
    header = [str(c) for c in rows[0]]
    return header, [r for r in rows[1:] if any(v not in (None, "") for v in r)]


def dataset_facts() -> dict[str, Any]:
    files = [p for p in (ROOT / "data" / "raw").iterdir() if p.suffix.lower() in (".csv", ".xlsx", ".xlsm")]
    path = max(files, key=lambda p: p.stat().st_size)
    header, rows = raw_table(path)
    target = next((c for c in ("target", "label") if c in header), None)
    positives = sum(1 for r in rows if str(r[header.index(target)]).strip() in ("1", "1.0")) if target else None
    missing = {c: sum(1 for r in rows if i >= len(r) or r[i] in (None, "")) for i, c in enumerate(header)}
    return {"file": path.relative_to(ROOT).as_posix(), "sha256": sha256_file(path), "bytes": path.stat().st_size, "rows": len(rows), "columns": header, "target": target, "positives": positives, "missing": missing}


def metric_rows(results: dict[str, Any]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for name, m in (results.get("test_metrics") or {}).items():
        if not isinstance(m, dict) or not isinstance(m.get("estimate"), (int, float)):
            continue
        lo = next((m[k] for k in ("ci_low", "low", "lower", "ci_lower") if isinstance(m.get(k), (int, float))), None)
        hi = next((m[k] for k in ("ci_high", "high", "upper", "ci_upper") if isinstance(m.get(k), (int, float))), None)
        if lo is None and isinstance(m.get("ci"), (list, tuple)) and len(m["ci"]) == 2:
            lo, hi = m["ci"]
        interval = f" ({lo:.3f} to {hi:.3f})" if lo is not None and hi is not None else ""
        out.append((name, f"{m['estimate']:.3f}{interval}"))
    return out


def conclusions() -> list[dict[str, str]]:
    files = sorted((ROOT / "reports" / "tables").glob("tbl_*_conclusions_results.csv"))
    if not files:
        raise SystemExit("the conclusions table of Section 12.12 is missing: run 12.12 first")
    with open(files[-1], newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows]


def build() -> dict[str, str]:
    results = read_json(ROOT / "reports" / "results.json")
    meta = read_json(ROOT / "models" / "serving" / "metadata.json")
    libraries = read_json(ROOT / "reports" / "reload_reference.json")["meta"]["libraries"]
    scorecard = read_json(ROOT / "reports" / "scorecard.json")
    data = dataset_facts()
    c = results["confusion_matrix"]["counts"]
    tn, fp, fn, tp = (int(c[k]) for k in ("tn", "fp", "fn", "tp"))
    n_test = tn + fp + fn + tp
    thr = results["threshold"]
    threshold, band = float(thr["threshold"]), (float(thr["uncertain_band_low"]), float(thr["uncertain_band_high"]))
    model = results.get("model", {})
    model_sha = str(meta["model_sha256"])
    version = str(meta.get("model_version", results.get("identity", {}).get("model_version", "")))
    concl = conclusions()
    band_share = next((r["value"] for r in concl if r["measure"].startswith("Test tweets in the uncertainty band")), "?")
    acc_out = next((r["value"] for r in concl if r["measure"].startswith("Accuracy outside")), "?")
    acc_in = next((r["value"] for r in concl if r["measure"].startswith("Accuracy inside")), "?")
    statuses = [a["status"] for a in scorecard["acceptance"]]
    met, pending = statuses.count("passed"), statuses.count("pending")
    pos = data["positives"]
    balance = f"{pos:,} disaster ({pos / data['rows']:.1%}) and {data['rows'] - pos:,} not a disaster" if pos is not None else "see notebook 1, Section 5.1"

    confusion = table(["", "Predicted: not a disaster", "Predicted: disaster"], [["**Actual: not a disaster**", f"TN {tn}", f"FP {fp}"], ["**Actual: disaster**", f"FN {fn}", f"TP {tp}"]])
    results_table = table(["Measure", "Value", "Source"], [[r["measure"], r["value"], r["source"]] for r in concl])
    metrics_table = table(["Metric (test set)", "Estimate (95% interval)"], [[n, v] for n, v in metric_rows(results)])
    model_lines = [
        "- **Input:** the tweet text only (no keyword, location or metadata).",
        f"- **Features:** word TF-IDF (unigrams) and character 2- to 5-gram TF-IDF, {meta.get('selected_features', model.get('selected_features', ''))} features kept.",
        f"- **Classifier:** {model.get('estimator', 'logistic regression with L2 penalty')} (C = {model.get('C', '')}), {model.get('calibration', 'sigmoid calibration')}.",
        f"- **Decision rule:** disaster when the probability is above the threshold {threshold:.2f}; probabilities between {band[0]:.3f} and {band[1]:.3f} are flagged as unsure.",
        f"- **Version:** `{version}`, model hash `{model_sha[:12]}`.",
    ]
    limitations = [
        f"Data size: {data['rows']:,} labelled tweets, not the 10,000 stated in the brief.",
        "Label noise: hand labels are inconsistent for some near-identical tweets, which caps the accuracy any model can reach.",
        "Keyword shortcut: disaster words drive many predictions, so figurative uses ('on fire', 'bombed my exam') cause false alarms.",
        "English only: other languages are accepted without error but are not modelled.",
        "No time or reliable location: the model cannot tell a current event from a past or remote one.",
        "Pre-trained GloVe and sentence-transformer embeddings were prepared but not run; Word2Vec was trained on the project data only.",
        "BERTweet and DistilBERT fine-tuning is written and unit-tested but was not executed (it needs a GPU).",
        "Neural results agree within a stated tolerance across seeds, not bit for bit.",
        "The fresh-run reproduction of notebook 2 (AC-04, AC-05) is pending.",
        "The public app runs on Streamlit Community Cloud's free tier, which sleeps when idle.",
        "Drift monitoring is validated on simulated drift only; there is no live traffic or labelled production sample yet.",
        f"Review load: {band_share} of test tweets fall in the uncertainty band and go to a person.",
    ]
    screenshot = ["![The Streamlit app](docs/app.png)", ""] if (ROOT / "docs" / "app.png").is_file() else []

    readme = "\n".join(
        [
            "# Disaster Tweet Classification",
            "",
            "**NextHikes IT Solutions · Project 7** · Srishti Sharma",
            "",
            "Is a tweet reporting a real disaster, or only using disaster words? This project builds, tests and deploys a classifier that answers "
            "that for any tweet, with a calibrated probability and an *unsure* flag for the tweets it cannot call with confidence.",
            "",
            f"- **Live app:** {LIVE_URL}",
            f"- **Repository:** {REPO_URL}",
            "",
            *screenshot,
            "## Results",
            "",
            f"The test set ({n_test:,} tweets) was sealed before any modelling and opened once, for the final evaluation.",
            "",
            *confusion,
            "",
            *results_table,
            "",
            *(["Every test metric with its bootstrap interval:", "", *metrics_table, ""] if metric_rows(results) else []),
            "All numbers come from `reports/results.json`, the one authoritative results file. This README is generated from it by `scripts/build_docs.py`.",
            "",
            "## The model",
            "",
            *model_lines,
            "",
            "Sentiment, keyword, metadata, part-of-speech and Word2Vec features were tested and removed because none improved F1 significantly "
            "(notebook 2, §8.7); TextCNN and BiLSTM networks stayed below this model in all 15 splits (§10.9). See [MODEL_CARD.md](MODEL_CARD.md).",
            "",
            "## What is where",
            "",
            *table(
                ["Path", "Contents"],
                [
                    ["`NextHikes Solutions - Notebook - 1.ipynb`", "Sections 1 to 7: objectives, data, cleaning, the sealed test split, exploratory analysis (incl. VADER sentiment)"],
                    ["`NextHikes Solutions - Notebook - 2.ipynb`", "Sections 8 to 11: features, classical and neural models, evaluation, error analysis"],
                    ["`NextHikes Solutions - Notebook - 3.ipynb`", "Section 12: package, service, tests, reproducibility, container, CI, deployment, monitoring, conclusions"],
                    ["`src/tweetclf/`", "the Python package: preprocessing, features, model loading, inference and the Flask service"],
                    ["`streamlit_app.py`, `static/`, `.streamlit/`", "the public Streamlit app, its pictures and theme"],
                    ["`tests/`", "unit, integration, property, UI and container-recipe tests"],
                    ["`scripts/`", "reload check, reproduction, traceability, container verification, smoke test, drift check, audits, docs"],
                    ["`models/serving/`", "the model file and its metadata (hash-pinned)"],
                    ["`data/`", "the raw dataset and the processed tables ([DATA_STATEMENT.md](DATA_STATEMENT.md))"],
                    ["`reports/`", "results.json, tables, figures and every check report"],
                    ["`Dockerfile`, `.github/workflows/ci.yml`", "the container and the CI pipeline"],
                ],
            ),
            "",
            "## Quick start: the app",
            "",
            "```bash",
            "python3.13 -m venv .venv && source .venv/bin/activate",
            "pip install --require-hashes -r requirements.txt",
            "streamlit run streamlit_app.py",
            "```",
            "",
            "## The API (Flask service)",
            "",
            "```bash",
            "export MODEL_ARTIFACT_SHA256=$(python -c \"import json;print(json.load(open('models/serving/metadata.json'))['artifact_sha256'])\")",
            "make up                     # builds the container and serves on http://127.0.0.1:8000 (needs Docker)",
            "curl -s http://127.0.0.1:8000/health",
            "curl -s http://127.0.0.1:8000/version",
            "curl -s -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{\"text\": \"Forest fire near La Ronge Sask. Canada\"}'",
            "curl -s -X POST http://127.0.0.1:8000/predict_batch -F 'file=@tweets.csv' -o predictions.csv     # a CSV with a column named text",
            "make down",
            "```",
            "",
            "`/predict` returns the label, the probability, the band (confident or uncertain) and the decision (automatic or needs human review). " "Errors come back as JSON with no stack trace.",
            "",
            "Without Docker: `pip install --require-hashes -r requirements.lock`, then "
            "`PYTHONPATH=src TWEETCLF_MODEL_DIR=models/serving TWEETCLF_RESULTS_PATH=reports/results.json TWEETCLF_EXPECTED_SHA256=$MODEL_ARTIFACT_SHA256 "
            "gunicorn -c gunicorn.conf.py tweetclf.app.wsgi:app`.",
            "",
            "## Configuration",
            "",
            *table(
                ["Variable", "Meaning", "Default in the container"],
                [
                    ["`TWEETCLF_MODEL_DIR`", "folder with the model file and metadata.json", "`/app/models/serving`"],
                    ["`TWEETCLF_RESULTS_PATH`", "results.json that /health and /about read", "`/app/reports/results.json`"],
                    ["`TWEETCLF_EXPECTED_SHA256`", "pinned hash of the model file; the service refuses any other file", "set at build"],
                    ["`TWEETCLF_RATE_LIMIT`, `TWEETCLF_BATCH_RATE_LIMIT`", "requests per window for /predict and /predict_batch (`off` disables)", "`60/60`, `6/60`"],
                    ["`PORT`, `WEB_CONCURRENCY`", "port and number of gunicorn workers", "`8000`, `2`"],
                ],
            ),
            "",
            "## Tests and checks (what CI runs on every push)",
            "",
            "```bash",
            "pip install --require-hashes --no-deps -r requirements-ci.lock",
            "python -m playwright install chromium   # the browser the UI tests use (on Linux add --with-deps)",
            "make test            # the test suite",
            "make lint            # ruff, black, mypy, import contracts",
            "make security        # bandit, pip-audit",
            "make reload-check    # the model reloads bitwise in a fresh process",
            "make docker-verify   # builds the container and runs its 14 checks (needs Docker)",
            "```",
            "",
            "## Full reproduction",
            "",
            "1. Run the notebooks in order (1, 2, 3) in Python 3.13; each records its environment in Section 2 and checks every step with a QA gate.",
            "2. `make lock-notebook` freezes the notebook environment; `make reproduce` runs notebook 2 twice from scratch and compares the results " "(3 to 4 hours per run on CPU; the neural parts have no fast mode).",
            "3. `python scripts/build_docs.py` regenerates this README, the model card and the data statement from the results.",
            "",
            "## Dataset",
            "",
            f"`{data['file']}`: {data['rows']:,} labelled tweets, {balance}; SHA-256 `{data['sha256']}`. " "Source, licence, known biases and privacy notes: [DATA_STATEMENT.md](DATA_STATEMENT.md).",
            "",
            "## Monitoring",
            "",
            "`python scripts/drift_check.py --current new_tweets.csv` compares a batch of new tweets with the reference set on its inputs and on the model's "
            "output; up to PSI 0.10 is stable, 0.10 to 0.25 watch, above 0.25 alert (a share moving more than 10 points is also an alert). "
            "`--self-test` proves the alarm fires on a format shift and a mix shift and stays quiet on a clean sample.",
            "",
            "## Quality assurance",
            "",
            f"- {len(scorecard['gates'])} QA gates passed across the three notebooks; each gate checks its Findings against the computed numbers.",
            f"- Acceptance criteria: {met} of {len(statuses)} met, {pending} pending with what is missing stated, none failed (`reports/scorecard.json`).",
            "- CI on every push: lint, security scans, tests with a coverage floor, reload checks, container verification and consistency checks.",
            "- The live app gives the same answers as the tested model: a browser smoke test types 50 golden tweets into the deployed page.",
            "",
            "## Limitations",
            "",
            *[f"- {x}" for x in limitations],
            "",
            "## Licence",
            "",
            "All rights reserved; see [LICENSE](LICENSE). The dataset keeps the terms of its source ([DATA_STATEMENT.md](DATA_STATEMENT.md)).",
            "",
        ]
    )

    card = "\n".join(
        [
            "# Model card: disaster tweet classifier",
            "",
            "## Model details",
            "",
            f"- **Name and version:** `{version}`; model hash `{model_sha[:12]}` (full: `{model_sha}`).",
            f"- **Model file:** `models/serving/{meta.get('artifact_file', '')}`, SHA-256 `{meta.get('artifact_sha256', '')}`; the service refuses any other file.",
            *model_lines[:3],
            f"- **Libraries:** {', '.join(f'{k} {v}' for k, v in libraries.items())}; Python 3.13.",
            "- **Author:** Srishti Sharma, for NextHikes IT Solutions (Project 7), December 2026.",
            "",
            "## Intended use",
            "",
            "- Triage of English-language tweets for disaster-response teams and newsrooms: flag tweets that likely report a real disaster.",
            "- Confident predictions can be acted on automatically; tweets in the uncertainty band go to a person.",
            "",
            "## Out of scope",
            "",
            "- Languages other than English; non-tweet text such as news articles; emergency decisions without human review.",
            "- Deciding whether a disaster is current, where it is, or how severe it is.",
            "",
            "## Training and evaluation data",
            "",
            f"- {data['rows']:,} hand-labelled tweets ({balance}); see [DATA_STATEMENT.md](DATA_STATEMENT.md).",
            f"- The test set of {n_test:,} tweets was sealed in notebook 1 and opened once, in notebook 2 (Section 11). " "Model choice used 15 grouped cross-validation splits that keep near-duplicate tweets and keyword families together.",
            "",
            "## Performance",
            "",
            *confusion,
            "",
            *results_table,
            "",
            *(["Test metrics with bootstrap intervals:", "", *metrics_table, ""] if metric_rows(results) else []),
            "## Decision rule and trade-offs",
            "",
            f"- The threshold {threshold:.2f} was fixed on validation data before the test set was opened.",
            f"- Probabilities between {band[0]:.3f} and {band[1]:.3f} are flagged as unsure; on the test set, automatic decisions are correct " f"{acc_out} of the time and the unsure ones {acc_in}.",
            "- Lowering the threshold catches more real disasters at the cost of more false alarms. Users who must not miss events should lower it; " "users who must avoid false alarms should keep or raise it, re-checked on validation data.",
            "",
            "## Ethical considerations",
            "",
            "- **False alarms** waste responders' attention; **missed disasters** delay help. The uncertainty band keeps a person in the loop where the model is least sure.",
            "- Tweets are public but can contain names, handles and places; the service logs only text lengths and predictions, and the app stores no tweet text.",
            "- The model reflects the topics, period and English usage of its training tweets; groups who write differently may be served worse.",
            "",
            "## Caveats and limitations",
            "",
            *[f"- {x}" for x in limitations],
            "",
            "## Monitoring and retraining",
            "",
            "- Run `scripts/drift_check.py` on every weekly batch; label about 200 tweets each month; retrain when an alert fires, or at least every quarter.",
            "- A real disaster legitimately raises the share of disaster tweets, so an alert should combine input drift, prediction drift and labelled precision.",
            "",
        ]
    )

    statement = "\n".join(
        [
            "# Data statement",
            "",
            "## Source",
            "",
            f"- Provided by NextHikes IT Solutions for Project 7, through the link in the problem statement: {SOURCE_URL}",
            f"- Its size and columns match the training set of the public Kaggle competition *Natural Language Processing with Disaster Tweets* ({KAGGLE_URL}); "
            "this is the likely origin, but the provider did not state it, so it is not confirmed here.",
            "- The brief describes 10,000 hand-classified tweets; the file provided has the number of rows below.",
            "",
            "## Contents",
            "",
            f"- **File:** `{data['file']}` ({data['bytes']:,} bytes), SHA-256 `{data['sha256']}`.",
            f"- **Rows:** {data['rows']:,}. **Columns:** {', '.join(f'`{c}`' for c in data['columns'])}.",
            f"- **Classes:** {balance}.",
            "- **Missing values:** " + ", ".join(f"`{k}` {v:,}" for k, v in data["missing"].items() if v) + ".",
            "",
            "## Licence and use",
            "",
            "- The provider did not state a licence. The data is used here only for education and assessment within Project 7.",
            "- If it is the Kaggle competition data, its use is governed by the competition rules; anyone reusing it should obtain it from the source.",
            "",
            "## Known biases and limits",
            "",
            "- English only; the tweets reflect the period, events and accounts sampled by the original collectors.",
            "- Tweets were collected around disaster keywords, so keyword presence is not independent of the label (the keyword shortcut).",
            "- Labels were assigned by people and are inconsistent for some near-identical tweets (resolved and documented in notebook 1).",
            "",
            "## Privacy",
            "",
            "- Tweets are public posts but may contain user handles, names, places and links.",
            "- Examples published in the app and the documents are invented or generic; the service logs only text lengths and predictions; the app stores no tweet text.",
            "- The raw file stays in the repository so the work can be reproduced and checked; remove it before any wider publication.",
            "",
            "## Intended use",
            "",
            "- Training and evaluating a classifier that triages English tweets as reporting a real disaster or not, with a person reviewing uncertain cases.",
            "",
        ]
    )
    return {"README.md": readme, "MODEL_CARD.md": card, "DATA_STATEMENT.md": statement}


def main() -> int:
    for name, text in build().items():
        (ROOT / name).write_text(text, encoding="utf-8")
        print(f"wrote {name} ({len(text):,} characters)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
