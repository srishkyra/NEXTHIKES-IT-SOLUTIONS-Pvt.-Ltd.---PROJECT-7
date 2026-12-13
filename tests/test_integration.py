"""Several parts working together: refit and export, start-up refusals, import contracts, the real server (R-07, R-18, R-19, R-24)."""

from __future__ import annotations

import importlib
import io
import json
import os
import shutil
import subprocess
import sys
import tomllib
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from conftest import MODEL_DIR, RESULTS_PATH, ROOT, build_client, start_gunicorn, stop_gunicorn
from tweetclf import io as tio
from tweetclf.app import create_app
from tweetclf.app.config import AppConfig, ConfigError
from tweetclf.inference import Predictor
from tweetclf.models import DecisionRule
from tweetclf.pipeline import TextPipeline
from tweetclf.train import TrainConfig, export_serving_model, fit_pipeline, pipeline_from_notebook

pytestmark = [pytest.mark.integration, pytest.mark.req("R-24")]

DISASTER = [
    "wildfire evacuation ordered near the highway",
    "flood waters rising, rescue boats deployed",
    "earthquake damage reported downtown",
    "tornado warning issued, take shelter now",
    "building collapsed after the explosion",
    "hurricane makes landfall, thousands evacuated",
]
CALM = ["lovely coffee on a quiet sunday morning", "new album drops tonight, so excited", "my cat sleeps all day on the sofa", "great pizza at the corner restaurant", "watching a funny movie with friends", "baking bread for the weekend market"]
TOY_CONFIG = TrainConfig(
    word_params=dict(analyzer="word", ngram_range=(1, 1), min_df=1, max_df=1.0, sublinear_tf=False, token_pattern=r"(?u)\b\w+\b"), char_params=dict(analyzer="char_wb", ngram_range=(2, 4), min_df=1, max_df=1.0, sublinear_tf=True), select_k=60
)


def toy_data(n=12):
    texts = [f"{t} {i}" for i in range(n // 6 + 1) for t in DISASTER + CALM][: 2 * n]
    labels = [1 if any(t.startswith(d) for d in DISASTER) else 0 for t in texts]
    return texts, labels, list(range(len(texts)))


@pytest.fixture(scope="module")
def toy_pipeline():
    texts, labels, groups = toy_data(24)
    return fit_pipeline(texts, labels, groups, TOY_CONFIG)


def run_python(code: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, timeout=120)


# ------------------------------------------------------------------ package structure
def test_the_import_contracts_hold():
    exe = shutil.which("lint-imports") or str(Path(sys.executable).parent / "lint-imports")  # the kernel's own environment, even when its bin folder is not on PATH
    if not Path(exe).exists():
        pytest.skip("import-linter is not installed (pip install import-linter)")
    done = subprocess.run([exe], cwd=ROOT, capture_output=True, text=True, timeout=300, env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
    assert done.returncode == 0, done.stdout[-1500:]


@pytest.mark.parametrize("package, forbidden", [("tweetclf.inference", "tweetclf.train"), ("tweetclf.train", "tweetclf.inference"), ("tweetclf.app", "tweetclf.train"), ("tweetclf.inference", "flask")])
def test_no_forbidden_module_is_loaded(package, forbidden):
    done = run_python(f"import sys, {package}; bad = [m for m in sys.modules if m == '{forbidden}' or m.startswith('{forbidden}.')]; sys.exit(1 if bad else 0)")
    assert done.returncode == 0, done.stderr[-500:]


def test_the_inference_side_works_when_pandas_and_matplotlib_are_not_installed():
    code = (
        "import sys\nfor m in ('pandas', 'matplotlib', 'seaborn', 'flask'): sys.modules[m] = None\n"
        f"from tweetclf.inference import Predictor\np = Predictor.load(r'{MODEL_DIR}')\nassert p.predict(['wildfire evacuation near the highway'])[0].status == 'ok'"
    )
    done = run_python(code)
    assert done.returncode == 0, done.stderr[-800:]


def test_the_dependency_lists_are_lean():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert {d.split(">")[0].split("=")[0].split("<")[0] for d in pyproject["project"]["dependencies"]} == {"numpy", "scipy", "scikit-learn", "joblib"}
    inference = (ROOT / "requirements-inference.txt").read_text().lower()
    assert "flask" not in inference and "pandas" not in inference and "flask" in (ROOT / "requirements-app.txt").read_text().lower()


# ------------------------------------------------------------------ refit, export, load
@pytest.mark.req("R-07")
def test_fitting_twice_gives_identical_models(toy_pipeline):
    texts, labels, groups = toy_data(24)
    again = fit_pipeline(texts, labels, groups, TOY_CONFIG)
    assert toy_pipeline.probabilities(texts).tolist() == again.probabilities(texts).tolist()


@pytest.mark.req("R-07")
def test_the_seed_controls_the_calibration_folds():
    texts, labels, groups = toy_data(24)
    a = fit_pipeline(texts, labels, groups, TOY_CONFIG).probabilities(texts)
    b = fit_pipeline(texts, labels, groups, TrainConfig(**{**TOY_CONFIG.__dict__, "seed": 7})).probabilities(texts)
    assert not np.array_equal(a, b) and np.abs(a - b).max() < 0.5


def test_prepared_text_gives_the_same_model_as_raw_text():
    texts, labels, groups = toy_data(24)
    raw = [f"  {t} &amp; " for t in texts]
    from tweetclf.preprocessing import prepare_text

    a = fit_pipeline(raw, labels, groups, TOY_CONFIG).probabilities([prepare_text(t) for t in raw])
    b = fit_pipeline([prepare_text(t) for t in raw], labels, groups, TOY_CONFIG, prepared=True).probabilities([prepare_text(t) for t in raw])
    assert a.tolist() == b.tolist()


def test_a_fitted_model_has_sane_probabilities(toy_pipeline):
    p = toy_pipeline.probabilities(["wildfire evacuation near the highway", "quiet coffee on sunday"])
    assert p[0] > p[1] and ((p > 0) & (p < 1)).all()


def test_fit_save_load_predict_is_lossless(toy_pipeline, tmp_path):
    meta = {k: "x" for k in ("model_version", "model_sha256", "data_hash", "source")} | {"seed": 42, "threshold": 0.42, "uncertain_band": [0.1, 0.7], "metrics": {}, "training_rows": 24}
    tio.save_model(toy_pipeline.to_payload("x"), meta, tmp_path, "toy.joblib")
    loaded = Predictor.load(tmp_path)
    texts = DISASTER + CALM
    assert [p.probability for p in loaded.predict(texts)] == toy_pipeline.probabilities(texts).tolist()


def test_the_real_model_can_be_exported_again_with_the_same_answers_and_identity(predictor, tmp_path, golden_texts):
    meta = export_serving_model(predictor.pipeline, RESULTS_PATH, tmp_path)
    again = Predictor.load(tmp_path, expected_sha256=meta["artifact_sha256"])
    # The file hash can differ between two exports of the same model (pickle shares equal strings only when they are the same object),
    # so the identity that must not move is the model identity from results.json, and the answers.
    assert meta["artifact_sha256"] == tio.sha256_file(tmp_path / meta["artifact_file"]) and meta["model_sha256"] == predictor.model_sha256 and meta["model_version"] == predictor.model_version
    assert [p.probability for p in again.predict(golden_texts)] == [p.probability for p in predictor.predict(golden_texts)]


def test_export_refuses_a_rule_that_differs_from_results_json(predictor, tmp_path):
    other = TextPipeline(predictor.pipeline.features, predictor.pipeline.model, DecisionRule(0.5, 0.2, 0.8))
    with pytest.raises(ValueError, match="differs from results.json"):
        export_serving_model(other, RESULTS_PATH, tmp_path)


def test_the_notebook_converter_refuses_a_model_of_another_shape():
    class Block:
        parts_ = []
        select_k = 0

    class Builder:
        blocks_ = [("a", Block()), ("b", Block())]

    with pytest.raises(ValueError, match="one feature block"):
        pipeline_from_notebook(Builder(), object(), DecisionRule(0.4, 0.1, 0.7))
    Builder.blocks_ = [("a", Block())]
    with pytest.raises(ValueError, match="unexpected text block"):
        pipeline_from_notebook(Builder(), object(), DecisionRule(0.4, 0.1, 0.7))


# ------------------------------------------------------------------ start-up checks of the service
def test_the_service_refuses_a_results_file_of_another_model(predictor, tmp_path):
    doc = json.loads(RESULTS_PATH.read_text())
    doc["identity"]["model_sha256"] = "0" * 64
    other = tmp_path / "results.json"
    other.write_text(json.dumps(doc))
    with pytest.raises(ConfigError, match="different model"):
        create_app(AppConfig(model_dir=MODEL_DIR, results_path=other), predictor)


def test_the_service_refuses_a_damaged_model(tmp_path):
    shutil.copytree(MODEL_DIR, tmp_path / "m", copy_function=shutil.copyfile)  # content only: the copy must be writable
    f = next((tmp_path / "m").glob("*.joblib"))
    f.write_bytes(f.read_bytes()[:-10] + b"0" * 10)
    with pytest.raises(tio.ModelIntegrityError):
        create_app(AppConfig(model_dir=tmp_path / "m", results_path=RESULTS_PATH))


def test_the_service_refuses_a_wrong_pinned_hash():
    with pytest.raises(tio.ModelIntegrityError, match="pinned"):
        create_app(AppConfig(model_dir=MODEL_DIR, results_path=RESULTS_PATH, expected_sha256="0" * 64))


def test_the_wsgi_module_builds_the_app_from_the_environment(monkeypatch):
    monkeypatch.setenv("TWEETCLF_MODEL_DIR", str(MODEL_DIR))
    monkeypatch.setenv("TWEETCLF_RESULTS_PATH", str(RESULTS_PATH))
    import tweetclf.app.wsgi as wsgi

    wsgi = importlib.reload(wsgi)
    assert wsgi.app.test_client().get("/health").status_code == 200


def test_health_turns_degraded_when_the_loaded_model_no_longer_matches(predictor, monkeypatch):
    client = build_client(predictor)
    monkeypatch.setitem(predictor.metadata, "model_sha256", "0" * 64)
    r = client.get("/health")
    assert r.status_code == 503 and r.get_json()["status"] == "degraded" and r.get_json()["model_matches_results"] is False


def test_model_file_metadata_and_results_agree_on_the_identity(client, model_dir, results):
    meta = json.loads((model_dir / "metadata.json").read_text())
    health = client.get("/health").get_json()
    assert meta["model_sha256"] == results["identity"]["model_sha256"] == health["model_sha256"] and meta["artifact_sha256"] == health["artifact_sha256"]


def test_the_gunicorn_settings_load_the_model_once_before_forking(monkeypatch):
    import runpy

    monkeypatch.setenv("PORT", "9123")
    conf = runpy.run_path(str(ROOT / "gunicorn.conf.py"))
    assert conf["preload_app"] is True and conf["bind"].endswith(":9123") and conf["timeout"] >= 30


# ------------------------------------------------------------------ a file goes round the whole loop
def test_a_result_file_can_be_uploaded_again(client, predictor, golden_texts):
    import csv

    buffer = io.StringIO(newline="")
    csv.writer(buffer).writerows([["id", "text"], *[[i, t] for i, t in enumerate(golden_texts)]])
    first = client.post("/predict_batch", data={"file": (io.BytesIO(buffer.getvalue().encode()), "a.csv", "text/csv")}, content_type="multipart/form-data")
    second = client.post("/predict_batch", data={"file": (io.BytesIO(first.data), "b.csv", "text/csv")}, content_type="multipart/form-data")
    read = lambda r: list(csv.DictReader(io.StringIO(r.get_data(as_text=True).lstrip("\ufeff"), newline="")))
    sent_back = [r["text"] for r in read(first)]  # the text column of a result file is protected against formulas: "@user ..." becomes "'@user ..."
    assert second.status_code == 200 and [float(r["probability"]) for r in read(second)] == [p.probability for p in predictor.predict(sent_back)]
    assert all(a == b or b == "'" + a for a, b in zip(golden_texts, sent_back))


def test_one_log_line_per_request_without_the_text(client):
    import logging

    lines = []

    class Grab(logging.Handler):
        def emit(self, record):
            lines.append(record.getMessage())

    handler = Grab()
    logging.getLogger("tweetclf").addHandler(handler)
    try:
        client.post("/predict", json={"text": "CANARY-9f3a wildfire near the town"})
    finally:
        logging.getLogger("tweetclf").removeHandler(handler)
    entry = json.loads(lines[-1])
    assert len(lines) == 1 and entry["route"] == "/predict" and entry["status"] == 200 and "CANARY" not in lines[-1] and entry["text_chars"] == 34


# ------------------------------------------------------------------ the real server (gunicorn)
@pytest.mark.slow
def test_a_two_worker_server_answers_like_the_predictor_and_stops_cleanly(predictor, golden_texts):
    server = start_gunicorn(workers=2)
    try:

        def ask(text):
            req = urllib.request.Request(server.base_url + "/predict", data=json.dumps({"text": text}).encode(), headers={"Content-Type": "application/json"})
            return json.loads(urllib.request.urlopen(req, timeout=20).read())["probability"]

        with ThreadPoolExecutor(8) as pool:
            got = list(pool.map(ask, golden_texts))
        assert got == [p.probability for p in predictor.predict(golden_texts)]
    finally:
        code = stop_gunicorn(server)
    assert code == 0
    assert "Traceback" not in server.log_path.read_text(errors="replace")


@pytest.mark.slow
def test_a_server_with_a_wrong_pinned_hash_does_not_start():
    done = subprocess.run(
        [sys.executable, "-m", "gunicorn", "-c", str(ROOT / "gunicorn.conf.py"), "--bind", "127.0.0.1:0", "tweetclf.app.wsgi:app"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src"), "TWEETCLF_MODEL_DIR": str(MODEL_DIR), "TWEETCLF_RESULTS_PATH": str(RESULTS_PATH), "TWEETCLF_EXPECTED_SHA256": "0" * 64},
    )
    assert done.returncode != 0 and "pinned hash" in done.stdout + done.stderr
