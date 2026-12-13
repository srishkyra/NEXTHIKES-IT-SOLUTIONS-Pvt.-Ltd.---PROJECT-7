"""Shared fixtures, the traceability rule and the report writer for the test suite."""

from __future__ import annotations

import html
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))  # the tests run against the source tree, installed or not
MODEL_DIR = Path(os.environ.get("TWEETCLF_MODEL_DIR", ROOT / "models" / "serving"))
RESULTS_PATH = Path(os.environ.get("TWEETCLF_RESULTS_PATH", ROOT / "reports" / "results.json"))
GOLDEN_PATH = ROOT / "tests" / "data" / "golden.json"
KINDS = {"unit", "integration", "regression", "api", "validation", "serialization", "consistency", "ui", "security", "perf", "smoke", "slow"}
REQUIREMENTS = {f"R-{n:02d}" for n in range(1, 27)}


# --------------------------------------------------------------------------- traceability
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Every test needs a kind marker and at least one requirement from R-01 to R-26; otherwise collection stops."""
    problems = []
    for item in items:
        reqs = [str(m.args[0]) for m in item.iter_markers("req") if m.args]
        if not reqs or not set(reqs) <= REQUIREMENTS:
            problems.append(f"{item.nodeid}: needs req('R-nn') with nn from 01 to 26, has {reqs}")
        kinds = sorted(KINDS & {m.name for m in item.iter_markers()})
        if not kinds:
            problems.append(f"{item.nodeid}: needs one of the kind markers {sorted(KINDS)}")
        item.user_properties.extend([("kinds", ",".join(kinds)), ("reqs", ",".join(sorted(set(reqs))))])  # written into junit.xml for the traceability matrix
    if problems:
        raise pytest.UsageError("traceability rule broken:\n" + "\n".join(problems[:20]))


# --------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="session")
def model_dir() -> Path:
    return MODEL_DIR


@pytest.fixture(scope="session")
def results() -> dict:
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def predictor():
    from tweetclf.inference import Predictor

    return Predictor.load(MODEL_DIR)


def build_client(predictor, **overrides):
    """A Flask test client on the real model. Rate limits are off unless the test asks for them."""
    from tweetclf.app import create_app
    from tweetclf.app.config import AppConfig

    settings = {"rate_limit": None, "batch_rate_limit": None, **overrides}
    return create_app(AppConfig(model_dir=MODEL_DIR, results_path=RESULTS_PATH, **settings), predictor).test_client()


@pytest.fixture(scope="session")
def client(predictor):
    return build_client(predictor)


@pytest.fixture(scope="session")
def golden() -> dict:
    if not GOLDEN_PATH.is_file():
        pytest.fail(f"{GOLDEN_PATH} is missing: run the 12.5 notebook cell, which writes it from the locked model")
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def golden_texts(golden) -> list[str]:
    return [row["text"] for row in golden["tweets"]]


@pytest.fixture()
def csv_upload():
    """Build the ``data=`` argument for a multipart CSV upload to the test client."""
    import io

    def make(content: bytes | str, filename: str = "tweets.csv", content_type: str = "text/csv") -> dict:
        raw = content.encode("utf-8") if isinstance(content, str) else content
        return {"file": (io.BytesIO(raw), filename, content_type)}

    return make


@dataclass
class LiveServer:
    base_url: str
    log_path: Path
    process: subprocess.Popen


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def start_gunicorn(workers: int = 1, extra_env: dict[str, str] | None = None) -> LiveServer:
    """Start the real service under gunicorn on a free port; its log goes to a file (a full pipe would block it)."""
    port = _free_port()
    log = Path(tempfile.mkstemp(prefix="tweetclf-live-", suffix=".log")[1])
    env = {
        **os.environ,
        "PORT": str(port),
        "WEB_CONCURRENCY": str(workers),
        "TWEETCLF_RATE_LIMIT": "off",
        "TWEETCLF_BATCH_RATE_LIMIT": "off",
        "TWEETCLF_MODEL_DIR": str(MODEL_DIR),
        "TWEETCLF_RESULTS_PATH": str(RESULTS_PATH),
        "PYTHONPATH": str(ROOT / "src"),
        **(extra_env or {}),
    }
    process = subprocess.Popen([sys.executable, "-m", "gunicorn", "-c", str(ROOT / "gunicorn.conf.py"), "--bind", f"127.0.0.1:{port}", "tweetclf.app.wsgi:app"], cwd=ROOT, env=env, stdout=log.open("wb"), stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    for _ in range(150):
        try:
            if urllib.request.urlopen(base + "/health", timeout=2).status == 200:
                return LiveServer(base, log, process)
        except Exception:
            time.sleep(0.3)
    process.kill()
    raise RuntimeError("the service did not start; log:\n" + log.read_text(errors="replace")[-2000:])


def stop_gunicorn(server: LiveServer) -> int:
    server.process.send_signal(signal.SIGTERM)
    try:
        return server.process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        server.process.kill()
        return -9


@pytest.fixture(scope="session")
def live_server():
    server = start_gunicorn()
    yield server
    stop_gunicorn(server)


# --------------------------------------------------------------------------- report writer: --report-dir DIR
def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--report-dir", default=None, help="write report.html and one log per failure into this folder")


def pytest_configure(config: pytest.Config) -> None:
    if config.getoption("--report-dir"):
        config.pluginmanager.register(_Reporter(Path(config.getoption("--report-dir"))), "tweetclf-reporter")


class _Reporter:
    def __init__(self, folder: Path) -> None:
        self.folder, self.rows, self.kinds, self.failures = folder, {}, {}, {}

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        for item in session.items:
            self.kinds[item.nodeid] = sorted(({m.name for m in item.iter_markers()} & KINDS))

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.when == "call" or (report.when == "setup" and report.outcome != "passed"):
            self.rows[report.nodeid] = (report.outcome, report.duration)
            if report.outcome == "failed":
                self.failures[report.nodeid] = report.longreprtext
        elif report.when == "teardown" and report.outcome == "failed":
            self.rows[report.nodeid] = ("error", report.duration)
            self.failures[report.nodeid] = report.longreprtext

    def pytest_sessionfinish(self, session: pytest.Session) -> None:
        folder = self.folder
        (folder / "failures").mkdir(parents=True, exist_ok=True)
        for nodeid, text in self.failures.items():
            (folder / "failures" / (re.sub(r"[^A-Za-z0-9_.-]+", "_", nodeid)[:150] + ".log")).write_text(text, encoding="utf-8")
        by_kind: dict[str, Counter] = {}
        for nodeid, (outcome, _) in self.rows.items():
            for kind in self.kinds.get(nodeid, []) or ["(none)"]:
                by_kind.setdefault(kind, Counter())[outcome] += 1
        cells = "".join(f"<tr><td>{html.escape(k)}</td><td>{sum(c.values())}</td><td>{c['passed']}</td><td>{c['failed'] + c['error']}</td><td>{c['skipped']}</td></tr>" for k, c in sorted(by_kind.items()))
        tests = "".join(f"<tr class='{o}'><td>{html.escape(n)}</td><td>{html.escape(','.join(self.kinds.get(n, [])))}</td><td>{o}</td><td>{d:.3f}</td></tr>" for n, (o, d) in sorted(self.rows.items()))
        failed = "".join(f"<h3>{html.escape(n)}</h3><pre>{html.escape(t)}</pre>" for n, t in self.failures.items()) or "<p>No failures.</p>"
        (folder / "report.html").write_text(
            "<!doctype html><meta charset='utf-8'><title>Test report</title><style>body{font-family:sans-serif;margin:2rem}td,th{border:1px solid #192216;padding:.2rem .5rem}"
            "table{border-collapse:collapse}.failed,.error{background:#C8B143}.skipped{background:#D6CDC0}pre{background:#F5F2EF;padding:.5rem;overflow:auto}</style>"
            f"<h1>Test report</h1><h2>By kind</h2><table><tr><th>kind</th><th>tests</th><th>passed</th><th>failed</th><th>skipped</th></tr>{cells}</table>"
            f"<h2>Failures</h2>{failed}<h2>All tests</h2><table><tr><th>test</th><th>kind</th><th>outcome</th><th>seconds</th></tr>{tests}</table>",
            encoding="utf-8",
        )
