"""Security: secrets, headers, injection, uploads, rate-limit spoofing, leaks and the container recipe (R-19, R-24)."""

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path

import pytest

from conftest import ROOT, build_client

pytestmark = [pytest.mark.security, pytest.mark.req("R-24")]
FIRE = "Wildfire evacuation ordered near the highway"
SKIP_DIRS = {".git", ".venv", ".venv313", "__pycache__", "node_modules", ".import_linter_cache", ".pytest_cache", "models", "ui", "data"}
SECRET_PATTERNS = {
    "AWS access key id": r"AKIA[0-9A-Z]{16}",
    "private key block": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "GitHub token": r"gh[pousr]_[A-Za-z0-9]{36,}",
    "Slack token": r"xox[baprs]-[A-Za-z0-9-]{10,}",
    "Google API key": r"AIza[0-9A-Za-z_-]{35}",
    "assigned credential": r"(?i)(api[_-]?key|secret|passwd|password|token)\s*[:=]\s*['\"][^'\"\s]{12,}['\"]",
}


def repo_text_files():
    for path in ROOT.rglob("*"):
        rel = path.relative_to(ROOT)
        if not path.is_file() or any(part in SKIP_DIRS or part.startswith(".venv") for part in rel.parts) or path.suffix in {".png", ".joblib", ".pyc", ".gz", ".zip", ".sqlite"} or path.stat().st_size > 2_000_000:
            continue
        try:
            yield rel, path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue


def parse_csv(response):
    return list(csv.DictReader(io.StringIO(response.get_data(as_text=True).lstrip("\ufeff"), newline="")))


def upload(client, content, filename="t.csv"):
    return client.post("/predict_batch", data={"file": (io.BytesIO(content.encode() if isinstance(content, str) else content), filename, "text/csv")}, content_type="multipart/form-data")


# ------------------------------------------------------------------ secrets
def test_no_secret_of_any_known_kind_is_in_the_repository():
    files = list(repo_text_files())
    hits = {name: [str(rel) for rel, text in files if re.search(pattern, text)] for name, pattern in SECRET_PATTERNS.items()}
    assert files and not any(hits.values()), {k: v for k, v in hits.items() if v}


def test_the_secret_scanner_does_catch_a_planted_secret():
    planted = {
        "AWS access key id": "AKIA" + "A" * 16,
        "private key block": "-----BEGIN RSA PRIVATE" + " KEY-----",
        "GitHub token": "ghp_" + "a" * 36,
        "Slack token": "xoxb-" + "1" * 12,
        "Google API key": "AIza" + "a" * 35,
        "assigned credential": 'password = "' + "x" * 14 + '"',
    }
    assert all(re.search(SECRET_PATTERNS[k], v) for k, v in planted.items()) and set(planted) == set(SECRET_PATTERNS)


def test_no_credential_files_are_in_the_repository():
    names = {".env", "id_rsa", "id_ed25519", "credentials.json", "secrets.json", ".netrc"}
    found = [
        str(p.relative_to(ROOT))
        for p in ROOT.rglob("*")
        if p.is_file() and not any(part in SKIP_DIRS or part.startswith(".venv") for part in p.relative_to(ROOT).parts) and (p.name in names or p.suffix in {".pem", ".key", ".p12", ".pfx"} or (p.name.startswith(".env.") and p.name != ".env.example"))
    ]
    assert not found


# ------------------------------------------------------------------ headers
@pytest.mark.parametrize("method, path, body", [("get", "/", None), ("post", "/predict", {"text": FIRE}), ("get", "/missing", None), ("get", "/static/app.js", None)])
def test_every_response_carries_the_security_headers(client, method, path, body):
    r = getattr(client, method)(path, **({"json": body} if body else {}))
    h = r.headers
    assert h["X-Content-Type-Options"] == "nosniff" and h["X-Frame-Options"] == "DENY" and h["Referrer-Policy"] == "no-referrer" and h["Cross-Origin-Opener-Policy"] == "same-origin"
    assert "camera=()" in h["Permissions-Policy"] and h["Content-Security-Policy"] and "Set-Cookie" not in h


def test_the_content_security_policy_forbids_inline_code_and_framing(client):
    csp = client.get("/").headers["Content-Security-Policy"]
    assert "default-src 'none'" in csp and "script-src 'self'" in csp and "style-src 'self'" in csp and "frame-ancestors 'none'" in csp
    assert "unsafe-inline" not in csp and "unsafe-eval" not in csp and "*" not in csp


def test_api_answers_are_not_cached_but_static_files_may_be(client):
    assert client.post("/predict", json={"text": FIRE}).headers["Cache-Control"] == "no-store" and "no-store" not in client.get("/static/app.js").headers.get("Cache-Control", "")


def test_hsts_is_sent_only_over_https(client):
    assert "Strict-Transport-Security" not in client.get("/health").headers
    assert "max-age" in client.get("/health", headers={"X-Forwarded-Proto": "https"}).headers["Strict-Transport-Security"]


def test_the_app_does_not_run_in_debug_or_testing_mode(client):
    assert client.application.debug is False and client.application.config["TESTING"] is False


# ------------------------------------------------------------------ injection
def test_markup_in_a_tweet_is_returned_as_json_data_only(client):
    payload = "<script>alert(1)</script><img src=x onerror=alert(2)>"
    r = client.post("/explain", json={"text": payload})
    assert r.mimetype == "application/json" and r.headers["X-Content-Type-Options"] == "nosniff" and r.get_json()["explanation"]["text_as_read"] == payload
    assert payload not in client.get("/").get_data(as_text=True)


def test_the_page_has_no_inline_script_style_or_handler(client):
    html = client.get("/").get_data(as_text=True)
    assert not re.search(r"<script(?![^>]*\bsrc=)", html) and not re.search(r"\sstyle\s*=|<style", html) and not re.search(r"\son[a-z]+\s*=", html, re.I)


def test_the_script_never_uses_a_dangerous_sink(client):
    script = client.get("/static/app.js").get_data(as_text=True)
    assert not [sink for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function", "javascript:") if sink in script]


@pytest.mark.parametrize("cell", ["=1+1", "-2+3", "@cmd", "\t=x"])
def test_formula_cells_are_neutralised_in_the_result_file(client, cell):
    quoted = '"' + cell.replace('"', '""') + '"'
    rows = parse_csv(upload(client, f"id,text\n{quoted},{quoted}\n"))
    assert rows[0]["text"].startswith("'") and rows[0]["id"].startswith("'")


@pytest.mark.parametrize("filename", ["../../../../tmp/pwned.csv", "..\\..\\pwned.csv"])
def test_an_upload_name_is_never_used_as_a_path_or_echoed(client, filename, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    r = upload(client, "text\nfire\n", filename)
    assert r.status_code in (200, 415) and not list(tmp_path.iterdir()) and not Path("/tmp/pwned.csv").exists()
    assert "pwned" not in r.get_data(as_text=True) and "pwned" not in r.headers.get("Content-Disposition", "")


@pytest.mark.parametrize("path", ["/static/../pyproject.toml", "/static/%2e%2e/%2e%2e/pyproject.toml"])
def test_static_files_cannot_be_escaped(client, path):
    assert client.get(path).status_code == 404


# ------------------------------------------------------------------ abuse and leaks
def test_a_spoofed_forwarded_for_header_does_not_bypass_the_rate_limit(predictor):
    limited = build_client(predictor, rate_limit=(2, 60))
    codes = [limited.post("/predict", json={"text": FIRE}, headers={"X-Forwarded-For": f"10.0.0.{i}"}).status_code for i in range(3)]
    assert codes == [200, 200, 429]


def test_an_unknown_field_name_is_not_echoed_in_full(client):
    r = client.post("/predict", json={"text": "x", "k" * 500: 1})
    assert r.status_code == 422 and len(r.get_json()["error"]["message"]) < 200


def test_a_body_that_is_not_utf_8_gets_a_clean_400(client):
    r = client.post("/predict", data=b'{"text": "\xff\xfe"}', content_type="application/json")
    assert r.status_code == 400 and "Traceback" not in r.get_data(as_text=True)


def test_errors_never_show_paths_or_library_names(client):
    bodies = [client.post("/predict", json={"text": 5}), client.get("/nothing"), client.put("/predict"), upload(client, b"\xff\xfe\x00", "a.csv"), upload(client, "id\n1\n")]
    text = " ".join(b.get_data(as_text=True) for b in bodies)
    assert not re.search(r"/home/|/usr/|site-packages|Traceback|sklearn|numpy|werkzeug|flask", text, re.I)


def test_the_real_server_never_logs_the_text_it_scored(live_server):
    import urllib.request

    canary = "CANARY-5d2e91 wildfire evacuation"
    req = urllib.request.Request(live_server.base_url + "/predict", data=json.dumps({"text": canary}).encode(), headers={"Content-Type": "application/json"})
    assert urllib.request.urlopen(req, timeout=20).status == 200
    log = live_server.log_path.read_text(errors="replace")
    assert "CANARY" not in log and '"route": "/predict"' in log


# ------------------------------------------------------------------ the container recipe (the Dockerfile is written in 12.7)
DOCKERFILE = ROOT / "Dockerfile"
needs_docker = pytest.mark.skipif(not DOCKERFILE.is_file(), reason="the Dockerfile is created in 12.7; the 12.7 gate requires these three tests to run and pass")


@needs_docker
def test_the_container_does_not_run_as_root():
    users = re.findall(r"^\s*USER\s+(\S+)", DOCKERFILE.read_text(), re.M)
    assert users and users[-1] not in ("root", "0")


@needs_docker
def test_no_secret_is_baked_into_the_image():
    text = DOCKERFILE.read_text()
    assert not re.search(r"(?im)^\s*(ENV|ARG)\s+\w*(SECRET|PASSWORD|TOKEN|API_?KEY)\w*\s*=?\s*\S+", text) and not re.search(r"COPY\s+.*\.env", text)
    ignore = (ROOT / ".dockerignore").read_text() if (ROOT / ".dockerignore").is_file() else ""
    assert ".env" in ignore and ".git" in ignore


@needs_docker
def test_the_image_has_a_healthcheck_and_a_pinned_base():
    text = DOCKERFILE.read_text()
    froms = re.findall(r"(?im)^FROM\s+(\S+)(?:\s+AS\s+(\S+))?", text)
    stages = {alias.lower() for _, alias in froms if alias}
    images = [image for image, _ in froms if image.lower() not in stages and image.lower() != "scratch"]
    assert "HEALTHCHECK" in text and images and all("@sha256:" in image for image in images)
