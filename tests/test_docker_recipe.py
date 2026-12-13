"""The container recipe, the dependency locks, the helper scripts and the CI workflow, checked as text and by running the helpers.

The image itself (build, start, health, hardening, shutdown, load, scan) is verified by scripts/container_verify.py; this file checks
everything that can be checked without a Docker engine, so that it runs in every environment.
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from conftest import ROOT

pytestmark = [pytest.mark.security, pytest.mark.req("R-21")]
DOCKERFILE = ROOT / "Dockerfile"
SCRIPTS = ROOT / "scripts"
ZERO_DIGEST = "sha256:" + "0" * 64


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def lock_entries(path: Path) -> dict[str, dict]:
    """name -> {version, hashes} of a pip-compile style lock file."""
    entries: dict[str, dict] = {}
    current = None
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^([A-Za-z0-9_.\-]+)==([^\s;\\]+)", line)
        if match:
            current = match.group(1).lower().replace("_", "-")
            entries[current] = {"version": match.group(2), "hashes": []}
        elif current and "--hash=sha256:" in line:
            entries[current]["hashes"].append(re.search(r"sha256:([0-9a-f]{64})", line).group(1))
    return entries


# ---------------------------------------------------------------- the locks
@pytest.mark.parametrize("name", ["requirements.lock", "requirements-ci.lock"])
def test_every_locked_package_is_pinned_exactly_with_hashes(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    entries = lock_entries(ROOT / name)
    assert len(entries) >= 10 and all(e["hashes"] for e in entries.values()), [k for k, e in entries.items() if not e["hashes"]]
    assert not re.search(r"(?m)^\s*(-e|git\+|https?://|--index-url|--extra-index-url|--find-links)", text), "a lock must not pull from an unnamed source"


def test_the_runtime_lock_has_exactly_the_libraries_of_the_reference_run():
    libraries = json.loads((ROOT / "reports" / "reload_reference.json").read_text(encoding="utf-8"))["meta"]["libraries"]
    entries = lock_entries(ROOT / "requirements.lock")
    for name in ("numpy", "scipy", "scikit-learn", "joblib"):
        assert entries[name]["version"] == libraries[name], name
    assert "pandas" not in entries and "matplotlib" not in entries, "the serving image must stay lean"


def test_the_ci_lock_contains_the_runtime_lock_at_the_same_versions():
    runtime, ci = lock_entries(ROOT / "requirements.lock"), lock_entries(ROOT / "requirements-ci.lock")
    assert all(ci.get(name, {}).get("version") == entry["version"] for name, entry in runtime.items() if not name.startswith("colorama"))


# ---------------------------------------------------------------- the Dockerfile
def test_the_base_image_is_pinned_to_a_real_digest():
    digests = re.findall(r"(?im)^FROM\s+\S+@(sha256:[0-9a-f]{64})", DOCKERFILE.read_text())
    assert len(digests) == 2 and ZERO_DIGEST not in digests, "run `python scripts/pin_base_image.py` to write the real digest of the base image"
    assert len(set(digests)) == 1, "both stages must use the same base image"


def test_dependencies_are_installed_only_from_the_hash_locked_file():
    text = DOCKERFILE.read_text()
    installs = re.findall(r"pip install[^\n]*", text.replace("\\\n", " "))
    assert installs and all("--require-hashes" in i and "requirements.lock" in i and "--no-deps" in i for i in installs), installs
    assert "latest" not in text.lower().replace("lastest", "") and not re.search(r"(?im)^#\s*syntax=", text), "no moving tag and no unpinned build frontend"


def test_the_model_hash_is_verified_at_build_and_at_start():
    text = DOCKERFILE.read_text()
    assert re.search(r"RUN\s+python\s+scripts/verify_model\.py\s+--model-dir\s+\S+\s+--expected\s+\"\$\{MODEL_ARTIFACT_SHA256\}\"", text)
    assert "TWEETCLF_EXPECTED_SHA256=${MODEL_ARTIFACT_SHA256}" in text
    assert re.search(r"(?m)^ARG\s+MODEL_ARTIFACT_SHA256\s*$", text), "the build argument has no default: the build stops without it"


def test_the_image_copies_only_what_it_serves():
    copies = re.findall(r"(?m)^COPY\s+(?:--\S+\s+)*(.+?)\s+\S+$", DOCKERFILE.read_text())
    sources = {part for c in copies for part in c.split()}
    assert sources <= {"requirements.lock", "src", "gunicorn.conf.py", "models/serving", "reports/results.json", "scripts/verify_model.py", "scripts/healthcheck.py", "/opt/venv"}, sources


def test_dockerignore_keeps_history_secrets_notebooks_tests_and_reports_out():
    lines = {line.strip() for line in (ROOT / ".dockerignore").read_text().splitlines() if line.strip() and not line.startswith("#")}
    assert {".git", ".env", "*.ipynb", "tests", "data", "reports/*", "!reports/results.json"} <= lines and any(line.startswith(".venv") for line in lines)


def test_compose_runs_the_image_with_the_limits_that_the_container_checks_verify():
    service = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]["tweetclf"]
    assert service["read_only"] is True and service["cap_drop"] == ["ALL"] and "no-new-privileges:true" in service["security_opt"]
    assert service["mem_limit"] == "512m" and float(service["cpus"]) == 1.0 and service["pids_limit"] == 128 and service["init"] is True
    assert all(p.startswith("127.0.0.1:") for p in service["ports"]), "the published port is bound to this machine only"
    assert "MODEL_ARTIFACT_SHA256" in service["build"]["args"]


def test_the_gunicorn_control_socket_is_off_so_that_a_read_only_container_logs_no_error():
    assert "control_socket_disable = True" in (ROOT / "gunicorn.conf.py").read_text()


# ---------------------------------------------------------------- verify_model.py, healthcheck.py, pin_base_image.py
@pytest.fixture(scope="module")
def serving_sha() -> str:
    return json.loads((ROOT / "models" / "serving" / "metadata.json").read_text())["artifact_sha256"]


def run_script(name: str, *args: str, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPTS / name), *args], capture_output=True, text=True, timeout=60, env=env)


def test_verify_model_accepts_only_the_pinned_file(serving_sha, tmp_path):
    ok = run_script("verify_model.py", "--model-dir", str(ROOT / "models" / "serving"), "--expected", serving_sha)
    assert ok.returncode == 0 and "ok" in ok.stdout
    copy = tmp_path / "serving"
    shutil.copytree(ROOT / "models" / "serving", copy, copy_function=shutil.copyfile)  # content only: the serving files are read-only, the copy must be writable
    for args, why in ((["--expected", "0" * 64], "another pinned hash"), ([], "no pinned hash"), (["--expected", "not-a-hash"], "a malformed hash")):
        bad = run_script("verify_model.py", "--model-dir", str(copy), *args)
        assert bad.returncode == 1 and "verify_model:" in bad.stderr, why
    artifact = next(copy.glob("*.joblib"))
    data = bytearray(artifact.read_bytes())
    data[len(data) // 2] ^= 0xFF
    artifact.write_bytes(bytes(data))
    damaged = run_script("verify_model.py", "--model-dir", str(copy), "--expected", serving_sha)
    assert damaged.returncode == 1 and "does not match its metadata" in damaged.stderr


def test_verify_model_refuses_missing_metadata_and_missing_file(serving_sha, tmp_path):
    assert run_script("verify_model.py", "--model-dir", str(tmp_path), "--expected", serving_sha).returncode == 1
    shutil.copytree(ROOT / "models" / "serving", tmp_path / "m", copy_function=shutil.copyfile)
    next((tmp_path / "m").glob("*.joblib")).unlink()
    assert "is missing" in run_script("verify_model.py", "--model-dir", str(tmp_path / "m"), "--expected", serving_sha).stderr


def test_healthcheck_is_healthy_against_the_live_service_and_unhealthy_without_one(live_server):
    import os

    port = live_server.base_url.rsplit(":", 1)[1]
    assert run_script("healthcheck.py", env={**os.environ, "PORT": port}).returncode == 0
    dead = run_script("healthcheck.py", env={**os.environ, "PORT": "9"})
    assert dead.returncode == 1 and "healthcheck:" in dead.stderr


def test_pin_base_image_writes_both_from_lines_and_refuses_a_bad_digest():
    pin = load_script("pin_base_image")
    text = DOCKERFILE.read_text()
    digest = "sha256:" + "ab" * 32
    pinned = pin.pin(text, digest)
    assert pinned.count(f"python:3.13-slim@{digest} AS") == 2 and pinned.replace(digest, ZERO_DIGEST) != "" and len(pinned.splitlines()) == len(text.splitlines())
    for bad in (ZERO_DIGEST, "sha256:abc", "latest"):
        with pytest.raises(ValueError):
            pin.pin(text, bad)
    with pytest.raises(ValueError):
        pin.pin("FROM python:3.13-slim AS only\n", digest)


def test_the_container_check_recognises_secrets_and_forbidden_files():
    cv = load_script("container_verify")
    secrets = [
        "AK" + "IAABCDEFGHIJKLMNOP",
        "gh" + "p_" + "a" * 36,
        "-----BEGIN " + "RSA PRIVATE KEY-----",
        "api_" + "key = '" + "abcdefghijkl" + "123456'",
        "PASS" + "WORD=hunter2hunter2hunter2",
    ]  # assembled here so that the repository scan does not flag this file
    assert all(any(re.search(p, s) for p in cv.SECRET_PATTERNS) for s in secrets)
    assert not any(re.search(p, "MODEL_ARTIFACT_SHA256=6c3566bb793411575fb587d470c979693e17197b323f7f1ad7a7fd74340359a5 gunicorn workers=2") for p in cv.SECRET_PATTERNS)
    for name in (".git/config", "app/.env", "app/tests/test_api.py", "app/data/x.csv", "app/reports/reload_reference.json", "app/nb.ipynb"):
        assert any(re.search(p, name) for p in cv.FORBIDDEN_IN_IMAGE), name
    for name in ("app/reports/results.json", "app/src/tweetclf/app/routes.py", "app/models/serving/metadata.json"):
        assert not any(re.search(p, name) for p in cv.FORBIDDEN_IN_IMAGE), name


# ---------------------------------------------------------------- the CI workflow
@pytest.fixture(scope="module")
def workflow() -> dict:
    return yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())


@pytest.mark.req("R-24")
def test_every_action_is_pinned_to_a_commit_and_the_default_token_is_read_only(workflow):
    text = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    uses = re.findall(r"(?m)^\s*-?\s*uses:\s*(\S+)(.*)$", text)
    assert uses and all(re.fullmatch(r"[\w.\-]+/[\w.\-]+@[0-9a-f]{40}", ref) and re.search(r"#\s*v\d", rest) for ref, rest in uses), uses
    assert workflow["permissions"] == {"contents": "read"} and "pull_request_target" not in text
    assert all("permissions" not in job for job in workflow["jobs"].values()), "no job widens the token"


@pytest.mark.req("R-24")
def test_the_workflow_has_the_required_jobs_and_runs_the_long_notebook_only_on_request(workflow):
    jobs = workflow["jobs"]
    assert {"lint", "security", "test", "notebook", "reload", "docker", "consistency"} <= set(jobs)
    assert jobs["notebook"]["if"] == "github.event_name == 'workflow_dispatch'", "notebook 2 takes hours: only on a manual run"
    triggers = workflow.get(True, workflow.get("on"))
    assert "workflow_dispatch" in triggers and "full" in triggers["workflow_dispatch"]["inputs"]["notebook_mode"]["options"], "a manual full run exists"
    text = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    assert "GPU" in text and "DEPLOY_HOOK_URL" not in text, "deployment is Streamlit Community Cloud (12.9), not a hook from CI"


@pytest.mark.req("R-24")
def test_the_workflow_commands_are_the_ones_used_locally(workflow):
    text = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    for command in (
        "ruff check src scripts tests",
        "black --check src scripts tests",
        "mypy",
        "lint-imports",
        "bandit -q -r src -ll",
        "pip-audit --require-hashes --disable-pip -r requirements.lock",
        "--cov-fail-under=90",
        "scripts/reload_check.py",
        "scripts/reproduce.py",
        "scripts/container_verify.py --build --require-all",
    ):
        assert command in text, command
    assert text.count("--require-hashes") >= 5, "every install in CI is hash-checked"
