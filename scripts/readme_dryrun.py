"""README dry run (AC-15): clone origin/main into a new folder, create a new virtual environment, and run only the
commands the README gives (Quick start, the API without Docker, Tests and checks). Writes reports/readme_dryrun.json.

    python scripts/readme_dryrun.py              # runs make docker-verify too when Docker is running
    python scripts/readme_dryrun.py --no-docker  # records docker-verify as skipped
    python scripts/readme_dryrun.py --keep       # keeps the temporary clone for inspection
"""

import argparse
import csv
import hashlib
import io
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "readme_dryrun.json"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def port_free(port):
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def wait_http(url, timeout=120, expect=None):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                body = r.read().decode("utf-8", "replace")
                if r.status == 200 and (expect is None or expect in body):
                    return body
        except Exception:
            pass
        time.sleep(1)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-docker", action="store_true")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()

    def git(*a, cwd=ROOT):
        return subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()

    url, local_head = git("remote", "get-url", "origin"), git("rev-parse", "HEAD")
    remote_head = git("ls-remote", "origin", "refs/heads/main").split()[0]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    tmp = Path(tempfile.mkdtemp(prefix="readme-dryrun-"))
    repo = tmp / "repo"
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME")}
    results, background = [], []

    def record(name, command, status, seconds, detail):
        results.append({"step": name, "command": command, "status": status, "seconds": round(seconds, 1), "detail": str(detail)[-1500:]})
        print(f"[{status:7}] {name} ({seconds:.0f} s)", flush=True)

    def step(name, command, run, from_readme=True):
        t0 = time.time()
        if from_readme and command not in readme:
            record(name, command, "failed", 0, "this command is not in the README word for word")
            return False
        try:
            ok, detail = run()
        except Exception as e:
            ok, detail = False, f"{type(e).__name__}: {e}"
        record(name, command, "passed" if ok else "failed", time.time() - t0, detail)
        return ok

    def sh(cmd, timeout=1800):
        r = subprocess.run(["bash", "-c", cmd], cwd=repo, env=env, capture_output=True, text=True, timeout=timeout)
        return r.returncode == 0, r.stdout + r.stderr

    def start(cmd, extra_env=None):
        p = subprocess.Popen(["bash", "-c", cmd], cwd=repo, env={**env, **(extra_env or {})}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
        background.append(p)
        return p

    def stop(p):
        try:
            os.killpg(p.pid, signal.SIGTERM)
            out, _ = p.communicate(timeout=30)
            return p.returncode, out
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            out, _ = p.communicate()
            return "killed", out

    try:
        # 0. a fresh clone of what GitHub holds, equal to the local commit, with the same README
        step(
            "fresh clone of origin/main equals the local commit",
            f"git clone {url}",
            lambda: (
                subprocess.run(["git", "clone", "--quiet", url, str(repo)], capture_output=True, text=True).returncode == 0 and git("rev-parse", "HEAD", cwd=repo) == remote_head == local_head,
                f"clone {git('rev-parse', 'HEAD', cwd=repo)[:7]}, origin/main {remote_head[:7]}, local {local_head[:7]}",
            ),
            from_readme=False,
        )
        step("the README in the clone equals the local README", "sha256 README.md", lambda: (sha256(repo / "README.md") == sha256(ROOT / "README.md"), sha256(ROOT / "README.md")[:12]), from_readme=False)

        # 1. Quick start: the app
        venv_line = "python3.13 -m venv .venv && source .venv/bin/activate"
        if step("create and activate the virtual environment", venv_line, lambda: sh("python3.13 -m venv .venv", 300)):
            env["VIRTUAL_ENV"] = str(repo / ".venv")
            env["PATH"] = str(repo / ".venv" / "bin") + os.pathsep + env["PATH"]
        step("install the app requirements", "pip install --require-hashes -r requirements.txt", lambda: sh("pip install --require-hashes -r requirements.txt", 1800))

        def run_streamlit():
            if not port_free(8501):
                return False, "port 8501 is in use: close the running Streamlit app and run again"
            p = start("streamlit run streamlit_app.py", {"STREAMLIT_SERVER_HEADLESS": "true", "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false"})
            body = wait_http("http://127.0.0.1:8501/_stcore/health", 120, "ok")
            rc, out = stop(p)
            return body is not None and "Traceback" not in out, f"health {'ok' if body else 'not reached'}; output: {out[-600:]}"

        step("streamlit run starts the app and it reports healthy", "streamlit run streamlit_app.py", run_streamlit)
        app_test = "from streamlit.testing.v1 import AppTest\n" "at = AppTest.from_file('streamlit_app.py', default_timeout=180).run()\n" "assert not at.exception, [e.value for e in at.exception]\n" "print('app script ran without an exception')"
        step("the app script runs once headlessly without an exception", "AppTest.from_file('streamlit_app.py').run()", lambda: sh(f'python -c "{app_test}"', 600), from_readme=False)

        # 2. The API without Docker, with the README's own commands
        step("install the service requirements", "pip install --require-hashes -r requirements.lock", lambda: sh("pip install --require-hashes -r requirements.lock", 1800))
        export_line = re.search(r"^export MODEL_ARTIFACT_SHA256=.*$", readme, re.M).group(0)
        gun_line = re.search(r"PYTHONPATH=src [^`]*?gunicorn -c gunicorn\.conf\.py tweetclf\.app\.wsgi:app", readme).group(0)
        meta = json.loads((repo / "models" / "serving" / "metadata.json").read_text(encoding="utf-8"))
        gun = {}

        def run_gunicorn():
            if not port_free(8000):
                return False, "port 8000 is in use: stop whatever serves on it and run again"
            gun["p"] = start(export_line + "\nexec env " + gun_line)
            body = wait_http("http://127.0.0.1:8000/health", 120)
            if body is None:
                rc, out = stop(gun["p"])
                return False, f"the service did not answer on http://127.0.0.1:8000/health within 120 s (exit {rc}); output: {out[-1200:]}"
            return True, body

        if step("start the service with gunicorn (README, without Docker)", gun_line, run_gunicorn):
            curl = {
                k: re.search(p, readme, re.M).group(0)
                for k, p in {
                    "health": r"^curl -s http://127\.0\.0\.1:8000/health$",
                    "version": r"^curl -s http://127\.0\.0\.1:8000/version$",
                    "predict": r"^curl -s -X POST http://127\.0\.0\.1:8000/predict -H .*$",
                    "batch": r"^curl -s -X POST http://127\.0\.0\.1:8000/predict_batch -F 'file=@tweets\.csv' -o predictions\.csv",
                }.items()
            }

            def check_health():
                ok, out = sh(curl["health"], 60)
                h = json.loads(out)
                return ok and h.get("model_sha256") == meta["model_sha256"], out[:300]

            step("GET /health reports the locked model", curl["health"], check_health)
            step("GET /version answers", curl["version"], lambda: (lambda r: (r[0] and r[1].strip().startswith("{"), r[1][:300]))(sh(curl["version"], 60)))

            def check_predict():
                ok, out = sh(curl["predict"], 60)
                r = json.loads(out)
                return ok and r.get("label") in (0, 1) and 0.0 <= float(r.get("probability")) <= 1.0, out[:300]

            step("POST /predict answers the README example", curl["predict"], check_predict)

            def check_batch():
                golden = json.loads((repo / "tests" / "data" / "golden.json").read_text(encoding="utf-8"))["tweets"]
                with open(repo / "tweets.csv", "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(["id", "text"])
                    w.writerows([(t["id"], t["text"]) for t in golden])
                ok, out = sh(curl["batch"], 120)
                rows = list(csv.DictReader(io.StringIO((repo / "predictions.csv").read_text(encoding="utf-8-sig"))))
                diffs = [abs(float(r["probability"]) - t["probability"]) for r, t in zip(rows, golden)]
                labels_differ = sum(int(r["label"]) != t["label"] for r, t in zip(rows, golden))
                return (ok and len(rows) == len(golden) == 50 and labels_differ == 0 and max(diffs) <= 1e-9, f"{len(rows)} rows, {labels_differ} labels differ, largest probability difference {max(diffs):.1e}")

            step("POST /predict_batch on the 50 golden tweets matches tests/data/golden.json", curl["batch"], check_batch)
            step("the service stops cleanly on SIGTERM", "SIGTERM", lambda: (lambda r: (r[0] == 0, f"exit code {r[0]}"))(stop(gun["p"])), from_readme=False)

        # 3. Tests and checks
        step("install the CI requirements", "pip install --require-hashes --no-deps -r requirements-ci.lock", lambda: sh("pip install --require-hashes --no-deps -r requirements-ci.lock", 1800))
        step(
            "install the browser for the UI tests",
            "python -m playwright install chromium",
            lambda: sh("python -m playwright install chromium", 1800),
        )
        for target, timeout in (("test", 3000), ("lint", 900), ("security", 900), ("reload-check", 900)):
            step(f"make {target}", f"make {target}", lambda t=target, s=timeout: sh(f"make {t}", s))
        docker_up = shutil.which("docker") and subprocess.run(["docker", "info"], capture_output=True).returncode == 0
        if docker_up and not args.no_docker:
            step("make docker-verify", "make docker-verify", lambda: sh("make docker-verify", 3600))
        else:
            record("make docker-verify", "make docker-verify", "skipped", 0, "Docker is not running" if not docker_up else "--no-docker was given")
    finally:
        for p in background:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except Exception:
                    pass
        if not args.keep:
            shutil.rmtree(tmp, ignore_errors=True)

    ran = [r for r in results if r["status"] != "skipped"]
    report = {
        "passed": all(r["status"] == "passed" for r in ran) and len(ran) >= 15,
        "commit": local_head,
        "origin_main": remote_head,
        "readme_sha256": sha256(ROOT / "README.md"),
        "python": sys.version.split()[0],
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "steps": len(ran),
        "steps_passed": sum(r["status"] == "passed" for r in ran),
        "skipped": [r["step"] for r in results if r["status"] == "skipped"],
        "failures": [f"{r['step']}: {r['detail'][-200:]}" for r in ran if r["status"] != "passed"],
        "results": results,
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nREADME dry run {'PASSED' if report['passed'] else 'FAILED'}: {report['steps_passed']} of {report['steps']} steps; skipped: {report['skipped'] or 'none'}; report: {REPORT.relative_to(ROOT)}")
    if not args.keep:
        print("(the temporary clone was removed; use --keep to inspect it)")
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
