"""Reload verification: a fresh interpreter loads the serving model and reproduces the reference predictions of 11.11.

    python scripts/reload_check.py --python .venv-lean/bin/python                  # a new process, in the lean environment
    python scripts/reload_check.py --mode http --start-server                      # the same rows through the HTTP API
    python scripts/reload_check.py --mode http --url http://127.0.0.1:8000         # a service that is already running (container, live)

Process mode starts the child with ``python -I`` (isolated: no PYTHONPATH, no user site, no PYTHON* variables), in a new
empty working folder, with a thread count that is not the parent's and a hash seed that is not the parent's (``-I``
makes Python ignore PYTHONHASHSEED and pick a random one, which is recorded and required to differ from the parent's).

Pass: the model hash equals the pinned one; no library-version warning and the library versions equal those of the
reference run; every label equals the reference label; every probability is bitwise equal (or within --tolerance when
the numerical environment is declared different). The script stands alone (standard library plus tweetclf) so that it
can also run inside the container.  Exit code 0 means pass.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_MODULES = ("pandas", "matplotlib", "seaborn", "flask")
THREADS_IN_CHILD = "3"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def compare(reference_rows: list[dict], probabilities: list[float], tolerance: float) -> dict:
    """Labels, bitwise equality and the largest difference of core scores against the reference rows."""
    threshold = None
    bitwise = labels_equal = 0
    worst = 0.0
    bad_rows: list[int] = []
    for i, (row, p) in enumerate(zip(reference_rows, probabilities)):
        threshold = row["_threshold"]
        same_hex = float(p).hex() == row["probability_hex"]
        diff = abs(float(p) - float(row["probability"]))
        ok_label = int(float(p) >= threshold) == int(row["label"])
        bitwise += same_hex
        labels_equal += ok_label
        worst = max(worst, diff)
        if not ok_label or not (same_hex or diff <= tolerance):
            bad_rows.append(i)
    return {"rows": len(reference_rows), "labels_equal": labels_equal, "bitwise_equal": bitwise, "largest_difference": worst, "tolerance": tolerance, "bad_rows": bad_rows[:10]}


# --------------------------------------------------------------------------------------------- the child (runs in the fresh process)
def child_main(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    src = ROOT / "src"
    if (src / "tweetclf").is_dir():
        sys.path.insert(0, str(src))  # isolated mode ignores PYTHONPATH, so the source tree is added here when the package is not installed
    import importlib.metadata as md

    reference = json.loads(Path(args.reference).read_text(encoding="utf-8"))
    meta, rows = reference["meta"], reference["rows"]
    for row in rows:
        row["_threshold"] = meta["threshold"]
    from tweetclf.inference import Predictor
    from tweetclf.preprocessing import prepare_text

    out: dict = {"failures": [], "warnings": []}

    def fail(text: str) -> None:
        out["failures"].append(text)

    model_dir = Path(args.model_dir)
    file_hash = sha256_file(next(model_dir.glob("*.joblib")))
    predictor = Predictor.load(model_dir, expected_sha256=json.loads((model_dir / "metadata.json").read_text())["artifact_sha256"])  # refuses a file whose bytes do not match its metadata
    if predictor.model_sha256 != meta["model_sha256"]:
        fail(f"the model identity {predictor.model_sha256[:12]} is not the reference identity {meta['model_sha256'][:12]}")
    libraries = {"python": ".".join(map(str, sys.version_info[:3])), **{name: md.version(name) for name in ("numpy", "scipy", "scikit-learn", "joblib")}}
    reference_libraries = meta["libraries"]
    minor = lambda name, version: ".".join(str(version).split(".")[:2]) if name == "python" else version  # Python is compared on major.minor, as the model loader does; the libraries exactly
    differing = {k: (libraries.get(k), v) for k, v in reference_libraries.items() if minor(k, libraries.get(k)) != minor(k, v)}
    if differing:
        (out["warnings"] if args.allow_different_environment else out["failures"]).append(f"library versions differ from the reference run: {differing}")
    if predictor.load_warnings:
        fail(f"the loader raised version warnings: {list(predictor.load_warnings)}")

    tests = [r for r in rows if r["set"] == "test set"]
    fixtures = [r for r in rows if r["set"] != "test set"]
    scored = {}
    for name, part in (("test set", tests), ("fixtures", fixtures)):
        probabilities = predictor.score_model_input([r["text"] for r in part]).tolist()
        scored[name] = compare(part, probabilities, args.tolerance)
        if scored[name]["labels_equal"] != len(part):
            fail(f"{name}: {len(part) - scored[name]['labels_equal']} labels differ from the reference")
        if scored[name]["bad_rows"]:
            fail(f"{name}: {len(scored[name]['bad_rows'])} or more rows differ from the reference beyond the tolerance {args.tolerance}")
    out["scored"] = scored
    # the full policy path (repair, validation, scoring): rejected rows are exactly the blank ones; unchanged rows are bitwise equal; changed rows keep their label
    policy = predictor.predict([r["text"] for r in rows], on_invalid="mark")
    summary = {"rejected": 0, "unchanged": 0, "unchanged_bitwise_equal": 0, "repaired": 0, "repaired_label_equal": 0}
    for row, p in zip(rows, policy):
        if p.status == "rejected":
            summary["rejected"] += 1
            if row["text"].strip():
                fail(f"a row with text was rejected: id {row['id']}")
            continue
        if prepare_text(row["text"]) == row["text"]:
            summary["unchanged"] += 1
            summary["unchanged_bitwise_equal"] += float(p.probability).hex() == row["probability_hex"] or abs(p.probability - row["probability"]) <= args.tolerance
        else:
            summary["repaired"] += 1
            summary["repaired_label_equal"] += int(p.label) == int(row["label"])
    if summary["unchanged"] != summary["unchanged_bitwise_equal"] or summary["repaired"] != summary["repaired_label_equal"]:
        fail(f"policy path differs from the reference: {summary}")
    out["policy_path"] = summary
    loaded = [m for m in FORBIDDEN_MODULES if m in sys.modules]
    if loaded:
        fail(f"modules that do not belong to the lean runtime were imported: {loaded}")
    try:
        from threadpoolctl import threadpool_info

        out["thread_pools"] = [{"api": p["internal_api"], "threads": p["num_threads"]} for p in threadpool_info()]
    except Exception:
        out["thread_pools"] = []
    out.update(
        {
            "model_sha256": predictor.model_sha256,
            "artifact_sha256_of_file": file_hash,
            "libraries": libraries,
            "python_flags": {"isolated": sys.flags.isolated, "hash_randomization": sys.flags.hash_randomization},
            "hash_probe": hash("tweetclf-probe"),
            "working_folder": os.getcwd(),
            "executable": sys.executable,
            "seconds": round(time.perf_counter() - started, 2),
        }
    )
    print(json.dumps(out))
    return 0


# --------------------------------------------------------------------------------------------- process mode
def run_process_mode(args: argparse.Namespace) -> dict:
    python = os.path.abspath(args.python) if args.python and os.sep in args.python else (args.python or sys.executable)  # not resolved: a venv interpreter is a link and must stay one
    with tempfile.TemporaryDirectory(prefix="reload-check-") as folder:
        env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON") and not k.endswith("_NUM_THREADS")}
        env.update({n: THREADS_IN_CHILD for n in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")})
        cmd = [python, "-I", str(Path(__file__).resolve()), "--child", "--model-dir", str(Path(args.model_dir).resolve()), "--reference", str(Path(args.reference).resolve()), "--tolerance", str(args.tolerance)]
        if args.allow_different_environment:
            cmd.append("--allow-different-environment")
        done = subprocess.run(cmd, cwd=folder, env=env, capture_output=True, text=True, timeout=600)
    report: dict = {"mode": "process", "command": "python -I scripts/reload_check.py --child ...", "returncode": done.returncode, "parent_hash_probe": hash("tweetclf-probe")}
    try:
        report.update(json.loads(done.stdout.strip().splitlines()[-1]))
    except Exception:
        report.update({"failures": [f"the child process did not return a result: {done.stderr[-600:] or done.stdout[-600:]}"], "warnings": []})
        return report
    if report.get("hash_probe") == report["parent_hash_probe"]:
        report["failures"].append("the child process used the same hash seed as the parent")
    if report.get("python_flags", {}).get("isolated") != 1:
        report["failures"].append("the child did not run in isolated mode")
    if os.path.realpath(report.get("working_folder", "")) == os.path.realpath(os.getcwd()):
        report["failures"].append("the child ran in the parent's working folder")
    pools = report.get("thread_pools") or []
    if pools and any(p["threads"] > int(THREADS_IN_CHILD) for p in pools):
        report["warnings"].append(f"a numerical library used more threads than the {THREADS_IN_CHILD} requested: {pools}")
    if done.returncode != 0:
        report["failures"].append(f"the child exited with code {done.returncode}: {done.stderr[-400:]}")
    return report


# --------------------------------------------------------------------------------------------- http mode
def multipart_csv(text: str) -> tuple[bytes, str]:
    boundary = "----reload" + uuid.uuid4().hex
    body = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="reference.csv"\r\nContent-Type: text/csv\r\n\r\n').encode() + text.encode("utf-8") + f"\r\n--{boundary}--\r\n".encode()
    return body, f"multipart/form-data; boundary={boundary}"


def get_json(url: str):
    with urllib.request.urlopen(url, timeout=30) as response:
        return json.loads(response.read())


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def run_http_mode(args: argparse.Namespace) -> dict:
    reference = json.loads(Path(args.reference).read_text(encoding="utf-8"))
    meta, rows = reference["meta"], reference["rows"]
    server = None
    url = args.url
    report: dict = {"mode": "http", "failures": [], "warnings": []}
    try:
        if args.start_server:
            port = free_port()
            log = tempfile.NamedTemporaryFile(prefix="reload-http-", suffix=".log", delete=False)
            env = {
                **os.environ,
                "PORT": str(port),
                "WEB_CONCURRENCY": "1",
                "TWEETCLF_RATE_LIMIT": "off",
                "TWEETCLF_BATCH_RATE_LIMIT": "off",
                "PYTHONPATH": str(ROOT / "src"),
                "TWEETCLF_MODEL_DIR": str(Path(args.model_dir).resolve()),
                "TWEETCLF_RESULTS_PATH": str(ROOT / "reports" / "results.json"),
            }
            server = subprocess.Popen([args.python or sys.executable, "-m", "gunicorn", "-c", str(ROOT / "gunicorn.conf.py"), "--bind", f"127.0.0.1:{port}", "tweetclf.app.wsgi:app"], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            url = f"http://127.0.0.1:{port}"
            for _ in range(150):
                try:
                    get_json(url + "/health")
                    break
                except Exception:
                    time.sleep(0.3)
        if not url:
            raise SystemExit("--mode http needs --url or --start-server")
        url = url.rstrip("/")
        report["url"] = url
        health = get_json(url + "/health")
        report["health"] = {k: health.get(k) for k in ("status", "model_sha256", "model_version", "model_matches_results")}
        if health.get("model_sha256") != meta["model_sha256"] or health.get("status") != "ok" or health.get("model_matches_results") is not True:
            report["failures"].append(f"/health does not report the reference model: {report['health']}")
        buffer = io.StringIO(newline="")
        csv.writer(buffer).writerows([["text"], *[[r["text"]] for r in rows]])
        body, content_type = multipart_csv(buffer.getvalue())
        request = urllib.request.Request(url + "/predict_batch", data=body, headers={"Content-Type": content_type})
        with urllib.request.urlopen(request, timeout=300) as response:
            answer = list(csv.DictReader(io.StringIO(response.read().decode("utf-8-sig"), newline="")))
        if len(answer) != len(rows):
            report["failures"].append(f"the service returned {len(answer)} rows for {len(rows)} sent")
            return report
        summary = {"rejected": 0, "unchanged": 0, "unchanged_bitwise_equal": 0, "repaired": 0, "repaired_label_equal": 0}
        sys.path.insert(0, str(ROOT / "src"))
        from tweetclf.preprocessing import prepare_text

        for row, got in zip(rows, answer):
            if got["status"] == "rejected":
                summary["rejected"] += 1
                if row["text"].strip():
                    report["failures"].append(f"a row with text was rejected: id {row['id']}")
                continue
            p = float(got["probability"])
            if prepare_text(row["text"]) == row["text"]:
                summary["unchanged"] += 1
                summary["unchanged_bitwise_equal"] += (p.hex() == row["probability_hex"]) or abs(p - row["probability"]) <= args.tolerance
            else:
                summary["repaired"] += 1
                summary["repaired_label_equal"] += int(got["label"]) == int(row["label"])
        if summary["unchanged"] != summary["unchanged_bitwise_equal"] or summary["repaired"] != summary["repaired_label_equal"]:
            report["failures"].append(f"batch endpoint differs from the reference: {summary}")
        report["batch"] = summary
        single_rows = [r for r in rows if r["text"].strip()][:60]
        single_bad = 0
        for row, batch_row in zip(rows, answer):
            if row not in single_rows:
                continue
            req = urllib.request.Request(url + "/predict", data=json.dumps({"text": row["text"]}).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as response:
                one = json.loads(response.read())
            single_bad += not (one["probability"] == float(batch_row["probability"]) and one["label"] == int(batch_row["label"]))
        report["single_requests"] = {"checked": len(single_rows), "different_from_batch": single_bad}
        if single_bad:
            report["failures"].append(f"{single_bad} single requests differ from the batch answer")
    except Exception as error:  # a service that cannot be reached or answers badly is a failed check, not a crash
        report["failures"].append(f"{type(error).__name__}: {error}")
    finally:
        if server is not None:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("process", "http"), default="process")
    parser.add_argument("--python", help="interpreter of the lean environment (default: this one)")
    parser.add_argument("--model-dir", default=os.environ.get("TWEETCLF_MODEL_DIR", str(ROOT / "models" / "serving")))
    parser.add_argument("--reference", default=str(ROOT / "reports" / "reload_reference.json"))
    parser.add_argument("--report", default=None, help="where to write the JSON report")
    parser.add_argument("--tolerance", type=float, default=0.0, help="0 = bitwise; 1e-9 when the numerical environment is declared different")
    parser.add_argument("--allow-different-environment", action="store_true", help="library versions that differ from the reference run are a warning, not a failure")
    parser.add_argument("--url", default=None)
    parser.add_argument("--start-server", action="store_true")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--print-pins", action="store_true", help="print the library pins of the reference run (for the lean environment) and stop")
    args = parser.parse_args()
    if args.print_pins:
        libraries = json.loads(Path(args.reference).read_text(encoding="utf-8"))["meta"]["libraries"]
        print("\n".join(f"{name}=={version}" for name, version in libraries.items() if name != "python"))
        return 0
    if args.child:
        return child_main(args)
    report = run_process_mode(args) if args.mode == "process" else run_http_mode(args)
    report["passed"] = not report["failures"]
    report["tolerance"] = args.tolerance
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(text, encoding="utf-8")
    print(json.dumps({k: report.get(k) for k in ("mode", "passed", "failures", "warnings")}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
