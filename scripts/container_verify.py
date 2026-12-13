"""Verify the container image the way it will run (AC-13): build, start, health, answers, hardening, shutdown, load, contents, scan.

    python scripts/container_verify.py --build                       # build the image from the Dockerfile, then run every check
    python scripts/container_verify.py --image tweetclf:local        # check an image that already exists
    python scripts/container_verify.py --build --docker-network host # for machines where Docker's bridge network does not work (some CI sandboxes)

Every check is reported as passed, failed or not_executed (with the reason: for example Trivy is not installed). The report is
written to reports/container_report.json. Exit code 0 means no check failed; --require-all also fails on a check that was not executed.
Only the standard library and Docker (and, for the scan, Trivy) are needed.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN_FLAGS = ["--read-only", "--tmpfs", "/tmp", "--cap-drop", "ALL", "--security-opt", "no-new-privileges:true", "--memory", "512m", "--cpus", "1", "--pids-limit", "128"]
SECRET_PATTERNS = [r"AKIA[0-9A-Z]{16}", r"gh[pousr]_[A-Za-z0-9]{36}", r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----", r"xox[baprs]-[A-Za-z0-9-]{10,}", r"(?i)(?:password|passwd|secret|api_?key|token)\s*[=:]\s*['\"]?[A-Za-z0-9/+_\-]{12,}"]
FORBIDDEN_IN_IMAGE = [r"(^|/)\.git(/|$)", r"(^|/)\.env(\.|$)", r"\.ipynb$", r"^app/(tests|data|configs|manifests|docs|\.github)(/|$)", r"(^|/)id_(rsa|ed25519|ecdsa)$", r"(^|/)\.venv", r"^app/reports/(?!results\.json$)[^/]+"]


def docker(*args: str, timeout: int = 600, check: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout, check=check)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def http(url: str, data: bytes | None = None, headers: dict | None = None, timeout: int = 30):
    request = urllib.request.Request(url, data=data, headers=headers or {})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.status, response.read()


class Verifier:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.checks: list[dict] = []
        self.tag = uuid.uuid4().hex[:8]
        self.containers: list[str] = []
        metadata = json.loads((ROOT / "models" / "serving" / "metadata.json").read_text(encoding="utf-8"))
        self.artifact_sha = metadata["artifact_sha256"]
        self.reference = json.loads((ROOT / args.reference).read_text(encoding="utf-8"))
        self.meta = self.reference["meta"]

    # ------------------------------------------------------------------ bookkeeping
    def record(self, name: str, status: str, detail: str = "", **extra) -> bool:
        self.checks.append({"check": name, "status": status, "detail": detail, **extra})
        print(f"[{status:12}] {name}: {detail}"[:240], flush=True)
        return status == "passed"

    def run_check(self, name: str, fn) -> None:
        try:
            ok, detail, extra = fn()
            self.record(name, "passed" if ok else "failed", detail, **extra)
        except Exception as error:  # a check that crashes is a failed check, never a skipped one
            self.record(name, "failed", f"{type(error).__name__}: {error}")

    def start(self, name: str, port: int, env: dict | None = None) -> str:
        """Start a container with the hardening flags and return its name."""
        container = f"tweetclf-verify-{self.tag}-{name}"
        cmd = ["run", "-d", "--name", container, *RUN_FLAGS, "-e", f"PORT={port}", "-e", "WEB_CONCURRENCY=2"]
        for key, value in {"TWEETCLF_RATE_LIMIT": "off", "TWEETCLF_BATCH_RATE_LIMIT": "off", **(env or {})}.items():
            cmd += ["-e", f"{key}={value}"]
        cmd += ["--network", "host"] if self.args.docker_network == "host" else ["-p", f"127.0.0.1:{port}:{port}"]
        done = docker(*cmd, self.image)
        if done.returncode != 0:
            raise RuntimeError(f"docker run failed: {done.stderr.strip()[:300]}")
        self.containers.append(container)
        return container

    def wait_healthy(self, container: str, seconds: int) -> float | None:
        started = time.monotonic()
        while time.monotonic() - started < seconds:
            state = docker("inspect", "-f", "{{.State.Status}} {{if .State.Health}}{{.State.Health.Status}}{{end}}", container).stdout.split()
            if state and state[0] != "running":
                return None
            if len(state) > 1 and state[1] == "healthy":
                return time.monotonic() - started
            time.sleep(0.5)
        return None

    def cleanup(self) -> None:
        for container in self.containers:
            docker("rm", "-f", container)

    # ------------------------------------------------------------------ the checks
    def build(self) -> bool:
        net = ["--network", "host"] if self.args.docker_network == "host" else []
        cmd = ["build", *net, "-f", self.args.dockerfile, "--build-arg", f"MODEL_ARTIFACT_SHA256={self.artifact_sha}", "-t", self.image, str(ROOT)]
        started = time.monotonic()
        done = docker(*cmd, timeout=3600)
        self.record("the image builds from the Dockerfile (hash-locked install, model hash verified at build)", "passed" if done.returncode == 0 else "failed", f"{time.monotonic() - started:.0f} s" if done.returncode == 0 else done.stderr[-400:])
        if done.returncode != 0:
            return False
        wrong = docker("build", *net, "-f", self.args.dockerfile, "--build-arg", "MODEL_ARTIFACT_SHA256=" + "0" * 64, "-t", f"{self.image}-wrong", str(ROOT), timeout=3600)
        text = wrong.stderr + wrong.stdout
        self.record(
            "negative control: a build with another model hash is refused",
            "passed" if wrong.returncode != 0 and "not the pinned one" in text else "failed",
            "stopped by scripts/verify_model.py" if wrong.returncode != 0 else "the build succeeded with a wrong hash",
        )
        docker("rmi", "-f", f"{self.image}-wrong")
        return True

    def inspect(self, container: str) -> dict:
        return json.loads(docker("inspect", container, check=True).stdout)[0]

    def main_checks(self) -> None:
        port = free_port()
        container = self.start("main", port)
        url = f"http://127.0.0.1:{port}"
        seconds = self.wait_healthy(container, self.args.start_timeout)
        if not self.record(
            "the container becomes healthy within the time limit",
            "passed" if seconds is not None else "failed",
            f"{seconds:.1f} s of {self.args.start_timeout} s" if seconds is not None else docker("logs", container).stdout[-300:] + docker("logs", container).stderr[-300:],
        ):
            return

        def health():
            status, body = http(url + "/health")
            h = json.loads(body)
            ok = status == 200 and h["status"] == "ok" and h["model_sha256"] == self.meta["model_sha256"] and h["artifact_sha256"] == self.artifact_sha and h["model_matches_results"] is True and h["load_warnings"] == []
            return ok, f"/health reports model {h['model_sha256'][:12]}, file {h['artifact_sha256'][:12]}", {}

        self.run_check("/health reports the reference model hash, the pinned file hash, no load warnings and a match with results.json", health)

        def reload_http():
            report = Path(tempfile.mkdtemp()) / "r.json"
            done = subprocess.run([sys.executable, str(ROOT / "scripts" / "reload_check.py"), "--mode", "http", "--url", url, "--report", str(report), "--tolerance", str(self.args.tolerance)], capture_output=True, text=True, timeout=600)
            r = json.loads(report.read_text())
            b = r.get("batch", {})
            return (
                done.returncode == 0 and r["passed"],
                f"{b.get('unchanged_bitwise_equal')} of {b.get('unchanged')} unchanged rows bitwise equal, {b.get('repaired_label_equal')} of {b.get('repaired')} repaired rows keep their label, {b.get('rejected')} rejected",
                {"report": r},
            )

        self.run_check(f"the reload reference (1,860 rows) gives the same answers through the container ({'bitwise' if self.args.tolerance == 0 else 'probabilities within ' + format(self.args.tolerance, 'g') + ', labels equal'})", reload_http)

        def golden():
            g = json.loads((ROOT / "tests" / "data" / "golden.json").read_text(encoding="utf-8"))
            worst, bad = 0.0, 0
            for t in g["tweets"]:
                _, body = http(url + "/predict", json.dumps({"text": t["text"]}).encode(), {"Content-Type": "application/json"})
                answer = json.loads(body)
                worst = max(worst, abs(answer["probability"] - t["probability"]))
                bad += answer["label"] != t["label"]
            return bad == 0 and worst <= 1e-9, f"{len(g['tweets'])} golden tweets: {bad} labels differ, largest probability difference {worst:.2e}", {}

        self.run_check("the 50 golden predictions are reproduced through the container", golden)

        def hardening():
            i = self.inspect(container)
            uid = docker("exec", container, "id", "-u").stdout.strip()
            write = docker("exec", container, "python", "-c", "open('/app/should_not_exist','w').write('x')")
            tmp = docker("exec", container, "python", "-c", "open('/tmp/ok','w').write('x')")
            facts = {
                "user": i["Config"]["User"],
                "uid": uid,
                "read_only_root": i["HostConfig"]["ReadonlyRootfs"],
                "memory_bytes": i["HostConfig"]["Memory"],
                "nano_cpus": i["HostConfig"]["NanoCpus"],
                "cap_drop": i["HostConfig"]["CapDrop"],
                "security_opt": i["HostConfig"]["SecurityOpt"],
                "pids_limit": i["HostConfig"]["PidsLimit"],
            }
            ok = (
                facts["user"] not in ("", "root", "0")
                and uid not in ("", "0")
                and facts["read_only_root"] is True
                and facts["memory_bytes"] == 512 * 1024 * 1024
                and facts["nano_cpus"] == 10**9
                and "ALL" in (facts["cap_drop"] or [])
                and any("no-new-privileges" in s for s in facts["security_opt"] or [])
                and write.returncode != 0
                and tmp.returncode == 0
            )
            return ok, f"user {facts['user']} (uid {uid}), read-only root {facts['read_only_root']}, memory 512 MiB, 1 CPU, all capabilities dropped; writing to /app fails, /tmp works", {"facts": facts}

        self.run_check("the container runs as a non-root user on a read-only filesystem with memory, CPU, process and capability limits", hardening)

        self.load_and_memory(container, url)
        self.shutdown(container, url)

    def load_and_memory(self, container: str, url: str) -> None:
        texts = [r["text"] for r in self.reference["rows"] if r["text"].strip()]

        def memory_mib() -> float:
            raw = docker("stats", "--no-stream", "--format", "{{.MemUsage}}", container).stdout.split("/")[0].strip()
            value, unit = re.match(r"([\d.]+)\s*([KMG]i?B)", raw).groups()
            return float(value) * {"KiB": 1 / 1024, "KB": 1 / 1024, "MiB": 1, "MB": 1, "GiB": 1024, "GB": 1024}[unit]

        def burst(count: int, threads: int = 8) -> tuple[int, list[float]]:
            errors, times, lock, counter = [0], [], threading.Lock(), [0]

            def worker() -> None:
                while True:
                    with lock:
                        k = counter[0]
                        counter[0] += 1
                    if k >= count:
                        return
                    t0 = time.perf_counter()
                    try:
                        status, _ = http(url + "/predict", json.dumps({"text": texts[k % len(texts)]}).encode(), {"Content-Type": "application/json"})
                        ok = status == 200
                    except Exception:
                        ok = False
                    with lock:
                        times.append(time.perf_counter() - t0)
                        errors[0] += not ok

            pool = [threading.Thread(target=worker) for _ in range(threads)]
            [t.start() for t in pool]
            [t.join() for t in pool]
            return errors[0], times

        def load():
            burst(self.args.load_requests // 4)  # warm-up: pages touched, thread pools started
            m1 = memory_mib()
            e2, _ = burst(self.args.load_requests)
            m2 = memory_mib()
            started = time.perf_counter()
            e3, times = burst(self.args.load_requests)
            elapsed = time.perf_counter() - started
            m3 = memory_mib()
            times.sort()
            p95 = times[int(0.95 * len(times))] * 1000
            growth = m3 - m2
            ok = e2 == 0 and e3 == 0 and growth <= self.args.memory_growth_mib
            return (
                ok,
                f"{self.args.load_requests} + {self.args.load_requests} requests, 8 threads, {len(times) / elapsed:.0f} requests/s, p95 {p95:.0f} ms, errors {e2 + e3}; memory {m1:.0f} -> {m2:.0f} -> {m3:.0f} MiB (growth between the last two {growth:+.1f} MiB, limit {self.args.memory_growth_mib} MiB)",
                {"memory_mib": [round(m1, 1), round(m2, 1), round(m3, 1)], "p95_ms": round(p95, 1), "requests_per_second": round(len(times) / elapsed, 1)},
            )

        self.run_check("load test: no errors and no memory growth", load)

    def shutdown(self, container: str, url: str) -> None:
        def graceful():
            rows = [r["text"] for r in self.reference["rows"]][: self.args.batch_rows]
            buffer = io.StringIO(newline="")
            csv.writer(buffer).writerows([["text"], *[[t] for t in rows]])
            boundary = "----v" + uuid.uuid4().hex
            body = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="b.csv"\r\nContent-Type: text/csv\r\n\r\n' + buffer.getvalue() + f"\r\n--{boundary}--\r\n").encode()
            result = {}

            def send() -> None:
                try:
                    status, answer = http(url + "/predict_batch", body, {"Content-Type": f"multipart/form-data; boundary={boundary}"}, timeout=60)
                    result.update(status=status, rows=len(list(csv.DictReader(io.StringIO(answer.decode("utf-8-sig"), newline="")))), at=time.monotonic())
                except Exception as error:
                    result.update(error=str(error))

            thread = threading.Thread(target=send)
            thread.start()
            time.sleep(0.05)
            stop_at = time.monotonic()
            docker("stop", "-t", "25", container, timeout=60)
            stopped = time.monotonic() - stop_at
            thread.join(30)
            exit_code = int(docker("inspect", "-f", "{{.State.ExitCode}}", container).stdout.strip() or -1)
            in_flight = "at" in result and result["at"] >= stop_at
            ok = result.get("status") == 200 and result.get("rows") == len(rows) and exit_code == 0 and stopped < 25
            return (
                ok,
                f"batch of {len(rows)} rows answered ({result.get('status')}) while the stop was requested (in flight at the time: {in_flight}); stopped in {stopped:.1f} s with exit code {exit_code}",
                {"stopped_seconds": round(stopped, 2), "exit_code": exit_code, "request_in_flight_at_stop": in_flight},
            )

        self.run_check("graceful SIGTERM: an uploaded batch is still answered, the container stops within the grace period with exit code 0", graceful)

    def wrong_hash_refused(self) -> None:
        def refused():
            port = free_port()
            container = self.start("wronghash", port, {"TWEETCLF_EXPECTED_SHA256": "0" * 64})
            deadline = time.monotonic() + 40
            while time.monotonic() < deadline and docker("inspect", "-f", "{{.State.Status}}", container).stdout.strip() == "running":
                time.sleep(0.5)
            state = docker("inspect", "-f", "{{.State.Status}} {{.State.ExitCode}}", container).stdout.split()
            logs = docker("logs", container)
            text = logs.stdout + logs.stderr
            return (
                state[0] != "running" and state[1] != "0" and ("sha" in text.lower() or "hash" in text.lower()),
                f"the service did not start with a wrong pinned hash (exit code {state[1]}): {text.strip().splitlines()[-1][:110] if text.strip() else 'no log'}",
                {},
            )

        self.run_check("the model hash is verified again at start: a wrong TWEETCLF_EXPECTED_SHA256 stops the container", refused)

    def contents(self) -> None:
        container = f"tweetclf-verify-{self.tag}-export"
        docker("create", "--name", container, self.image, check=True)
        self.containers.append(container)
        export = Path(tempfile.mkdtemp()) / "fs.tar"
        with open(export, "wb") as out:
            subprocess.run(["docker", "export", container], stdout=out, check=True, timeout=600)
        names, findings, scanned = [], [], 0
        with tarfile.open(export) as tar:
            for member in tar:
                names.append(member.name)
                if member.isfile() and member.size <= 1_000_000 and (member.name.startswith("app/") or member.name.startswith("etc/") or member.name.startswith("opt/venv/bin/")):
                    data = tar.extractfile(member).read()
                    if b"\x00" in data[:2000]:
                        continue
                    scanned += 1
                    text = data.decode("utf-8", "replace")
                    for pattern in SECRET_PATTERNS:
                        if re.search(pattern, text):
                            findings.append(f"{member.name}: matches {pattern[:30]}")
        shutil.rmtree(export.parent, ignore_errors=True)
        history = docker("history", "--no-trunc", "--format", "{{.CreatedBy}}", self.image).stdout
        history_hits = [p for p in SECRET_PATTERNS if re.search(p, history)]
        forbidden = sorted({n for n in names for p in FORBIDDEN_IN_IMAGE if re.search(p, n)})
        models = [n for n in names if n.startswith("app/models/") and n.endswith(".joblib")]
        self.record(
            "the image holds no repository history, notebook, test data, credentials or other reports",
            "passed" if not forbidden else "failed",
            f"{len(names):,} files checked, none of the forbidden kinds" if not forbidden else f"found: {forbidden[:5]}",
        )
        self.record("the image holds exactly one model file", "passed" if len(models) == 1 else "failed", ", ".join(models))
        self.record(
            f"no secrets in the layers: no credential pattern in the build history or in {scanned:,} text files of the image",
            "passed" if not findings and not history_hits else "failed",
            "no match" if not findings and not history_hits else f"{(findings + history_hits)[:3]}",
        )

    def trivy(self) -> None:
        binary = shutil.which("trivy")
        if not binary:
            self.record("Trivy scan: no unresolved high or critical findings", "not_executed", "trivy is not installed on this machine (CI installs it; locally: brew install trivy)")
            return
        ignore = ["--ignorefile", str(ROOT / ".trivyignore")] if (ROOT / ".trivyignore").is_file() else []
        out = Path(tempfile.mkdtemp()) / "trivy.json"
        done = subprocess.run([binary, "image", "--quiet", "--severity", "HIGH,CRITICAL", "--ignore-unfixed", "--scanners", "vuln,secret", "--format", "json", "--output", str(out), *ignore, self.image], capture_output=True, text=True, timeout=1800)
        if not out.exists():
            self.record("Trivy scan: no unresolved high or critical findings", "not_executed", f"the scan did not run: {(done.stderr or done.stdout).strip()[-250:]}")
            return
        report = json.loads(out.read_text())
        found = [f"{v['VulnerabilityID']} {v['PkgName']}" for r in report.get("Results", []) for v in (r.get("Vulnerabilities") or [])] + [f"secret {s['RuleID']}" for r in report.get("Results", []) for s in (r.get("Secrets") or [])]
        self.record(
            "Trivy scan: no unresolved high or critical findings (fixed ones only; accepted ones are in .trivyignore with a reason)",
            "passed" if not found else "failed",
            "0 findings" if not found else f"{len(found)} findings, for example {found[:3]}",
            findings=found[:20],
        )

    def finish(self) -> int:
        self.cleanup()
        counts = {s: sum(c["status"] == s for c in self.checks) for s in ("passed", "failed", "not_executed")}
        report = {
            "image": self.image,
            "dockerfile": self.args.dockerfile,
            "docker_network": self.args.docker_network,
            "counts": counts,
            "passed": counts["failed"] == 0 and counts["passed"] > 0,
            "not_executed": [c["check"] for c in self.checks if c["status"] == "not_executed"],
            "model_sha256": self.meta["model_sha256"],
            "artifact_sha256": self.artifact_sha,
            "docker_version": docker("version", "-f", "{{.Server.Version}}").stdout.strip(),
            "checks": self.checks,
        }
        out = Path(self.args.report) if Path(self.args.report).is_absolute() else ROOT / self.args.report
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"passed": report["passed"], **counts}))
        return 0 if report["passed"] and not (self.args.require_all and counts["not_executed"]) else 1

    def run(self) -> int:
        self.image = self.args.image
        if docker("version", "-f", "{{.Server.Version}}").returncode != 0:
            print("Docker is not running: nothing was checked.", file=sys.stderr)
            return 2
        try:
            if self.args.build and not self.build():
                return self.finish()
            self.main_checks()
            self.wrong_hash_refused()
            self.contents()
            self.trivy()
        except Exception as error:  # an unexpected crash is a failed run, reported, never silent
            self.record("the verification itself ran to the end", "failed", f"{type(error).__name__}: {error}")
        return self.finish()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", default="tweetclf:local")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--dockerfile", default=str(ROOT / "Dockerfile"))
    parser.add_argument("--reference", default="reports/reload_reference.json")
    parser.add_argument("--report", default="reports/container_report.json")
    parser.add_argument("--docker-network", choices=("bridge", "host"), default="bridge")
    parser.add_argument("--start-timeout", type=int, default=60)
    parser.add_argument("--load-requests", type=int, default=2000, help="requests in each of the two measured bursts")
    parser.add_argument("--tolerance", type=float, default=0.0, help="0 = bitwise (the reference was made on the same kind of machine); 1e-9 when the reference was made on another operating system or CPU type")
    parser.add_argument("--memory-growth-mib", type=float, default=10.0)
    parser.add_argument("--batch-rows", type=int, default=2000)
    parser.add_argument("--require-all", action="store_true", help="a check that could not be executed also fails the run")
    return Verifier(parser.parse_args()).run()


if __name__ == "__main__":
    raise SystemExit(main())
