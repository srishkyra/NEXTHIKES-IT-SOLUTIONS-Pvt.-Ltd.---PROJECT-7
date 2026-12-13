"""Extended live smoke test of the Streamlit app (Section 12.15).

    python scripts/streamlit_smoke_extended.py --url https://<name>.streamlit.app

Edge inputs, invalid uploads, XSS, the mobile layout, 20 concurrent users, latency, first and warm load, four screenshots,
and a report with the commit and a rollback note. It complements scripts/streamlit_smoke.py (model, 50 golden tweets,
batch, About). Exit code 0 means every check passed.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import io
import json
import math
import re
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from playwright.sync_api import Browser, Frame, Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "reports" / "smoke"
TRACEBACK = "Traceback (most recent call last)"
_spec = importlib.util.spec_from_file_location("streamlit_smoke", ROOT / "scripts" / "streamlit_smoke.py")
assert _spec is not None and _spec.loader is not None
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=ROOT).stdout.strip()


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))]


def open_app(browser: Browser, url: str, timeout: float, **context: Any) -> tuple[Page, Frame, float]:
    page = browser.new_context(**context).new_page()
    started = time.monotonic()
    page.goto(url, wait_until="domcontentloaded", timeout=int(timeout * 1000))
    frame = base.app_frame(page, timeout)
    return page, frame, time.monotonic() - started


def classify(frame: Frame, text: str, timeout: float = 90) -> tuple[dict[str, Any], float]:
    frame.get_by_role("tab", name=re.compile("Classify")).click()
    frame.locator("textarea").first.fill(text)
    started = time.monotonic()
    frame.get_by_role("button", name="Classify").click()
    line = base.wait_for(frame, "single", "text_sha", base.short_sha(text.encode("utf-8")), timeout)
    return line, time.monotonic() - started


def upload(frame: Frame, name: str, data: bytes, timeout: float = 180) -> dict[str, Any] | None:
    frame.get_by_role("tab", name=re.compile("Batch")).click()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / name
        path.write_bytes(data)
        frame.locator('input[type="file"]').first.set_input_files(str(path))
        try:
            return base.wait_for(frame, "batch", "file_sha", base.short_sha(data), timeout)
        except TimeoutError:
            return None


def csv_bytes(rows: list[str], header: str = "text") -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow([header])
    writer.writerows([[r] for r in rows])
    return buffer.getvalue().encode("utf-8")


def clean(frame: Frame) -> bool:
    return TRACEBACK not in frame.content()


def run(url: str, timeout: float, report: dict[str, Any]) -> None:
    checks: list[dict[str, Any]] = report["checks"]
    timings: dict[str, Any] = report["timings"]

    def record(name: str, ok: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(ok), "detail": detail})
        print(f"[{'passed' if ok else 'FAILED'}] {name}: {detail}", flush=True)

    golden = json.loads((ROOT / "tests" / "data" / "golden.json").read_text(encoding="utf-8"))["tweets"]
    SHOTS.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        desktop = {"viewport": {"width": 1400, "height": 1000}}
        page, frame, first = open_app(browser, url, timeout, **desktop)
        _, _, warm = open_app(browser, url, timeout, **desktop)
        timings.update(first_load_s=round(first, 1), warm_load_s=round(warm, 1))
        record("the app is served over HTTPS", url.startswith("https://") and page.url.startswith("https://"), page.url)
        record("the first load (a cold start if the app was asleep) and a warm reload finish in time", max(first, warm) <= timeout, f"first {first:.1f} s, warm {warm:.1f} s")

        times = [classify(frame, t["text"])[1] for t in golden[:30]]
        timings.update(single_p95_s=round(percentile(times, 0.95), 2), single_median_s=round(percentile(times, 0.5), 2))
        record("single-user latency: p95 below 10 s over 30 tweets", percentile(times, 0.95) < 10, f"median {percentile(times, 0.5):.2f} s, p95 {percentile(times, 0.95):.2f} s")
        classify(frame, "Forest fire near La Ronge Sask. Canada")
        page.wait_for_timeout(1500)
        page.screenshot(path=str(SHOTS / "desktop_verdict.png"))

        for name, text, expect in (
            ("empty text", "", "error"),
            ("very long text (5,000 characters)", "fire " * 1000, "any"),
            ("emoji only", "🔥🌊🚨😱", "any"),
            ("link only", "https://t.co/abc123", "any"),
            ("non-English text", "भूकंप आया है, सब लोग बाहर निकलो", "any"),
        ):
            try:
                line, _ = classify(frame, text)
                status = int(line.get("http_status") or 0)
                ok = (400 <= status < 500 if expect == "error" else 0 < status < 500) and clean(frame)
                record(f"edge input handled without a crash: {name}", ok, f"HTTP {status}" + ("" if expect == "any" else " (an error is expected)"))
            except TimeoutError:
                record(f"edge input handled without a crash: {name}", False, "no answer")

        line, _ = classify(frame, '<img src=x onerror="window.__xss=1"> fire near the station')
        escaped = bool(frame.evaluate("() => window.__xss === undefined"))
        record("HTML in a tweet is shown as text, never run (XSS)", line.get("http_status") == 200 and escaped and clean(frame), f"HTTP {line.get('http_status')}, script ran: {not escaped}")

        rejected = upload(frame, "tweets.txt", b"text\nfire near the station\n", timeout=15)
        record("upload of the wrong file type is refused", rejected is None and clean(frame), "refused by the uploader" if rejected is None else f"HTTP {rejected.get('http_status')}")
        for name, filename, data, expect in (
            ("an empty file", "empty.csv", b"", "error or refused"),
            ("a file without a text column", "no_text.csv", csv_bytes(["fire near the station"], header="tweet"), "error"),
            ("a file that is not UTF-8", "latin1.csv", b"text\ncaf\xe9 on fire near the station\n", "any"),
            ("25,000 rows", "many_rows.csv", csv_bytes(["fire near the station"] * 25000), "any"),
            ("about 5 MB", "large.csv", csv_bytes(["x" * 100 + " fire"] * 50000), "any"),
        ):
            answer = upload(frame, filename, data)
            status = int(answer.get("http_status") or 0) if answer else None
            if expect == "error or refused":
                ok = status is None or 400 <= status < 500
            elif expect == "error":
                ok = status is not None and 400 <= status < 500
            else:
                ok = status is None or 0 < status < 500
            record(f"upload handled without a crash: {name}", ok and clean(frame), "refused by the uploader" if status is None else f"HTTP {status}")

        answer = upload(frame, "golden.csv", csv_bytes([t["text"] for t in golden]))
        page.wait_for_timeout(1500)
        page.screenshot(path=str(SHOTS / "desktop_batch.png"))
        frame.get_by_role("tab", name=re.compile("About")).click()
        page.wait_for_timeout(2500)
        page.screenshot(path=str(SHOTS / "desktop_about.png"))
        timings["valid_batch_status"] = answer.get("http_status") if answer else None

        mobile_page, mobile_frame, _ = open_app(browser, url, timeout, viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True, device_scale_factor=2)
        classify(mobile_frame, "Forest fire near La Ronge Sask. Canada")
        mobile_page.wait_for_timeout(1500)
        fits = bool(mobile_frame.evaluate("() => document.documentElement.scrollWidth <= window.innerWidth + 2"))
        mobile_page.screenshot(path=str(SHOTS / "mobile_verdict.png"))
        record("mobile layout (390 px wide): the page fits the screen and the verdict shows", fits and clean(mobile_frame), "no horizontal overflow" if fits else "content wider than the screen")

        users = []
        for i in range(20):
            user_page, user_frame, _ = open_app(browser, url, timeout, viewport={"width": 1200, "height": 900})
            user_frame.locator("textarea").first.fill(golden[i]["text"])
            users.append((user_page, user_frame, golden[i]["text"]))
        started = time.monotonic()
        for _, user_frame, _ in users:
            user_frame.get_by_role("button", name="Classify").click()
        finished: list[tuple[int, float]] = []
        for _, user_frame, text in users:
            try:
                line = base.wait_for(user_frame, "single", "text_sha", base.short_sha(text.encode("utf-8")), 180)
                finished.append((int(line.get("http_status") or 0), time.monotonic() - started))
            except TimeoutError:
                finished.append((0, float("nan")))
        ok_count = sum(status == 200 for status, _ in finished)
        done = [t for s, t in finished if s == 200]
        timings.update(concurrent_users=20, concurrent_answered=ok_count, concurrent_p95_s=round(percentile(done, 0.95), 2) if done else None)
        record("20 users at once: every one gets an answer", ok_count == 20, f"{ok_count} of 20 answered, p95 {timings['concurrent_p95_s']} s after the shared start")
        browser.close()
    report["screenshots"] = sorted(p.relative_to(ROOT).as_posix() for p in SHOTS.glob("*.png"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", required=True)
    parser.add_argument("--report", default="reports/streamlit_smoke_extended.json")
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()
    local, remote = git("rev-parse", "HEAD"), (git("ls-remote", "origin", "refs/heads/main").split() or [""])[0]
    report: dict[str, Any] = {
        "url": args.url.rstrip("/"),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit_local": local,
        "commit_remote": remote,
        "checks": [],
        "timings": {},
        "rollback": (
            "If a release breaks the live app: revert the faulty commit on main (git revert <sha> && git push). Streamlit Community Cloud "
            f"redeploys main by itself; if it does not, use Manage app > Reboot. The commit verified by this report is {local[:12]}."
        ),
    }
    try:
        run(args.url, args.timeout, report)
    except Exception as error:  # a crash is a failed smoke test, reported
        report["error"] = f"{type(error).__name__}: {error}"
        print(f"[FAILED] {report['error']}", flush=True)
    report["passed"] = "error" not in report and len(report["checks"]) == 17 and all(c["passed"] for c in report["checks"])
    out = Path(args.report) if Path(args.report).is_absolute() else ROOT / args.report
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "checks": len(report["checks"]), "timings": report["timings"]}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
