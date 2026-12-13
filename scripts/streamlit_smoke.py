"""Browser smoke test of the Streamlit app, locally or live (Section 12.9).

    python scripts/streamlit_smoke.py --url http://127.0.0.1:8501 --report reports/streamlit_smoke_local.json
    python scripts/streamlit_smoke.py --url https://<name>.streamlit.app --report reports/streamlit_smoke_live.json

It opens the app in a headless browser and checks what a visitor sees: the model reported in the sidebar, the
50 golden tweets typed one by one (labels equal, probabilities within the tolerance), a CSV batch of the same
tweets, and the confusion matrix of the About view against reports/results.json. Exit code 0 means all four passed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import tempfile
import time
from pathlib import Path
from typing import Any

from playwright.sync_api import Frame, Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def short_sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def machine_lines(frame: Frame) -> list[dict[str, Any]]:
    """The JSON lines the app prints for its answers (one code block each)."""
    found: list[dict[str, Any]] = []
    for element in frame.locator('[data-testid="stCode"]').all():
        text = element.text_content() or ""
        start = text.find("{")
        if start < 0:
            continue
        try:
            value, _ = json.JSONDecoder().raw_decode(text[start:])
        except ValueError:
            continue
        if isinstance(value, dict) and "kind" in value:
            found.append(value)
    return found


def wait_for(frame: Frame, kind: str, key: str | None, value: str | None, timeout: float) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for line in machine_lines(frame):
            if line.get("kind") == kind and (key is None or line.get(key) == value):
                return line
        time.sleep(0.25)
    raise TimeoutError(f"no {kind} answer within {timeout:.0f} s")


def app_frame(page: Page, timeout: float) -> Frame:
    """Community Cloud shows the app inside an iframe (and may first have to wake it up); locally it is the page."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for frame in page.frames:
            try:
                if frame.locator("textarea").count() and any(m.get("kind") == "health" for m in machine_lines(frame)):
                    return frame
                wake = frame.get_by_role("button", name=re.compile(r"wake|back up", re.I))
                if wake.count():
                    wake.first.click()
            except Exception:  # frames appear and disappear while the app loads
                continue
        time.sleep(2)
    raise TimeoutError(f"the app did not load within {timeout:.0f} s")


def run(url: str, tolerance: float, timeout: float, report: dict[str, Any]) -> None:
    golden = json.loads((ROOT / "tests" / "data" / "golden.json").read_text(encoding="utf-8"))["tweets"]
    metadata = json.loads((ROOT / "models" / "serving" / "metadata.json").read_text(encoding="utf-8"))
    reference = json.loads((ROOT / "reports" / "reload_reference.json").read_text(encoding="utf-8"))["meta"]
    results = json.loads((ROOT / "reports" / "results.json").read_text(encoding="utf-8"))
    checks: list[dict[str, Any]] = report["checks"]

    def record(name: str, ok: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(ok), "detail": detail})
        print(f"[{'passed' if ok else 'FAILED'}] {name}: {detail}", flush=True)

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 1400, "height": 1000})
        started = time.monotonic()
        page.goto(url, wait_until="domcontentloaded", timeout=int(timeout * 1000))
        frame = app_frame(page, timeout)
        report["load_seconds"] = round(time.monotonic() - started, 1)

        health = wait_for(frame, "health", None, None, 30)
        report["health"] = health
        record(
            "the sidebar reports the reference model and the pinned model file",
            health.get("status") == "ok" and health.get("model_sha256") == reference["model_sha256"] and health.get("artifact_sha256") == metadata["artifact_sha256"],
            f"model {str(health.get('model_sha256'))[:12]}, file {str(health.get('artifact_sha256'))[:12]}",
        )

        box, button = frame.locator("textarea").first, frame.get_by_role("button", name="Classify")
        worst, wrong = 0.0, 0
        for tweet in golden:
            box.fill(tweet["text"])
            button.click()
            answer = wait_for(frame, "single", "text_sha", short_sha(tweet["text"].encode("utf-8")), 60)
            probability = answer.get("probability")
            if not isinstance(probability, (int, float)):
                wrong, worst = wrong + 1, float("inf")
                continue
            worst = max(worst, abs(float(probability) - tweet["probability"]))
            wrong += str(answer.get("label")) != str(tweet["label"])
        report["golden"] = {"n": len(golden), "labels_differ": wrong, "max_abs_diff": worst}
        record(
            f"the {len(golden)} golden tweets typed into the page give the same answers",
            wrong == 0 and worst <= tolerance,
            f"{wrong} labels differ, largest probability difference {worst:.2e} (tolerance {tolerance:g})",
        )

        frame.get_by_role("tab", name=re.compile("Batch")).click()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "golden_batch.csv"
            with open(path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["text"])
                writer.writerows([[t["text"]] for t in golden])
            frame.locator('input[type="file"]').first.set_input_files(str(path))
            batch = wait_for(frame, "batch", "file_sha", short_sha(path.read_bytes()), 90)
        labels = [str(x) for x in batch.get("labels") or []]
        same = labels == [str(t["label"]) for t in golden]
        report["batch"] = {"rows": batch.get("rows"), "http_status": batch.get("http_status"), "labels_equal": same}
        record(
            "a CSV batch of the golden tweets gives the same labels",
            batch.get("http_status") == 200 and batch.get("rows") == len(golden) and same,
            f"{batch.get('rows')} rows, labels equal: {same}",
        )

        frame.get_by_role("tab", name=re.compile("About")).click()
        about = wait_for(frame, "about", None, None, 30)
        report["about"] = about
        counts = results["confusion_matrix"]["counts"]
        record(
            "the About view shows the confusion matrix of results.json",
            about.get("confusion") == counts,
            f"shown {about.get('confusion')}",
        )
        browser.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", required=True)
    parser.add_argument("--report", default="reports/streamlit_smoke.json")
    parser.add_argument("--tolerance", type=float, default=1e-9)
    parser.add_argument("--timeout", type=float, default=240.0)
    args = parser.parse_args()
    report: dict[str, Any] = {"url": args.url.rstrip("/"), "tolerance": args.tolerance, "checks": []}
    try:
        run(args.url, args.tolerance, args.timeout, report)
    except Exception as error:  # a crash is a failed smoke test, reported
        report["error"] = f"{type(error).__name__}: {error}"
        print(f"[FAILED] {report['error']}", flush=True)
    checks = report["checks"]
    report["passed"] = "error" not in report and len(checks) == 4 and all(c["passed"] for c in checks)
    out = Path(args.report) if Path(args.report).is_absolute() else ROOT / args.report
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "url": report["url"]}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
