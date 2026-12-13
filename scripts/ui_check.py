"""Browser checks of the interface: behaviour, keyboard use, XSS, CSV download, responsive layout, an axe scan, screenshots.

    python scripts/ui_check.py --out reports/ui                      # starts the service itself (gunicorn on a free port)
    python scripts/ui_check.py --base-url http://127.0.0.1:8000 --out reports/ui

Needs:  pip install playwright axe-playwright-python  and  playwright install chromium
Set CHROME_PATH to use an installed Chrome instead, CHROME_NO_SANDBOX=1 inside containers. Prints one JSON document
(and writes <out>/ui_check.json); the exit code is 1 when a check fails.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
XSS = "<img src=x onerror=window.__xss=1><script>window.__xss=1</script> fire"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def start_server() -> tuple[subprocess.Popen[str], str]:
    port = free_port()
    env = {
        **os.environ,
        "PORT": str(port),
        "WEB_CONCURRENCY": "1",
        "TWEETCLF_RATE_LIMIT": "off",
        "TWEETCLF_BATCH_RATE_LIMIT": "off",
        "TWEETCLF_MODEL_DIR": str(ROOT / "models" / "serving"),
        "TWEETCLF_RESULTS_PATH": str(ROOT / "reports" / "results.json"),
    }
    proc = subprocess.Popen([sys.executable, "-m", "gunicorn", "-c", str(ROOT / "gunicorn.conf.py"), "--bind", f"127.0.0.1:{port}", "tweetclf.app.wsgi:app"], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    base = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            if urllib.request.urlopen(base + "/health", timeout=2).status == 200:
                return proc, base
        except Exception:
            time.sleep(0.3)
    proc.kill()
    raise RuntimeError("the service did not start")


def main() -> int:
    from axe_playwright_python.sync_playwright import Axe
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url")
    parser.add_argument("--out", default="reports/ui")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    proc, base = (None, args.base_url) if args.base_url else start_server()
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool, detail: str = "") -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    try:
        with sync_playwright() as p:
            options: dict[str, object] = {"args": ["--no-sandbox"] if os.environ.get("CHROME_NO_SANDBOX") else []}
            if os.environ.get("CHROME_PATH"):
                options["executable_path"] = os.environ["CHROME_PATH"]
            browser = p.chromium.launch(**options)
            context = browser.new_context(viewport={"width": 1280, "height": 900}, accept_downloads=True)
            page = context.new_page()
            problems: list[str] = []
            page.on("console", lambda m: problems.append(f"console {m.type}: {m.text}") if m.type in ("error", "warning") else None)
            page.on("pageerror", lambda e: problems.append(f"page error: {e}"))
            page.add_init_script("document.addEventListener('securitypolicyviolation', e => console.error('CSP violation: ' + e.violatedDirective + ' ' + e.blockedURI));")
            page.goto(base + "/")
            check("the page loads with its title and heading", "Disaster tweet classifier" in page.title() and page.locator("h1").inner_text() == "Disaster tweet classifier")
            check("the first tab is selected and the other panels are hidden", page.locator("#tab-single").get_attribute("aria-selected") == "true" and not page.locator("#panel-batch").is_visible() and not page.locator("#panel-about").is_visible())

            # empty input
            page.click("#check-button")
            check("an empty submission shows a message and no result", page.locator("#error-box").is_visible() and "Type or paste" in page.locator("#error-box").inner_text() and not page.locator("#result").is_visible())

            # the three examples
            seen = {}
            for key, expect in (("disaster", "Disaster"), ("calm", "Not a disaster"), ("metaphor", None)):
                page.click(f"[data-example={key}]")
                page.wait_for_selector("#result:not([hidden])")
                page.wait_for_selector("#single-status:text-is('Done.')")
                seen[key] = {
                    "verdict": page.locator("#verdict").inner_text(),
                    "review": page.locator("#review-note").is_visible(),
                    "now": float(page.locator("#gauge").get_attribute("aria-valuenow")),
                    "fact": page.locator("#fact-probability").inner_text(),
                    "gold": page.locator(".highlight .w[class*=w-p]").count(),
                    "blue": page.locator(".highlight .w[class*=w-n]").count(),
                }
                if key == "disaster":
                    page.screenshot(path=str(out / "single_disaster_desktop.png"), full_page=True)
                if key == "metaphor":
                    page.screenshot(path=str(out / "single_metaphor_desktop.png"), full_page=True)
                if key == "calm":
                    page.screenshot(path=str(out / "single_calm_desktop.png"), full_page=True)
            check("the clear disaster example is labelled a disaster without review, with gold words", seen["disaster"]["verdict"] == "Disaster" and not seen["disaster"]["review"] and seen["disaster"]["gold"] > 0, str(seen["disaster"]))
            check("the clear non-disaster example is labelled not a disaster without review, with blue words", seen["calm"]["verdict"] == "Not a disaster" and not seen["calm"]["review"] and seen["calm"]["blue"] > 0, str(seen["calm"]))
            check("the ambiguous metaphor lands in the uncertain band and is sent to a person", seen["metaphor"]["review"], str(seen["metaphor"]))
            check("the gauge value equals the printed probability for all three examples", all(f"{100 * s['now']:.1f}%" == s["fact"] for s in seen.values()))

            # keyboard use and focus
            page.click("#clear-button")
            page.focus("#tweet-text")
            page.keyboard.type("Earthquake rattles the city, buildings damaged")
            page.keyboard.press("Control+Enter")
            page.wait_for_selector("#result:not([hidden])")
            check("Ctrl+Enter submits from the text box", page.locator("#verdict").inner_text() in ("Disaster", "Not a disaster"))
            page.focus("#tab-single")
            page.keyboard.press("ArrowRight")
            check(
                "the arrow keys move between tabs and show the matching panel",
                page.locator("#tab-batch").get_attribute("aria-selected") == "true" and page.locator("#panel-batch").is_visible() and page.evaluate("document.activeElement.id") == "tab-batch",
            )
            page.keyboard.press("ArrowRight")
            page.wait_for_selector("#about-body:not([hidden])")
            page.keyboard.press("Home")
            focus_visible = page.evaluate("getComputedStyle(document.activeElement).outlineStyle !== 'none'")
            check("the focused tab shows a visible outline", bool(focus_visible))

            # XSS
            page.keyboard.press("Home")
            page.fill("#tweet-text", XSS)
            page.click("#check-button")
            page.wait_for_selector("#single-status:text-is('Done.')")
            shown = page.locator("#highlight").inner_text()
            check("markup in a tweet is shown as text and never runs", page.evaluate("window.__xss === undefined") and "<img" in shown and page.locator("#highlight img, #highlight script").count() == 0)

            # batch tab
            page.click("#tab-batch")
            with tempfile.TemporaryDirectory() as tmp:
                csv_path = Path(tmp) / "tweets.csv"
                csv_path.write_text('id,text\n1,Forest fire near the town and people are evacuating\n2,"=HYPERLINK(""http://example.com"",""x"")"\n3,\n4,I love this song\n', encoding="utf-8")
                page.set_input_files("#batch-file", str(csv_path))
                page.click("#batch-button")
                page.wait_for_selector("#batch-result:not([hidden])")
                rows = {r.locator("th").inner_text(): r.locator("td").inner_text() for r in page.locator("#batch-summary tbody tr").all()}
                with page.expect_download() as info:
                    page.click("#batch-download")
                saved = Path(tmp) / "out.csv"
                info.value.save_as(str(saved))
                content = saved.read_text(encoding="utf-8-sig")
            page.screenshot(path=str(out / "batch_desktop.png"), full_page=True)
            check("the batch tab scores the file and summarises it", rows.get("Rows scored") == "4" and rows.get("Rejected (not scorable)") == "1", str(rows))
            check("the downloaded CSV is complete and formula cells start with an apostrophe", content.count("\n") >= 5 and "'=HYPERLINK" in content and content.splitlines()[0].startswith("row,id,text"))
            page.set_input_files("#batch-file", [])
            page.click("#batch-button")
            check("submitting the batch form without a file shows a message", page.locator("#batch-error").is_visible())

            # about tab
            page.click("#tab-about")
            page.wait_for_selector("#about-body:not([hidden])")
            n_metrics, n_limits = page.locator("#about-metrics tbody tr").count(), page.locator("#about-limits li").count()
            page.screenshot(path=str(out / "about_desktop.png"), full_page=True)
            check("the About tab lists the test metrics with intervals and the limitations", n_metrics == 11 and n_limits >= 5 and "to" in page.locator("#about-metrics tbody tr").first.inner_text(), f"{n_metrics} metrics, {n_limits} limitations")
            check("the About tab names the model that is running", page.locator("#model-version").inner_text() in page.locator("#about-model").inner_text())

            # axe scans: the three tabs at desktop width, and the single tab with a result on a phone
            axe = Axe()
            scans = {}
            for label, tab, prepare in (
                ("one tweet with a result", "#tab-single", lambda: (page.click("[data-example=metaphor]"), page.wait_for_selector("#single-status:text-is('Done.')"))),
                ("batch with a result", "#tab-batch", None),
                ("about", "#tab-about", None),
            ):
                page.click(tab)
                if prepare:
                    prepare()
                res = axe.run(page)
                scans[label] = [{"id": v["id"], "impact": v["impact"], "nodes": len(v["nodes"])} for v in res.response["violations"]]
                scans[label + " (rules run)"] = len(res.response["passes"]) + len(res.response["violations"])
            page.set_viewport_size({"width": 375, "height": 800})
            page.click("#tab-single")
            res = axe.run(page)
            scans["phone width"] = [{"id": v["id"], "impact": v["impact"], "nodes": len(v["nodes"])} for v in res.response["violations"]]
            page.screenshot(path=str(out / "single_metaphor_phone.png"), full_page=True)
            overflow = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
            check("axe finds no violation on the three tabs and on the phone layout", all(v == [] for k, v in scans.items() if not k.endswith("(rules run)")), json.dumps(scans))
            check("axe ran a real rule set (colour contrast included) on every tab", all(v >= 40 for k, v in scans.items() if k.endswith("(rules run)")))
            check("the phone layout has no horizontal scrolling", overflow <= 0, f"overflow {overflow}px")
            check("no console error, warning, page error or CSP violation occurred during the whole session", not problems, "; ".join(problems[:5]))
            browser.close()
    finally:
        if proc is not None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.communicate(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
    summary = {"passed": sum(bool(c["passed"]) for c in checks), "total": len(checks), "checks": checks}
    (out / "ui_check.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))
    return 0 if summary["passed"] == summary["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
