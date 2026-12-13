"""Drift check: does a batch of new tweets still look like the data the model was verified on? (Section 12.10)

    python scripts/drift_check.py --current new_tweets.csv --report reports/drift_report.json
    python scripts/drift_check.py --self-test --report reports/drift_selftest.json

The reference is the 11.11 reload set (reports/reload_reference.json), scored by the verified service in this process.
Each batch is compared with it on the inputs (length, words, links, hashtags, mentions, capitals, digits) and on the
model's output (the probability distribution, the share predicted as disaster, the share in the uncertainty band).
Distributions use the population stability index (PSI: up to 0.10 stable, 0.10 to 0.25 watch, above 0.25 alert) with a
two-sample Kolmogorov-Smirnov p-value for information; a share that moves by more than 10 points is an alert, by more
than 5 points a watch. The self-test runs three controls: half of the reference against the other half (no alert
expected), the same half with a link, a hashtag and a mention added to every tweet (alert expected), and only the tweets
the model scores as disasters (alert expected). Exit code 0: the batch is not in alert (or every control behaved).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tweetclf.drift import compare, features  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
from tweetclf.drift import PSI_ALERT, PSI_WATCH, SHARE_ALERT  # noqa: E402

FORMAT_SHIFT = " http://t.co/x1y2z3 #breaking @newsdesk"


def service() -> Any:
    """The verified service, in this process, refusing a model file that does not match its metadata."""
    metadata = json.loads((ROOT / "models" / "serving" / "metadata.json").read_text(encoding="utf-8"))
    for key, value in {
        "TWEETCLF_MODEL_DIR": str(ROOT / "models" / "serving"),
        "TWEETCLF_RESULTS_PATH": str(ROOT / "reports" / "results.json"),
        "TWEETCLF_EXPECTED_SHA256": metadata["artifact_sha256"],
        "TWEETCLF_RATE_LIMIT": "off",
        "TWEETCLF_BATCH_RATE_LIMIT": "off",
    }.items():
        os.environ.setdefault(key, value)
    sys.path.insert(0, str(ROOT / "src"))
    from tweetclf.app.wsgi import app

    return app.test_client()


def find_band(decision: Any) -> tuple[float, float] | None:
    if not isinstance(decision, dict):
        return None
    for name in ("band", "uncertainty_band", "uncertain_band", "abstain_band"):
        value = decision.get(name)
        if isinstance(value, (list, tuple)) and len(value) == 2:
            return float(value[0]), float(value[1])
        if isinstance(value, dict):
            lo = next((value[k] for k in ("low", "lower", "lo", "min", "from") if k in value), None)
            hi = next((value[k] for k in ("high", "upper", "hi", "max", "to") if k in value), None)
            if lo is not None and hi is not None:
                return float(lo), float(hi)
    lo = next((decision[k] for k in ("band_low", "band_lower", "lower") if k in decision), None)
    hi = next((decision[k] for k in ("band_high", "band_upper", "upper") if k in decision), None)
    return (float(lo), float(hi)) if lo is not None and hi is not None else None


def score(client: Any, texts: list[str]) -> np.ndarray:
    """Probability of a real disaster for each text (NaN where the service refuses the text)."""
    out = np.full(len(texts), np.nan)
    for i, text in enumerate(texts):
        response = client.post("/predict", json={"text": text})
        answer = response.get_json(silent=True) or {}
        if response.status_code == 200 and isinstance(answer.get("probability"), (int, float)):
            out[i] = float(answer["probability"])
    return out


def read_texts(path: Path) -> list[str]:
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "text" not in reader.fieldnames:
            raise SystemExit(f"{path} needs a column named text")
        return [row["text"] or "" for row in reader]


def reference_texts(path: Path) -> list[str]:
    rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
    return [str(r.get("text", "")) for r in rows if str(r.get("text", "")).strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", default="reports/reload_reference.json")
    parser.add_argument("--current", default=None, help="CSV file with a column named text")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--report", default="reports/drift_report.json")
    args = parser.parse_args()
    client = service()
    about = client.get("/about", headers={"Accept": "application/json"}).get_json(silent=True) or {}
    decision = about.get("decision") or {}
    threshold, band = float(decision["threshold"]), find_band(decision)
    texts = reference_texts(ROOT / args.reference)
    report: dict[str, Any] = {
        "reference": args.reference,
        "threshold": threshold,
        "band": band,
        "limits": {"psi_watch": PSI_WATCH, "psi_alert": PSI_ALERT, "share_alert": SHARE_ALERT, "share_watch": SHARE_ALERT / 2},
    }
    if args.self_test:
        order = list(range(len(texts)))
        random.Random(42).shuffle(order)
        half = len(order) // 2
        ref_t, cur_t = [texts[i] for i in order[:half]], [texts[i] for i in order[half:]]
        ref_f, ref_p = features(ref_t), score(client, ref_t)
        cur_f, cur_p = features(cur_t), score(client, cur_t)
        shifted = [t + FORMAT_SHIFT for t in cur_t]
        keep = np.flatnonzero(cur_p >= threshold)
        batches = [
            compare("clean control: the other half of the reference", ref_f, ref_p, cur_f, cur_p, threshold, band),
            compare("format shift: a link, a hashtag and a mention added to every tweet", ref_f, ref_p, features(shifted), score(client, shifted), threshold, band),
            compare("mix shift: only the tweets the model scores as disasters", ref_f, ref_p, {k: v[keep] for k, v in cur_f.items()}, cur_p[keep], threshold, band),
        ]
        expected = ["no alert", "alert", "alert"]
        controls = [
            {
                "control": b["batch"],
                "expected": e,
                "observed": b["status"],
                "as_expected": (b["status"] != "alert") if e == "no alert" else (b["status"] == "alert"),
            }
            for b, e in zip(batches, expected)
        ]
        report.update(mode="self-test", reference_rows=len(ref_t), batches=batches, controls=controls, passed=all(c["as_expected"] for c in controls))
    else:
        if not args.current:
            parser.error("give --current <csv> or --self-test")
        cur_t = read_texts(Path(args.current))
        batch = compare(Path(args.current).name, features(texts), score(client, texts), features(cur_t), score(client, cur_t), threshold, band)
        report.update(mode="batch", reference_rows=len(texts), batches=[batch], passed=batch["status"] != "alert")
    for b in report["batches"]:
        flagged = [f"{c['statistic']} ({c['status']})" for c in b["checks"] if c["status"] != "stable"]
        print(f"[{b['status']:6}] {b['batch']} ({b['n']} tweets): {', '.join(flagged) or 'every statistic stable'}", flush=True)
    out = Path(args.report) if Path(args.report).is_absolute() else ROOT / args.report
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "mode": report["mode"]}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
