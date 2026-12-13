"""Drift monitoring: does a batch of new tweets still look like the data the model was verified on?

Pure functions on numpy only (the lean inference dependencies). The rules:

- Distributions: population stability index (PSI) up to 0.10 stable, 0.10 to 0.25 watch, above 0.25 alert.
- Shares (predicted disaster, uncertainty band): a change of more than 5 points is a watch, more than 10 an alert.
- Thresholds are on effect sizes, never on p-values; the Kolmogorov-Smirnov p-value is reported for information.
- A batch smaller than MIN_WINDOW tweets is not judged ("too small").
- Two consecutive watches escalate to an alert (escalate).
- A real disaster legitimately raises the share predicted as disaster, so a shift in the output alone, with stable inputs and no
  fall in labelled precision, is a watch ("possibly a real event"), not an alert (operational_status).
- Labelled precision: a weekly sample of about 200 labelled tweets, judged by its Wilson lower bound and a one-sided CUSUM.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

PSI_WATCH, PSI_ALERT = 0.10, 0.25
SHARE_WATCH, SHARE_ALERT = 0.05, 0.10
MIN_WINDOW = 200
URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
TOKEN = re.compile(r"[a-z0-9']+")


def features(texts: Sequence[str], vocabulary: Iterable[str] | None = None) -> dict[str, np.ndarray]:
    """Per-tweet input statistics; with a vocabulary, also the share of words outside it."""
    vocab = {w.lower() for w in vocabulary} if vocabulary is not None else None
    table: dict[str, list[float]] = {k: [] for k in ("characters", "words", "has_link", "hashtags", "mentions", "capital_share", "digit_share", "empty", "non_latin_letters")}
    if vocab is not None:
        table["unseen_words"] = []
    for text in texts:
        letters = [c for c in text if c.isalpha()]
        table["characters"].append(float(len(text)))
        table["words"].append(float(len(text.split())))
        table["has_link"].append(1.0 if URL.search(text) else 0.0)
        table["hashtags"].append(float(min(text.count("#"), 5)))
        table["mentions"].append(float(min(text.count("@"), 5)))
        table["capital_share"].append(sum(c.isupper() for c in letters) / len(letters) if letters else 0.0)
        table["digit_share"].append(sum(c.isdigit() for c in text) / len(text) if text else 0.0)
        table["empty"].append(0.0 if text.strip() else 1.0)
        table["non_latin_letters"].append(sum(not c.isascii() for c in letters) / len(letters) if letters else 0.0)
        if vocab is not None:
            tokens = TOKEN.findall(URL.sub(" ", text.lower()))
            table["unseen_words"].append(sum(t not in vocab for t in tokens) / len(tokens) if tokens else 0.0)
    return {k: np.asarray(v, dtype=float) for k, v in table.items()}


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population stability index; quantile bins for continuous values, one bin per value for discrete ones."""
    if len(reference) == 0 or len(current) == 0:
        return float("nan")
    values = np.unique(reference)
    if len(values) == 1:
        inner = values + 1e-9
    elif len(values) <= bins:
        inner = (values[:-1] + values[1:]) / 2
    else:
        inner = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))
    edges = np.concatenate([[-np.inf], inner, [np.inf]])
    p = np.clip(np.histogram(reference, edges)[0] / len(reference), 1e-4, None)
    q = np.clip(np.histogram(current, edges)[0] / len(current), 1e-4, None)
    return float(np.sum((q - p) * np.log(q / p)))


def ks_p(a: np.ndarray, b: np.ndarray) -> float:
    """Asymptotic p-value of the two-sample Kolmogorov-Smirnov test (for information only)."""
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    a, b = np.sort(a), np.sort(b)
    grid = np.concatenate([a, b])
    d = float(np.max(np.abs(np.searchsorted(a, grid, side="right") / len(a) - np.searchsorted(b, grid, side="right") / len(b))))
    n = len(a) * len(b) / (len(a) + len(b))
    lam = (math.sqrt(n) + 0.12 + 0.11 / math.sqrt(n)) * d
    if lam < 0.3:
        return 1.0
    return float(min(1.0, max(0.0, 2 * sum((-1) ** (k - 1) * math.exp(-2 * k * k * lam * lam) for k in range(1, 101)))))


def psi_level(value: float) -> str:
    return "alert" if value > PSI_ALERT else "watch" if value > PSI_WATCH else "stable"


def share_level(difference: float) -> str:
    return "alert" if abs(difference) > SHARE_ALERT else "watch" if abs(difference) > SHARE_WATCH else "stable"


def compare(
    name: str,
    ref_f: dict[str, np.ndarray],
    ref_p: np.ndarray,
    cur_f: dict[str, np.ndarray],
    cur_p: np.ndarray,
    threshold: float,
    band: tuple[float, float] | None,
) -> dict[str, Any]:
    """Every statistic of one batch against the reference, each with its status, and the batch status."""
    checks: list[dict[str, Any]] = []
    r, c = ref_p[~np.isnan(ref_p)], cur_p[~np.isnan(cur_p)]
    series = [(k, "input", ref_f[k], cur_f[k]) for k in ref_f if k in cur_f] + [("probability", "output", r, c)]
    for statistic, kind, a, b in series:
        value = psi(a, b)
        checks.append(
            {
                "statistic": statistic,
                "kind": kind,
                "psi": round(value, 4),
                "ks_p": round(ks_p(a, b), 4),
                "reference_mean": round(float(a.mean()), 4),
                "current_mean": round(float(b.mean()), 4) if len(b) else None,
                "status": psi_level(value),
            }
        )
    shares = [("share predicted as disaster", r >= threshold, c >= threshold)]
    if band:
        shares.append(("share in the uncertainty band", (r >= band[0]) & (r <= band[1]), (c >= band[0]) & (c <= band[1])))
    for statistic, a_flags, b_flags in shares:
        diff = float(b_flags.mean() - a_flags.mean()) if len(b_flags) else float("nan")
        checks.append(
            {
                "statistic": statistic,
                "kind": "output",
                "difference": round(diff, 4),
                "reference_mean": round(float(a_flags.mean()), 4),
                "current_mean": round(float(b_flags.mean()), 4) if len(b_flags) else None,
                "status": share_level(diff),
            }
        )
    statuses = {check["status"] for check in checks}
    overall = "alert" if "alert" in statuses else "watch" if "watch" in statuses else "stable"
    return {"batch": name, "n": int(len(c)), "rejected": int(np.isnan(cur_p).sum()), "status": overall, "checks": checks}


def drift_report(
    name: str,
    reference_texts: Sequence[str],
    reference_probabilities: np.ndarray,
    current_texts: Sequence[str],
    current_probabilities: np.ndarray,
    threshold: float,
    band: tuple[float, float] | None,
    vocabulary: Iterable[str] | None = None,
) -> dict[str, Any]:
    """The drift report of one batch; a batch smaller than MIN_WINDOW tweets is reported as too small to judge."""
    vocab = list(vocabulary) if vocabulary is not None else None
    if len(current_texts) < MIN_WINDOW:
        return {"batch": name, "n": len(current_texts), "status": "too small", "checks": [], "detail": f"fewer than {MIN_WINDOW} tweets"}
    report = compare(name, features(reference_texts, vocab), reference_probabilities, features(current_texts, vocab), current_probabilities, threshold, band)
    report["inputs"] = max(("stable", "watch", "alert").index(c["status"]) for c in report["checks"] if c["kind"] == "input")
    report["inputs"] = ("stable", "watch", "alert")[report["inputs"]]
    report["outputs"] = ("stable", "watch", "alert")[max(("stable", "watch", "alert").index(c["status"]) for c in report["checks"] if c["kind"] == "output")]
    return report


def escalate(statuses: Sequence[str]) -> list[str]:
    """Two consecutive watches (or a watch after an alert) escalate to an alert."""
    out: list[str] = []
    for i, status in enumerate(statuses):
        out.append("alert" if status == "watch" and i > 0 and statuses[i - 1] in ("watch", "alert") else status)
    return out


def wilson_lower_bound(successes: int, n: int, z: float = 1.6448536269514722) -> float:
    """One-sided 95% Wilson lower bound of a proportion (e.g. precision on a labelled sample)."""
    if n <= 0:
        return float("nan")
    p = successes / n
    denominator = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - margin) / denominator


def cusum(values: Sequence[float], target: float, slack: float = 0.02, limit: float = 0.30) -> int | None:
    """One-sided CUSUM for a fall below target: the index of the first alarm, or None."""
    total = 0.0
    for i, value in enumerate(values):
        total = max(0.0, total + (target - slack - value))
        if total > limit:
            return i
    return None


def operational_status(inputs: str, outputs: str, precision_alarm: bool | None = None) -> str:
    """Combine input drift, output drift and labelled precision into the action level."""
    if precision_alarm:
        return "alert: labelled precision has fallen"
    if inputs == "alert":
        return "alert: the tweets themselves have changed"
    if outputs == "alert":
        return "watch: possibly a real event (outputs moved, inputs stable)"
    if "watch" in (inputs, outputs):
        return "watch"
    return "stable"
