"""What the About tab shows: a plain-language summary built from results.json at start-up (nothing is typed by hand)."""

from __future__ import annotations

from typing import Any

SHOWN_METRICS = ("accuracy", "precision", "recall", "F1", "ROC-AUC", "PR-AUC", "MCC", "Brier", "ECE (10 bins)", "accuracy on automatic labels", "coverage of automatic labels")


def _pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def build_about(results: dict[str, Any], identity: dict[str, Any]) -> dict[str, Any]:
    """Curated, JSON-ready view of results.json for the About and limitations tab."""
    metrics = results["test_metrics"]
    counts = results["confusion_matrix"]["counts"]
    data, threshold, model = results["data"], results["threshold"], results["model"]
    status = [str(item["status"]) for item in results["acceptance_status"]]
    positives, negatives = results["confusion_matrix"]["positives"], results["confusion_matrix"]["negatives"]
    auto = metrics["accuracy on automatic labels"]
    limitations = [
        "The model reads English text only. Texts in other scripts, or with only emoji, symbols or links, " "cannot be judged and are always sent to a person.",
        f"{_pct(1 - metrics['coverage of automatic labels']['estimate'])} of the test tweets fall in the uncertain band and need a "
        f"person. The automatic labels were right {_pct(auto['estimate'])} of the time (95% interval {_pct(auto['ci95_low'])} to "
        f"{_pct(auto['ci95_high'])}), against {_pct(metrics['accuracy']['estimate'])} overall.",
        f"At the threshold {threshold['threshold']:.2f} the model missed {counts['fn']} of {positives} real disasters and raised "
        f"{counts['fp']} false alarms among {negatives} other tweets. The threshold weighs a miss "
        f"{threshold['cost_of_a_miss_over_a_false_alarm']:g} times as heavily as a false alarm.",
        f"It was trained on {data['train_rows']:,} tweets and tested on {data['test_rows']:,} tweets from one data set. " "Other kinds of text or other time periods may behave differently.",
        "It reads the tweet text only: no location, keyword, image or account information. Figurative language " '(for example "this mixtape is fire") is a known weakness.',
        "The highlighted words explain this model's arithmetic. They show what pushed the score, not what is true " "about the world.",
    ]
    return {
        "model": {"version": identity["model_version"], "estimator": model["estimator"], "calibration": model["calibration"], "selected_features": model["selected_features"], "input": model["input"]},
        "data": {"raw_rows": data["raw_rows"], "deduplicated_rows": data["deduplicated_rows"], "train_rows": data["train_rows"], "test_rows": data["test_rows"], "test_disasters": data["test_disasters"]},
        "decision": {"threshold": threshold["threshold"], "band_low": threshold["uncertain_band_low"], "band_high": threshold["uncertain_band_high"]},
        "metrics": [{"name": name, "estimate": metrics[name]["estimate"], "ci_low": metrics[name]["ci95_low"], "ci_high": metrics[name]["ci95_high"]} for name in SHOWN_METRICS],
        "confusion": counts,
        "acceptance": {"met": status.count("met"), "withdrawn": status.count("withdrawn"), "pending": len(status) - status.count("met") - status.count("withdrawn"), "total": len(status)},
        "limitations": limitations,
        "results_sha256": identity["results_sha256"],
    }
