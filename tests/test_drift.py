"""Drift monitoring (src/tweetclf/drift.py): hand-checked statistics, the rules, and detection on simulated drift."""

from __future__ import annotations

import json
import random

import numpy as np
import pytest

from conftest import ROOT
from tweetclf import drift

pytestmark = [pytest.mark.unit, pytest.mark.req("R-17")]  # Scalable, real-time processing
THRESHOLD, BAND = 0.42, (0.10666666666666667, 0.7366666666666667)


@pytest.fixture(scope="module")
def pool() -> list[str]:
    rows = json.loads((ROOT / "reports" / "reload_reference.json").read_text(encoding="utf-8"))["rows"]
    return [str(r["text"]) for r in rows if str(r.get("text", "")).strip()]


@pytest.fixture(scope="module")
def scores(pool: list[str]) -> np.ndarray:
    return np.random.default_rng(7).beta(2, 3, size=len(pool))


def split(pool: list[str], scores: np.ndarray, seed: int, size: int = 500):
    order = np.random.default_rng(seed).permutation(len(pool))
    a, b = order[:size], order[size : 2 * size]
    return [pool[i] for i in a], scores[a], [pool[i] for i in b], scores[b]


def report(ref_t, ref_p, cur_t, cur_p, vocabulary=None):
    return drift.drift_report("batch", ref_t, ref_p, cur_t, cur_p, THRESHOLD, BAND, vocabulary)


# ---------------------------------------------------------------- statistics checked by hand
def test_psi_matches_the_hand_calculation():
    reference = np.array([0.0] * 50 + [1.0] * 50)
    current = np.array([0.0] * 80 + [1.0] * 20)
    # (0.8 - 0.5) ln(0.8 / 0.5) + (0.2 - 0.5) ln(0.2 / 0.5) = 0.1410 + 0.2749
    assert drift.psi(reference, current) == pytest.approx(0.41588830833596724, rel=1e-9)


def test_psi_is_zero_for_identical_samples_and_nan_for_an_empty_one():
    sample = np.random.default_rng(0).normal(size=1000)
    assert drift.psi(sample, sample) == pytest.approx(0.0, abs=1e-12)
    assert np.isnan(drift.psi(sample, np.array([])))


def test_ks_p_is_one_for_identical_samples_and_tiny_for_shifted_ones():
    rng = np.random.default_rng(1)
    a = rng.normal(size=800)
    assert drift.ks_p(a, a) == 1.0
    assert drift.ks_p(a, rng.normal(loc=1.0, size=800)) < 1e-6


def test_wilson_lower_bound_matches_the_hand_calculation():
    # p = 0.8, n = 200, z = 1.6449: (0.8068 - 0.0470) / 1.0135
    assert drift.wilson_lower_bound(160, 200) == pytest.approx(0.7496107366528738, rel=1e-9)
    assert drift.wilson_lower_bound(200, 200) < 1.0 and np.isnan(drift.wilson_lower_bound(0, 0))


def test_cusum_raises_on_the_second_bad_week_and_never_on_a_steady_series():
    weeks = [0.80] * 10 + [0.60] * 5
    assert drift.cusum(weeks, target=0.80) == 11
    assert drift.cusum([0.80] * 30, target=0.80) is None


def test_levels_follow_the_effect_size_thresholds():
    assert [drift.psi_level(v) for v in (0.05, 0.10, 0.2, 0.26)] == ["stable", "stable", "watch", "alert"]
    assert [drift.share_level(v) for v in (0.04, -0.07, 0.11)] == ["stable", "watch", "alert"]


def test_two_consecutive_watches_escalate():
    assert drift.escalate(["stable", "watch", "watch", "stable", "watch"]) == ["stable", "watch", "alert", "stable", "watch"]
    assert drift.escalate(["alert", "watch"]) == ["alert", "alert"]


def test_operational_status_separates_a_real_event_from_drift():
    assert drift.operational_status("stable", "alert").startswith("watch: possibly a real event")
    assert drift.operational_status("alert", "stable").startswith("alert: the tweets")
    assert drift.operational_status("stable", "stable", precision_alarm=True).startswith("alert: labelled precision")
    assert drift.operational_status("stable", "watch") == "watch" and drift.operational_status("stable", "stable") == "stable"


def test_new_input_features_are_measured_correctly():
    f = drift.features(["", "हिंदी text", "hello world"], vocabulary=["hello"])
    assert list(f["empty"]) == [1.0, 0.0, 0.0]
    assert f["non_latin_letters"][1] > 0.3 and f["non_latin_letters"][2] == 0.0
    assert f["unseen_words"][2] == 0.5


def test_a_small_batch_is_not_judged(pool, scores):
    ref_t, ref_p, cur_t, cur_p = split(pool, scores, 1)
    small = report(ref_t, ref_p, cur_t[:50], cur_p[:50])
    assert small["status"] == "too small" and small["checks"] == []


# ---------------------------------------------------------------- detection on simulated drift
def test_same_distribution_false_alarm_rate_is_at_most_five_percent(pool, scores):
    alarms = sum(report(*split(pool, scores, seed))["status"] == "alert" for seed in range(200))
    assert alarms / 200 <= 0.05, f"{alarms} false alarms in 200 same-distribution batches"


def test_injected_slang_raises_an_alert(pool, scores):
    ref_t, ref_p, cur_t, cur_p = split(pool, scores, 2)
    rng = random.Random(2)
    slang = [t + " " + " ".join(rng.sample(["lol", "omg", "smh", "fr", "ngl", "tbh", "rn", "fam"], 4)) for t in cur_t]
    vocabulary = {w for t in ref_t for w in drift.TOKEN.findall(t.lower())}
    result = report(ref_t, ref_p, slang, cur_p, vocabulary)
    assert result["status"] == "alert" and result["inputs"] == "alert"
    assert next(c for c in result["checks"] if c["statistic"] == "unseen_words")["status"] == "alert"


def test_a_topic_shift_raises_an_alert(pool, scores):
    ref_t, ref_p, _, _ = split(pool, scores, 3)
    rng = np.random.default_rng(3)
    teams, verbs = ["United", "City", "Rovers", "Athletic"], ["won", "drew", "lost", "dominated"]
    sport = [f"Great match tonight, {teams[i % 4]} {verbs[(i // 4) % 4]} in the final minutes" for i in range(500)]
    result = report(ref_t, ref_p, sport, rng.beta(1, 8, size=500))
    assert result["status"] == "alert" and result["inputs"] == "alert" and result["outputs"] == "alert"


def test_character_noise_raises_an_alert(pool, scores):
    ref_t, ref_p, cur_t, cur_p = split(pool, scores, 4)
    rng = random.Random(4)
    noisy = ["".join(ch if rng.random() > 0.25 else rng.choice("0123456789XYZ") for ch in t) for t in cur_t]
    assert report(ref_t, ref_p, noisy, cur_p)["status"] == "alert"


def test_a_shift_in_the_output_alone_is_a_watch_for_a_possible_real_event(pool, scores):
    ref_t, ref_p, cur_t, _ = split(pool, scores, 5)
    result = report(ref_t, ref_p, cur_t, np.random.default_rng(5).beta(5, 2, size=len(cur_t)))
    assert result["inputs"] == "stable" and result["outputs"] == "alert"
    assert drift.operational_status(result["inputs"], result["outputs"]).startswith("watch: possibly a real event")


def test_a_clean_batch_is_stable_or_watch(pool, scores):
    assert report(*split(pool, scores, 6))["status"] in ("stable", "watch")


def test_the_report_has_every_statistic(pool, scores):
    result = report(*split(pool, scores, 7), vocabulary=["the", "a"])
    names = {c["statistic"] for c in result["checks"]}
    assert {"characters", "words", "has_link", "hashtags", "mentions", "empty", "non_latin_letters", "unseen_words", "probability", "share predicted as disaster", "share in the uncertainty band"} <= names
