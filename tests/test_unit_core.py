"""Features, decision rule, hashing, configuration, rate limiter, drift functions and metric identities (R-08, R-12, R-24)."""

from __future__ import annotations

import hashlib
import math

import numpy as np
import pytest

from tweetclf import io as tio
from tweetclf.app.about import SHOWN_METRICS, build_about
from tweetclf.app.config import AppConfig, ConfigError
from tweetclf.app.csvio import sanitize_cell
from tweetclf.app.security import RateLimiter
from tweetclf.inference import drift
from tweetclf.models import LABEL_NAMES, DecisionRule
from tweetclf.train import DEFAULT_CONFIG

pytestmark = pytest.mark.unit


# ------------------------------------------------------------------ features and vectorisers (R-08)
@pytest.mark.req("R-08")
def test_selected_feature_count_matches_the_locked_model(predictor):
    assert predictor.pipeline.features.n_features == 10_000 == predictor.metadata["selected_features"]


@pytest.mark.req("R-08")
def test_feature_names_are_prefixed_and_unique(predictor):
    names = predictor.pipeline.features.feature_names()
    assert len(names) == len(set(names)) == 10_000 and all(n[:2] in ("w:", "c:") for n in names)


@pytest.mark.req("R-08")
def test_vectoriser_settings_are_the_locked_ones(predictor):
    word, char = predictor.pipeline.features.word_vectorizer, predictor.pipeline.features.char_vectorizer
    assert (word.analyzer, word.min_df, word.max_df, word.ngram_range) == ("word", 5, 0.5, (1, 1))
    assert (char.analyzer, char.min_df, char.ngram_range, char.sublinear_tf) == ("char_wb", 2, (2, 5), True)


@pytest.mark.req("R-08")
def test_an_unknown_text_gives_a_zero_row(predictor):
    row = predictor.pipeline.features.transform(["zzqqxx"])
    assert row.shape == (1, 10_000) and row.nnz == 0


@pytest.mark.req("R-08")
def test_transform_keeps_the_row_order(predictor):
    f = predictor.pipeline.features
    both = f.transform(["wildfire evacuation", "quiet sunday coffee"])
    assert (both[0] != f.transform(["wildfire evacuation"])).nnz == 0 and (both[1] != f.transform(["quiet sunday coffee"])).nnz == 0


# ------------------------------------------------------------------ decision rule and labels (R-06)
@pytest.mark.req("R-06")
def test_label_names():
    assert LABEL_NAMES == {0: "not a disaster", 1: "disaster"}


@pytest.mark.req("R-06")
@pytest.mark.parametrize("p, label", [(0.0, 0), (0.4199999, 0), (0.42, 1), (1.0, 1)])
def test_label_threshold_is_inclusive(p, label):
    assert DecisionRule(0.42, 0.1, 0.7).label(p) == label


@pytest.mark.req("R-06")
@pytest.mark.parametrize("p, band", [(0.0999, "confident"), (0.1, "uncertain"), (0.7, "uncertain"), (0.7001, "confident"), (1.0, "confident")])
def test_band_edges_belong_to_the_uncertain_range(p, band):
    assert DecisionRule(0.42, 0.1, 0.7).band(p) == band


@pytest.mark.req("R-06")
@pytest.mark.parametrize("args", [(0.4, 0.8, 0.2), (-0.1, 0.1, 0.7), (0.5, 0.1, 1.1), (1.2, 0.1, 0.7)])
def test_an_inconsistent_rule_is_refused(args):
    with pytest.raises(ValueError):
        DecisionRule(*args)


@pytest.mark.req("R-24")
def test_the_default_training_config_is_the_locked_one():
    c = DEFAULT_CONFIG
    assert (c.seed, c.select_k, c.C, c.calibration, c.inner_folds, c.threshold) == (42, 10_000, 1.0, "sigmoid", 3, 0.42)
    assert (c.band_low, c.band_high) == (0.10666666666666667, 0.7366666666666667)


# ------------------------------------------------------------------ hashing known-answer vectors, files and versions (R-24)
@pytest.mark.req("R-24")
@pytest.mark.parametrize(
    "data, digest",
    [
        (b"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
        (b"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
        (b"The quick brown fox jumps over the lazy dog", "d7a8fbb307d7809469ca9abcb0082e4f8d5651e46d3cdb762d02d0bf37c9e592"),
    ],
)
def test_sha256_known_answers(data, digest):
    assert tio.sha256_bytes(data) == digest


@pytest.mark.req("R-24")
def test_sha256_file_equals_sha256_bytes_over_several_blocks(tmp_path):
    data = bytes(range(256)) * 9000  # about 2.3 MB: more than one 1 MiB block
    f = tmp_path / "big.bin"
    f.write_bytes(data)
    assert tio.sha256_file(f) == hashlib.sha256(data).hexdigest()


@pytest.mark.req("R-24")
def test_write_json_is_sorted_newline_terminated_and_refuses_nan(tmp_path):
    f = tmp_path / "d.json"
    tio.write_json(f, {"b": 1, "a": [1.5, None]})
    assert f.read_text() == '{\n  "a": [\n    1.5,\n    null\n  ],\n  "b": 1\n}\n'
    with pytest.raises(ValueError):
        tio.write_json(f, {"x": float("nan")})
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.req("R-24")
def test_read_json_refuses_a_list(tmp_path):
    f = tmp_path / "l.json"
    f.write_text("[1, 2]")
    with pytest.raises(ValueError):
        tio.read_json(f)


@pytest.mark.req("R-24")
def test_version_mismatches_compares_python_on_major_minor_only():
    now = tio.library_versions()
    same_minor = ".".join(now["python"].split(".")[:2]) + ".99"
    assert tio.version_mismatches({"python": same_minor, "numpy": now["numpy"]}) == []
    assert tio.version_mismatches({"numpy": "0.0.1"})[0].startswith("numpy: model exported with 0.0.1")
    assert tio.version_mismatches({"not-installed-library": "1"}) == []


# ------------------------------------------------------------------ configuration (R-24)
@pytest.mark.req("R-24")
def test_config_defaults():
    c = AppConfig.from_env({})
    assert (c.max_text_chars, c.max_json_bytes, c.max_upload_bytes, c.max_batch_rows) == (10_000, 262_144, 1_048_576, 2_000)
    assert c.rate_limit == (60, 60) and c.batch_rate_limit == (6, 60) and not c.trust_proxy and c.log_level == "INFO"


@pytest.mark.req("R-24")
@pytest.mark.parametrize(
    "env",
    [
        {"TWEETCLF_MAX_BATCH_ROWS": "abc"},
        {"TWEETCLF_MAX_BATCH_ROWS": "0"},
        {"TWEETCLF_RATE_LIMIT": "0/60"},
        {"TWEETCLF_TRUST_PROXY": "maybe"},
        {"TWEETCLF_LOG_LEVEL": "LOUD"},
        {"TWEETCLF_EXPECTED_SHA256": "A" * 64},
    ],
)
def test_config_refuses_bad_values(env):
    with pytest.raises(ConfigError):
        AppConfig.from_env(env)


@pytest.mark.req("R-24")
def test_config_reads_good_values():
    c = AppConfig.from_env({"TWEETCLF_MAX_BATCH_ROWS": "5", "TWEETCLF_RATE_LIMIT": "off", "TWEETCLF_BATCH_RATE_LIMIT": "2/10", "TWEETCLF_TRUST_PROXY": "yes", "TWEETCLF_LOG_LEVEL": "warning", "TWEETCLF_EXPECTED_SHA256": "a" * 64})
    assert (c.max_batch_rows, c.rate_limit, c.batch_rate_limit, c.trust_proxy, c.log_level, c.expected_sha256) == (5, None, (2, 10), True, "WARNING", "a" * 64)


# ------------------------------------------------------------------ rate limiter and formula guard (R-19, R-24)
@pytest.mark.req("R-19")
def test_rate_limiter_allows_the_limit_then_refuses_with_a_wait():
    r = RateLimiter(2, 10.0)
    assert r.check("a", now=0.0) == (True, 0.0) and r.check("a", now=1.0) == (True, 0.0)
    allowed, wait = r.check("a", now=2.0)
    assert not allowed and wait == pytest.approx(8.0)


@pytest.mark.req("R-19")
def test_rate_limiter_forgets_old_hits_and_keeps_clients_apart():
    r = RateLimiter(1, 10.0)
    assert r.check("a", now=0.0)[0] and not r.check("a", now=9.9)[0] and r.check("a", now=10.0)[0] and r.check("b", now=0.0)[0]


@pytest.mark.req("R-19")
def test_rate_limiter_bounds_the_number_of_clients():
    r = RateLimiter(1, 10.0, max_clients=3)
    for i in range(10):
        r.check(f"c{i}", now=0.0)
    assert len(r._hits) == 3


@pytest.mark.req("R-24")
@pytest.mark.parametrize("value, expected", [("=1+1", "'=1+1"), ("@sum", "'@sum"), (" =x", "' =x"), ("\tx", "'\tx"), ("normal", "normal"), (None, "")])
def test_sanitize_cell(value, expected):
    assert sanitize_cell(value) == expected


# ------------------------------------------------------------------ drift functions against hand calculations (R-24)
@pytest.mark.req("R-24")
def test_psi_of_identical_histograms_is_zero():
    assert drift.psi_from_counts([10, 20, 30], [10, 20, 30]) == 0.0


@pytest.mark.req("R-24")
def test_psi_hand_calculation():
    expected = (0.25 - 0.5) * math.log(0.25 / 0.5) + (0.75 - 0.5) * math.log(0.75 / 0.5)
    assert drift.psi_from_counts([50, 50], [25, 75]) == pytest.approx(expected, abs=1e-12)


@pytest.mark.req("R-24")
@pytest.mark.parametrize(
    "ref, cur, expected",
    [
        ([1, 1], [2, 0], (1.0 - 0.5) * math.log(1.0 / 0.5) + (1e-4 - 0.5) * math.log(1e-4 / 0.5)),  # an empty bin in the current sample
        ([2, 0], [1, 1], (0.5 - 1.0) * math.log(0.5 / 1.0) + (0.5 - 1e-4) * math.log(0.5 / 1e-4)),  # an empty bin in the reference
    ],
)
def test_psi_floors_empty_bins(ref, cur, expected):
    assert drift.psi_from_counts(ref, cur) == pytest.approx(expected, abs=1e-12)


@pytest.mark.req("R-24")
@pytest.mark.parametrize("ref, cur", [([1, 2], [1, 2, 3]), ([0, 0], [1, 1])])
def test_psi_refuses_bad_histograms(ref, cur):
    with pytest.raises(ValueError):
        drift.psi_from_counts(ref, cur)


@pytest.mark.req("R-24")
def test_psi_of_a_sample_against_itself_is_zero_and_grows_with_a_shift():
    x = np.arange(1000, dtype=float)
    assert drift.psi(x, x) == 0.0 and drift.psi(x, x + 500) > 0.25


@pytest.mark.req("R-24")
@pytest.mark.parametrize("a, b, d", [([1, 2, 3], [1, 2, 3], 0.0), ([1, 2, 3], [4, 5, 6], 1.0), ([1, 2, 3, 4], [3, 4, 5, 6], 0.5)])
def test_ks_statistic_hand_values(a, b, d):
    assert drift.ks_statistic(a, b) == pytest.approx(d)


@pytest.mark.req("R-10")
def test_text_profile_hand_values():
    prof = drift.text_profile(["fire http://x.co #a @b", "calm day"])
    assert prof["n_chars"].tolist() == [22.0, 8.0] and prof["n_words"].tolist() == [6.0, 2.0]
    assert prof["has_url"].tolist() == [1.0, 0.0] and prof["has_hashtag"].tolist() == [1.0, 0.0] and prof["has_mention"].tolist() == [1.0, 0.0]


# ------------------------------------------------------------------ metric identities on results.json (R-12)
def _cm(results):
    c = results["confusion_matrix"]["counts"]
    return c["tp"], c["tn"], c["fp"], c["fn"]


@pytest.mark.req("R-12")
def test_confusion_counts_add_up_to_the_test_rows(results):
    tp, tn, fp, fn = _cm(results)
    assert tp + tn + fp + fn == results["data"]["test_rows"] and tp + fn == results["confusion_matrix"]["positives"] and tn + fp == results["confusion_matrix"]["negatives"]


@pytest.mark.req("R-12")
@pytest.mark.parametrize("name", ["accuracy", "precision", "recall", "F1", "MCC"])
def test_reported_metric_equals_its_hand_formula(results, name):
    tp, tn, fp, fn = _cm(results)
    formula = {"accuracy": (tp + tn) / (tp + tn + fp + fn), "precision": tp / (tp + fp), "recall": tp / (tp + fn), "F1": 2 * tp / (2 * tp + fp + fn), "MCC": (tp * tn - fp * fn) / math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))}[name]
    assert results["test_metrics"][name]["estimate"] == pytest.approx(formula, rel=1e-9)


@pytest.mark.req("R-12")
def test_every_interval_contains_its_estimate(results):
    for name, m in results["test_metrics"].items():
        assert m["ci95_low"] <= m["estimate"] <= m["ci95_high"], name


@pytest.mark.req("R-12")
def test_about_view_quotes_the_real_counts(results):
    about = build_about(results, {"model_version": "v", "results_sha256": "h"})
    tp, tn, fp, fn = _cm(results)
    assert [m["name"] for m in about["metrics"]] == list(SHOWN_METRICS) and about["confusion"] == results["confusion_matrix"]["counts"]
    assert any(f"{fn} of {tp + fn}" in s and f"{fp} false alarms" in s for s in about["limitations"]) and len(about["limitations"]) == 6
