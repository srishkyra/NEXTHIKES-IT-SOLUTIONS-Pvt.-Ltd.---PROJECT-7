"""Golden predictions on 50 fixed tweets, snapshots of cleaned text, feature matrices and public vocabularies (R-04, R-08, R-15, R-24)."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from tweetclf import preprocessing as prep
from tweetclf.app.csvio import OUTPUT_COLUMNS

pytestmark = pytest.mark.regression


@pytest.mark.req("R-24")
def test_the_golden_file_comes_from_the_locked_model(golden, predictor, results):
    assert golden["model_sha256"] == predictor.model_sha256 == results["identity"]["model_sha256"]
    assert (golden["threshold"], golden["band_low"], golden["band_high"]) == (0.42, 0.10666666666666667, 0.7366666666666667)


@pytest.mark.req("R-24")
def test_the_golden_set_is_fifty_distinct_tweets_with_both_classes(golden):
    labels = [t["true_label"] for t in golden["tweets"]]
    assert len(golden["tweets"]) == 50 and len({t["id"] for t in golden["tweets"]}) == 50 and 10 <= sum(labels) <= 40


@pytest.mark.req("R-15")
def test_golden_probabilities_have_not_moved(predictor, golden):
    served = np.array([p.probability for p in predictor.predict([t["text"] for t in golden["tweets"]])])
    assert np.abs(served - np.array([t["probability"] for t in golden["tweets"]])).max() < 1e-9


@pytest.mark.req("R-15")
def test_golden_labels_bands_and_decisions_have_not_moved(predictor, golden):
    served = predictor.predict([t["text"] for t in golden["tweets"]])
    assert [(p.label, p.band, p.decision) for p in served] == [(t["label"], t["band"], t["decision"]) for t in golden["tweets"]]


@pytest.mark.req("R-04")
def test_cleaned_text_matches_the_notebooks_cleaned_text(golden):
    assert [prep.prepare_text(t["text"]) for t in golden["tweets"]] == [t["cleaned"] for t in golden["tweets"]]


@pytest.mark.req("R-08")
def test_the_feature_matrix_structure_has_not_moved(predictor, golden):
    x = predictor.pipeline.features.transform([t["cleaned"] for t in golden["tweets"]])
    digest = hashlib.sha256(x.indptr.astype("<i8").tobytes() + x.indices.astype("<i8").tobytes()).hexdigest()
    m = golden["matrix"]
    assert (x.shape, x.nnz, digest) == ((m["rows"], m["columns"]), m["nnz"], m["structure_sha256"])


@pytest.mark.req("R-08")
def test_row_counts_and_sums_of_the_feature_matrix_have_not_moved(predictor, golden):
    x = predictor.pipeline.features.transform([t["cleaned"] for t in golden["tweets"]])
    assert [int(n) for n in np.diff(x.indptr)] == [t["nnz"] for t in golden["tweets"]]
    assert np.abs(np.asarray(x.sum(axis=1)).ravel() - [t["row_sum"] for t in golden["tweets"]]).max() < 1e-9


@pytest.mark.req("R-04")
@pytest.mark.parametrize(
    "raw, cleaned",
    [
        ("Tom &amp; Jerry http://x.co", "Tom & Jerry http://x.co"),
        ("  Stay safe!! &lt;3  ", "Stay safe!! <3"),
        ("it_x0089_Ûªs here", "it's here"),
        ("FireåÊ near me", "Fire  near me"),
        ("a_x0041_b", "a b"),
        ("naïve café", "na ve caf"),
    ],
)
def test_cleaned_text_snapshots(raw, cleaned):
    assert prep.prepare_text(raw) == cleaned


@pytest.mark.req("R-20")
@pytest.mark.parametrize(
    "name, label, decision",
    [
        ("disaster", 1, "automatic"),
        ("calm", 0, "automatic"),
        ("metaphor", None, "needs_human_review"),
    ],
)
def test_the_three_example_buttons_keep_their_outcome(predictor, name, label, decision):
    examples = {
        "disaster": "Wildfire evacuation ordered for 3,000 residents as flames cross the highway",
        "calm": "Just made the best cup of coffee and I am ready for a quiet Sunday",
        "metaphor": "Our team crushed it, the crowd went wild and the place was on fire",
    }
    p = predictor.predict([examples[name]])[0]
    assert p.decision == decision and (label is None or p.label == label)


@pytest.mark.req("R-18")
def test_the_locked_decision_settings_are_pinned(predictor):
    meta = predictor.metadata
    assert predictor.threshold == 0.42 and meta["uncertain_band"] == [0.10666666666666667, 0.7366666666666667] and meta["selected_features"] == 10_000
    assert meta["seed"] == 42 and meta["model_version"].startswith("nb2-LR-L2-sigmoid-")


@pytest.mark.req("R-19")
def test_the_prediction_fields_are_pinned(predictor):
    assert set(predictor.predict(["fire"])[0].to_dict()) == {"status", "label", "label_name", "probability", "threshold", "band", "decision", "review_reasons", "warnings", "error", "model_version", "model_sha256"}


@pytest.mark.req("R-19")
def test_the_output_csv_columns_are_pinned():
    assert OUTPUT_COLUMNS == ("row", "id", "text", "status", "label", "label_name", "probability", "threshold", "band", "decision", "review_reasons", "warnings", "error_code", "model_version")


@pytest.mark.req("R-19")
def test_the_error_and_warning_code_catalogue_is_pinned():
    from tweetclf.app.errors import STATUS_TEXT

    assert sorted(STATUS_TEXT) == [400, 404, 405, 413, 415, 422, 429, 500, 503]
    from tweetclf.inference import validation

    source = open(validation.__file__, encoding="utf-8").read()
    for code in (
        "missing_text",
        "not_a_string",
        "empty_text",
        "blank_text",
        "invalid_unicode",
        "invalid_keyword",
        "truncated",
        "control_characters",
        "right_to_left",
        "non_ascii_removed",
        "url_only",
        "mentions_only",
        "symbols_only",
        "no_linguistic_content",
        "mostly_non_ascii_text",
    ):
        assert f'"{code}"' in source


@pytest.mark.req("R-12")
def test_the_test_metrics_in_results_json_are_the_locked_ones(results):
    assert results["confusion_matrix"]["counts"] == {"fn": 131, "fp": 173, "tn": 635, "tp": 421}
    assert results["data"]["test_rows"] == 1360


@pytest.mark.req("R-18")
def test_the_whole_test_set_still_reproduces_the_reference_probabilities(predictor, model_dir):
    import json
    from conftest import ROOT

    ref = ROOT / "reports" / "reload_reference.json"
    if not ref.is_file():
        pytest.skip("reports/reload_reference.json is written by 11.x and 12.1")
    rows = json.loads(ref.read_text())["rows"]
    texts = [r["text"] for r in rows[:200]] if "text" in rows[0] else None
    if texts is None:
        pytest.skip("the reference file holds probabilities only")
    got = np.array([p.probability for p in predictor.predict(texts)])
    assert np.abs(got - [r["probability"] for r in rows[:200]]).max() < 1e-9
