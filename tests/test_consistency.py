"""The same answer however the question is asked: single or batch, any order, any batch size, any thread, any route (R-19, R-24)."""

from __future__ import annotations

import csv
import io
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

pytestmark = [pytest.mark.consistency, pytest.mark.req("R-24")]
TOL = 1e-9


def probs(predictor, texts):
    return np.array([p.probability for p in predictor.predict(texts)])


@pytest.fixture(scope="module")
def single(predictor, golden_texts):
    return {t: predictor.predict([t])[0].probability for t in golden_texts}


def test_single_equals_batch(predictor, golden_texts, single):
    assert probs(predictor, golden_texts).tolist() == [single[t] for t in golden_texts]


@pytest.mark.parametrize("order", ["reversed", "rotated", "interleaved"])
def test_order_does_not_change_any_answer(predictor, golden_texts, single, order):
    texts = {"reversed": golden_texts[::-1], "rotated": golden_texts[7:] + golden_texts[:7], "interleaved": golden_texts[::2] + golden_texts[1::2]}[order]
    assert np.allclose(probs(predictor, texts), [single[t] for t in texts], atol=TOL, rtol=0)


@pytest.mark.parametrize("size", [1, 7, 64, 1000])
def test_batch_sizes_agree_to_1e_9(predictor, golden_texts, single, size):
    texts = [golden_texts[i % len(golden_texts)] for i in range(size)]
    assert np.abs(probs(predictor, texts) - np.array([single[t] for t in texts])).max() < TOL


def test_repeated_calls_are_identical(predictor, golden_texts):
    first = probs(predictor, golden_texts)
    assert all(np.array_equal(first, probs(predictor, golden_texts)) for _ in range(3))


def test_duplicates_in_one_batch_get_one_answer(predictor, golden_texts):
    out = probs(predictor, [golden_texts[0]] * 5 + [golden_texts[1]] + [golden_texts[0]])
    assert len(set(out[[0, 1, 2, 3, 4, 6]])) == 1 and out[5] != out[0]


def test_a_rejected_row_does_not_change_its_neighbours(predictor, golden_texts, single):
    out = predictor.predict([golden_texts[0], None, golden_texts[1], "", golden_texts[2]], on_invalid="mark")
    assert [out[i].probability for i in (0, 2, 4)] == [single[golden_texts[i]] for i in (0, 1, 2)]


@pytest.mark.parametrize("a, b", [("WILDFIRE EVACUATION ORDERED", "wildfire evacuation ordered"), ("Flood Warning In Effect", "flood warning in effect"), ("  quiet day  ", "quiet day")])
def test_letter_case_and_outer_spaces_change_nothing(predictor, a, b):
    assert probs(predictor, [a])[0] == probs(predictor, [b])[0]


def test_score_model_input_equals_predict_for_clean_text(predictor, golden):
    cleaned = [t["cleaned"] for t in golden["tweets"]]
    assert predictor.score_model_input(cleaned).tolist() == probs(predictor, [t["text"] for t in golden["tweets"]]).tolist()


def test_label_and_band_follow_the_rule_for_every_probability(predictor, golden_texts):
    rule = predictor.pipeline.rule
    for p in predictor.predict(golden_texts):
        assert p.label == rule.label(p.probability) and p.band == rule.band(p.probability) and (p.decision == "automatic") == (p.band == "confident" and not p.review_reasons)


def test_threads_agree_with_the_main_thread(predictor, golden_texts):
    expected = probs(predictor, golden_texts).tolist()
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: probs(predictor, golden_texts).tolist(), range(16)))
    assert all(r == expected for r in results)


def test_the_api_returns_the_predictor_probability_exactly(client, predictor, golden_texts):
    for text in golden_texts[:25]:
        body = client.post("/predict", data=json.dumps({"text": text}), content_type="application/json").get_json()
        assert body["probability"] == predictor.predict([text])[0].probability


def test_the_batch_csv_carries_the_predictor_probabilities(client, predictor, golden_texts):
    buffer = io.StringIO(newline="")
    csv.writer(buffer).writerows([["text"], *[[t] for t in golden_texts]])
    r = client.post("/predict_batch", data={"file": (io.BytesIO(buffer.getvalue().encode()), "t.csv", "text/csv")}, content_type="multipart/form-data")
    rows = list(csv.DictReader(io.StringIO(r.get_data(as_text=True).lstrip("\ufeff"), newline="")))
    assert [float(x["probability"]) for x in rows] == probs(predictor, golden_texts).tolist()


def test_explain_agrees_with_predict(predictor, golden_texts):
    for text in golden_texts[:20]:
        prediction, explanation = predictor.explain(text)
        assert prediction.probability == predictor.predict([text])[0].probability and abs(explanation.probability - prediction.probability) < 1e-12


def test_the_explanation_adds_up_to_the_log_odds(predictor, golden_texts):
    for text in golden_texts[:20]:
        _, e = predictor.explain(text)
        assert abs(e.base + sum(w.contribution for w in e.words) - e.score) < 1e-9


def test_the_explanation_words_are_the_prepared_text(predictor, golden):
    for t in golden["tweets"][:20]:
        _, e = predictor.explain(t["text"])
        assert " ".join(w.text for w in e.words) == " ".join(t["cleaned"].split())
