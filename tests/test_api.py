"""The HTTP routes: /, /health, /version, /about, /predict, /explain, /predict_batch, errors and rate limits (R-19)."""

from __future__ import annotations

import csv
import io
import json

import pytest

from conftest import build_client

pytestmark = [pytest.mark.api, pytest.mark.req("R-19")]
FIRE = "Wildfire evacuation ordered for 3,000 residents as flames cross the highway"


def post(client, path, body, **kw):
    return client.post(path, data=json.dumps(body), content_type="application/json", **kw)


def error_of(response):
    body = response.get_json()
    assert set(body) == {"error"} and {"status", "code", "message", "request_id"} <= set(body["error"])
    assert body["error"]["status"] == response.status_code
    return body["error"]


# ------------------------------------------------------------------ the read-only routes
def test_the_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and r.mimetype == "text/html" and "Disaster tweet classifier" in r.get_data(as_text=True)


def test_health_reports_the_model_that_is_loaded(client, results):
    r = client.get("/health")
    body = r.get_json()
    assert r.status_code == 200 and body["status"] == "ok" and body["model_matches_results"] is True
    assert body["model_version"] == results["identity"]["model_version"] and body["model_sha256"] == results["identity"]["model_sha256"]


def test_version_lists_the_decision_rule(client, results):
    body = client.get("/version").get_json()
    assert body["threshold"] == results["threshold"]["threshold"] and body["uncertain_band"] == [results["threshold"]["uncertain_band_low"], results["threshold"]["uncertain_band_high"]]
    assert {"package_version", "schema_version", "model_version", "python", "scikit_learn"} <= set(body)


def test_about_reads_results_json(client, results):
    body = client.get("/about").get_json()
    assert len(body["metrics"]) == 11 and body["results_sha256"] and body["limits"]["max_batch_rows"] == 2000
    assert body["decision"]["threshold"] == results["threshold"]["threshold"]


@pytest.mark.parametrize("path", ["/health", "/predict", "/predict_batch"])
def test_wrong_method_gets_a_json_405_with_allow(client, path):
    r = client.put(path)
    assert r.status_code == 405 and error_of(r)["code"] == "method_not_allowed" and r.headers["Allow"]


@pytest.mark.parametrize("path", ["/nothing", "/static/missing.js"])
def test_unknown_paths_get_a_json_404(client, path):
    r = client.get(path)
    assert r.status_code == 404 and error_of(r)["code"] == "not_found"


# ------------------------------------------------------------------ /predict
def test_predict_returns_the_prediction_fields(client, results):
    r = post(client, "/predict", {"text": FIRE})
    b = r.get_json()
    assert r.status_code == 200 and r.mimetype == "application/json" and b["status"] == "ok" and 0.0 <= b["probability"] <= 1.0
    assert b["label"] == int(b["probability"] >= b["threshold"]) and b["label_name"] in ("disaster", "not a disaster")
    assert b["band"] in ("confident", "uncertain") and b["model_sha256"] == results["identity"]["model_sha256"] and b["error"] is None


def test_the_request_id_is_in_the_header_and_the_body_and_is_new_each_time(client):
    ids = []
    for _ in range(5):
        r = post(client, "/predict", {"text": FIRE})
        assert r.headers["X-Request-ID"] == r.get_json()["request_id"]
        ids.append(r.headers["X-Request-ID"])
    assert len(set(ids)) == 5


def test_predict_accepts_a_keyword_and_ignores_it(client):
    assert post(client, "/predict", {"text": FIRE, "keyword": "wildfire"}).get_json()["probability"] == post(client, "/predict", {"text": FIRE}).get_json()["probability"]


BAD_BODIES = [
    ({}, 422, "missing_text"),
    ({"text": None}, 422, "missing_text"),
    ({"text": 5}, 422, "not_a_string"),
    ({"text": ""}, 422, "empty_text"),
    ({"text": "   "}, 422, "blank_text"),
    ({"text": "x", "keyword": 5}, 422, "invalid_keyword"),
    ({"text": "x", "other": 1}, 422, "unknown_field"),
    (["x"], 422, "invalid_body"),
    ("x", 422, "invalid_body"),
]


@pytest.mark.parametrize("body, status, code", BAD_BODIES)
def test_bad_json_bodies_are_refused_with_one_error_shape(client, body, status, code):
    r = post(client, "/predict", body)
    assert r.status_code == status and error_of(r)["code"] == code


def test_explain_refuses_the_same_bodies_in_the_same_way(client):
    for body, status, code in BAD_BODIES:
        r = post(client, "/explain", body)
        assert r.status_code == status and error_of(r)["code"] == code


@pytest.mark.parametrize("path", ["/predict", "/explain"])
def test_bad_transport_is_refused(client, path):
    assert error_of(client.post(path, data="x", content_type="text/plain"))["code"] == "unsupported_media_type"
    assert error_of(client.post(path, data="{", content_type="application/json"))["code"] == "malformed_json"
    big = client.post(path, data=json.dumps({"text": "a" * 300_000}), content_type="application/json")
    assert big.status_code == 413 and error_of(big)["code"] == "payload_too_large"
    assert client.post(path, data="", content_type="application/json").status_code == 400


def test_a_long_text_is_truncated_not_rejected(client):
    b = post(client, "/predict", {"text": "fire " * 3000}).get_json()
    assert b["status"] == "ok" and "truncated" in [w["code"] for w in b["warnings"]]


def test_an_unexpected_failure_becomes_a_clean_500(client, predictor, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("secret path /home/someone/model.joblib")

    monkeypatch.setattr(predictor, "predict", boom)
    r = post(client, "/predict", {"text": FIRE})
    text = r.get_data(as_text=True)
    assert r.status_code == 500 and error_of(r)["code"] == "internal_error" and "secret path" not in text and "Traceback" not in text


# ------------------------------------------------------------------ /explain
def test_explain_extends_predict(client, predictor):
    r = post(client, "/explain", {"text": FIRE})
    b = r.get_json()
    p = predictor.predict([FIRE])[0]
    assert r.status_code == 200 and b["probability"] == p.probability and b["label"] == p.label
    e = b["explanation"]
    assert e["unit"] == "log-odds" and e["band_low"] == predictor.pipeline.rule.band_low and len(e["words"]) == len(FIRE.split())
    assert e["top_disaster"] and all(w["contribution"] > 0 for w in e["top_disaster"]) and all(w["contribution"] < 0 for w in e["top_not_disaster"])


def test_explain_text_as_read_is_the_prepared_text(client):
    assert post(client, "/explain", {"text": "  café fire  "}).get_json()["explanation"]["text_as_read"] == "caf  fire"


# ------------------------------------------------------------------ /predict_batch
def _rows(response):
    return list(csv.DictReader(io.StringIO(response.get_data(as_text=True).lstrip("\ufeff"), newline="")))


def test_batch_returns_one_line_per_row_with_a_byte_order_mark(client, csv_upload):
    r = client.post("/predict_batch", data=csv_upload("id,text\n1,Forest fire near the town\n2,I love this song\n"), content_type="multipart/form-data")
    rows = _rows(r)
    assert r.status_code == 200 and r.mimetype == "text/csv" and r.data.startswith(b"\xef\xbb\xbf") and 'filename="predictions.csv"' in r.headers["Content-Disposition"]
    assert [x["row"] for x in rows] == ["1", "2"] and [x["id"] for x in rows] == ["1", "2"] and all(x["model_version"] for x in rows)


def test_batch_marks_a_bad_row_and_scores_the_others(client, csv_upload):
    rows = _rows(client.post("/predict_batch", data=csv_upload("text\nflood warning issued\n\n   \nquiet day\n"), content_type="multipart/form-data"))
    assert [x["row"] for x in rows] == ["1", "2", "3"] and rows[1]["status"] == "rejected" and rows[1]["error_code"] == "blank_text" and rows[0]["status"] == "ok"


@pytest.mark.parametrize(
    "kwargs, status, code",
    [
        ({"filename": "data.txt"}, 415, "unsupported_file_type"),
        ({"filename": "x.csv", "content_type": "image/png"}, 415, "unsupported_file_type"),
    ],
)
def test_batch_refuses_the_wrong_kind_of_file(client, csv_upload, kwargs, status, code):
    r = client.post("/predict_batch", data=csv_upload("text\nhi\n", **kwargs), content_type="multipart/form-data")
    assert r.status_code == status and error_of(r)["code"] == code


def test_batch_refuses_a_missing_file_and_a_non_multipart_request(client):
    assert error_of(client.post("/predict_batch", data={}, content_type="multipart/form-data"))["code"] == "missing_file"
    assert error_of(client.post("/predict_batch", json={"text": "x"}))["code"] == "unsupported_media_type"


def test_batch_row_limit_is_enforced(predictor, csv_upload):
    small = build_client(predictor, max_batch_rows=3)
    r = small.post("/predict_batch", data=csv_upload("text\n" + "fire\n" * 4), content_type="multipart/form-data")
    assert r.status_code == 422 and error_of(r)["code"] == "too_many_rows"


def test_batch_file_size_limit_is_enforced(predictor, csv_upload):
    small = build_client(predictor, max_upload_bytes=1024)
    r = small.post("/predict_batch", data=csv_upload("text\n" + "x" * 2000 + "\n"), content_type="multipart/form-data")
    assert r.status_code == 413 and error_of(r)["code"] in ("file_too_large", "payload_too_large")


# ------------------------------------------------------------------ rate limits
def test_the_single_limit_is_shared_by_predict_and_explain_and_sends_retry_after(predictor):
    limited = build_client(predictor, rate_limit=(2, 60))
    assert post(limited, "/predict", {"text": FIRE}).status_code == 200 and post(limited, "/explain", {"text": FIRE}).status_code == 200
    r = post(limited, "/predict", {"text": FIRE})
    assert r.status_code == 429 and error_of(r)["code"] == "rate_limited" and int(r.headers["Retry-After"]) >= 1
    assert limited.get("/health").status_code == 200 and limited.get("/about").status_code == 200


def test_the_batch_limit_is_separate_from_the_single_limit(predictor, csv_upload):
    limited = build_client(predictor, rate_limit=(1, 60), batch_rate_limit=(1, 60))
    assert post(limited, "/predict", {"text": FIRE}).status_code == 200
    assert limited.post("/predict_batch", data=csv_upload("text\nfire\n"), content_type="multipart/form-data").status_code == 200
    assert limited.post("/predict_batch", data=csv_upload("text\nfire\n"), content_type="multipart/form-data").status_code == 429
