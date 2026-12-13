"""Latency, throughput and memory against written budgets (R-17). Run on their own:  pytest -m perf

The budgets are deliberately generous so that a normal laptop passes; they exist to catch a slowdown of several times, a
memory leak or a quadratic loop, not to rank machines. Change a budget only with a recorded reason.
"""

from __future__ import annotations

import io
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from conftest import start_gunicorn, stop_gunicorn

pytestmark = [pytest.mark.perf, pytest.mark.req("R-17")]
BUDGET = {
    "single_predict_p95_ms": 100,
    "explain_p95_ms": 200,
    "batch_1000_seconds": 3.0,
    "throughput_texts_per_second": 200,
    "load_seconds": 10.0,
    "model_file_mb": 200,
    "api_predict_p95_ms": 100,
    "live_predict_p95_ms": 150,
    "live_health_p95_ms": 50,
    "upload_2000_rows_seconds": 5.0,
    "memory_growth_mb_over_10000_requests": 50,
    "late_vs_early_latency_ratio": 2.5,
    "long_text_ms": 500,
    "start_to_healthy_seconds": 30,
    "scaling_ratio_1000_vs_100": 15.0,
}


def timed_ms(fn, n):
    out = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t) * 1000)
    return np.array(out)


@pytest.fixture(scope="module")
def texts(golden_texts):
    return [golden_texts[i % len(golden_texts)] for i in range(3000)]


def test_single_predict_latency(predictor, golden_texts):
    ms = timed_ms(lambda: predictor.predict([golden_texts[0]]), 300)
    assert np.percentile(ms, 95) < BUDGET["single_predict_p95_ms"], f"p50 {np.median(ms):.1f} ms, p95 {np.percentile(ms, 95):.1f} ms"


def test_explain_latency(predictor, golden_texts):
    predictor.explain(golden_texts[0])
    ms = timed_ms(lambda: predictor.explain(golden_texts[1]), 200)
    assert np.percentile(ms, 95) < BUDGET["explain_p95_ms"]


def test_a_batch_of_1000_texts(predictor, texts):
    t = time.perf_counter()
    predictor.predict(texts[:1000])
    assert time.perf_counter() - t < BUDGET["batch_1000_seconds"]


def test_throughput(predictor, texts):
    t = time.perf_counter()
    predictor.predict(texts)
    assert len(texts) / (time.perf_counter() - t) > BUDGET["throughput_texts_per_second"]


def test_scaling_is_roughly_linear(predictor, texts):
    predictor.predict(texts[:50])
    t = time.perf_counter()
    predictor.predict(texts[:100])
    small = time.perf_counter() - t
    t = time.perf_counter()
    predictor.predict(texts[:1000])
    large = time.perf_counter() - t
    assert large / max(small, 1e-4) < BUDGET["scaling_ratio_1000_vs_100"]


def test_loading_time_and_file_size(model_dir):
    from tweetclf.inference import Predictor

    t = time.perf_counter()
    Predictor.load(model_dir)
    assert time.perf_counter() - t < BUDGET["load_seconds"]
    assert max(p.stat().st_size for p in model_dir.glob("*.joblib")) / 1e6 < BUDGET["model_file_mb"]


def test_a_text_of_ten_thousand_characters(predictor):
    long = "wildfire evacuation near the highway " * 300
    predictor.predict([long])
    assert timed_ms(lambda: predictor.predict([long]), 5).max() < BUDGET["long_text_ms"]


def test_api_predict_latency_in_process(client, golden_texts):
    body = json.dumps({"text": golden_texts[2]})
    ms = timed_ms(lambda: client.post("/predict", data=body, content_type="application/json"), 300)
    assert np.percentile(ms, 95) < BUDGET["api_predict_p95_ms"]


def test_a_2000_row_upload(client, golden_texts):
    import csv

    buffer = io.StringIO(newline="")
    csv.writer(buffer).writerows([["text"], *[[golden_texts[i % 50]] for i in range(2000)]])
    t = time.perf_counter()
    r = client.post("/predict_batch", data={"file": (io.BytesIO(buffer.getvalue().encode()), "big.csv", "text/csv")}, content_type="multipart/form-data")
    assert r.status_code == 200 and time.perf_counter() - t < BUDGET["upload_2000_rows_seconds"]


def test_memory_does_not_grow_over_10000_requests(client, golden_texts):
    psutil = pytest.importorskip("psutil")
    proc = psutil.Process()
    bodies = [json.dumps({"text": t}) for t in golden_texts]
    for i in range(500):
        client.post("/predict", data=bodies[i % 50], content_type="application/json")
    before = proc.memory_info().rss
    for i in range(10_000):
        client.post("/predict", data=bodies[i % 50], content_type="application/json")
    assert (proc.memory_info().rss - before) / 1e6 < BUDGET["memory_growth_mb_over_10000_requests"]


def test_latency_does_not_creep_up_with_the_number_of_requests(client, golden_texts):
    body = json.dumps({"text": golden_texts[3]})
    call = lambda: client.post("/predict", data=body, content_type="application/json")
    timed_ms(call, 200)
    early = np.percentile(timed_ms(call, 1000), 95)
    timed_ms(call, 3000)
    late = np.percentile(timed_ms(call, 1000), 95)
    assert late / early < BUDGET["late_vs_early_latency_ratio"]


@pytest.fixture(scope="module")
def server():
    t = time.perf_counter()
    s = start_gunicorn(workers=2)
    s.started_in = time.perf_counter() - t
    yield s
    stop_gunicorn(s)


def test_the_server_is_healthy_soon_after_it_starts(server):
    assert server.started_in < BUDGET["start_to_healthy_seconds"]


def test_live_latency(server, golden_texts):
    def predict():
        urllib.request.urlopen(urllib.request.Request(server.base_url + "/predict", data=json.dumps({"text": golden_texts[4]}).encode(), headers={"Content-Type": "application/json"}), timeout=20).read()

    health = lambda: urllib.request.urlopen(server.base_url + "/health", timeout=20).read()
    predict(), health()
    assert np.percentile(timed_ms(predict, 200), 95) < BUDGET["live_predict_p95_ms"] and np.percentile(timed_ms(health, 200), 95) < BUDGET["live_health_p95_ms"]


def test_eight_clients_at_once_get_no_error(server, golden_texts):
    def ask(i):
        req = urllib.request.Request(server.base_url + "/predict", data=json.dumps({"text": golden_texts[i % 50]}).encode(), headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=30).status

    with ThreadPoolExecutor(8) as pool:
        assert set(pool.map(ask, range(400))) == {200}
