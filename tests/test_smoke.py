"""A quick check that the whole thing is alive: run first after any change with  pytest -m smoke  (R-18, R-19, R-21)."""

import json
import urllib.request

import pytest

pytestmark = pytest.mark.smoke


@pytest.mark.req("R-18")
def test_the_package_imports_and_has_a_version():
    import tweetclf

    assert tweetclf.__version__.count(".") == 2


@pytest.mark.req("R-18")
def test_the_model_loads_and_scores_one_tweet(predictor):
    p = predictor.predict(["Forest fire near La Ronge Sask. Canada"])[0]
    assert p.status == "ok" and 0 <= p.probability <= 1


@pytest.mark.req("R-19")
def test_the_service_answers_health_version_and_predict(client):
    assert client.get("/health").status_code == 200 and client.get("/version").status_code == 200
    assert client.post("/predict", json={"text": "flood warning"}).status_code == 200


@pytest.mark.req("R-20")
def test_the_page_and_its_two_static_files_are_served(client):
    assert all(client.get(path).status_code == 200 for path in ("/", "/static/app.css", "/static/app.js"))


@pytest.mark.req("R-21")
def test_the_real_server_is_up_and_answers(live_server):
    assert json.loads(urllib.request.urlopen(live_server.base_url + "/health", timeout=10).read())["status"] == "ok"
    body = json.dumps({"text": "flood warning"}).encode()
    request = urllib.request.Request(live_server.base_url + "/predict", data=body, headers={"Content-Type": "application/json"})
    assert json.loads(urllib.request.urlopen(request, timeout=10).read())["status"] == "ok"
