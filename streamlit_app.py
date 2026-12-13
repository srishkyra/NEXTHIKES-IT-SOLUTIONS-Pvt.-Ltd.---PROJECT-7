"""Disaster tweet classifier: the public Streamlit app (Section 12.9).

The page is a thin layer over the Flask service verified in 12.3 to 12.7: every answer comes from the same routes
(/predict, /predict_batch, /health, /about), called inside this process, and the service refuses to start unless the
model file has the pinned hash. Each answer is also printed as one JSON line, which the browser smoke test reads.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
PINNED_ARTIFACT_SHA256 = "2906ef6ff775a9a1a3519912e53ef3ca2a0d5476d2ec75f9d808f6ff4190b8a3"
for key, value in {
    "TWEETCLF_MODEL_DIR": str(ROOT / "models" / "serving"),
    "TWEETCLF_RESULTS_PATH": str(ROOT / "reports" / "results.json"),
    "TWEETCLF_EXPECTED_SHA256": PINNED_ARTIFACT_SHA256,
    # every visitor reaches the service through this one process; Community Cloud limits the app's resources itself
    "TWEETCLF_RATE_LIMIT": "off",
    "TWEETCLF_BATCH_RATE_LIMIT": "off",
}.items():
    os.environ.setdefault(key, value)

LABELS: dict[Any, str] = {1: "Real disaster", 0: "Not a disaster", "1": "Real disaster", "0": "Not a disaster"}

st.set_page_config(page_title="Disaster tweet classifier", page_icon="🚨", layout="wide")


@st.cache_resource
def service_app() -> Any:
    from tweetclf.app.wsgi import app  # loads the model once and verifies its hash

    return app


def short_sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def machine(kind: str, **payload: Any) -> None:
    st.caption("Raw answer (read by the automated smoke test)")
    st.code(json.dumps({"kind": kind, **payload}, sort_keys=True, default=str), language="json")


try:
    app = service_app()
except Exception as error:  # a wrong or damaged model file must stop the page, visibly
    st.error(f"The model could not be loaded safely: {error}")
    st.stop()

health_response = app.test_client().get("/health")
health = health_response.get_json(silent=True) or {}
with st.sidebar:
    st.header("Model in use")
    if health_response.status_code == 200 and health.get("status") == "ok":
        st.success("Service healthy")
    else:
        st.error(f"Service not ready ({health_response.status_code})")
    st.markdown(f"- Model `{str(health.get('model_sha256', ''))[:12]}`\n" f"- Model file `{str(health.get('artifact_sha256', ''))[:12]}`\n" f"- Matches results.json: **{health.get('model_matches_results')}**")
    machine(
        "health",
        status=health.get("status"),
        model_sha256=health.get("model_sha256"),
        artifact_sha256=health.get("artifact_sha256"),
        model_matches_results=health.get("model_matches_results"),
    )

st.title("Is this tweet about a real disaster?")
st.write("A calibrated logistic-regression model (NextHikes Project 7, Sections 8 to 11). The decision threshold and the " "uncertainty band were fixed on validation data before the test set was opened.")
tab_one, tab_batch, tab_about = st.tabs(["Classify a tweet", "Batch (CSV)", "About the model"])

with tab_one:
    with st.form("single"):
        text = st.text_area("Tweet text", height=130, placeholder="e.g. Forest fire near La Ronge Sask. Canada")
        sent = st.form_submit_button("Classify")
    if sent:
        response = app.test_client().post("/predict", json={"text": text})
        answer = response.get_json(silent=True) or {}
        if response.status_code == 200 and "probability" in answer:
            left, right = st.columns(2)
            left.metric("Prediction", LABELS.get(answer.get("label"), str(answer.get("label"))))
            right.metric("Probability of a real disaster", f"{float(answer['probability']):.3f}")
            extras = {k: v for k, v in answer.items() if k not in ("label", "probability")}
            if extras:
                st.json(extras, expanded=False)
        else:
            st.error(f"The service did not classify this text ({response.status_code}): {answer.get('error', answer)}")
        machine("single", text_sha=short_sha(text.encode("utf-8")), http_status=response.status_code, **answer)

with tab_batch:
    st.write("Upload a CSV file with one column named `text`. Each row gets a label and a probability.")
    upload = st.file_uploader("CSV file", type=["csv"])
    if upload is not None:
        data = upload.getvalue()
        response = app.test_client().post("/predict_batch", data={"file": (io.BytesIO(data), upload.name)}, content_type="multipart/form-data")
        if response.status_code == 200:
            table = pd.read_csv(io.StringIO(response.data.decode("utf-8-sig")), keep_default_na=False)
            st.success(f"{len(table):,} rows classified")
            st.dataframe(table)
            st.download_button("Download the predictions (CSV)", response.data, file_name="predictions.csv", mime="text/csv")
            labels = table["label"].tolist() if "label" in table.columns and len(table) <= 500 else None
            machine("batch", file_sha=short_sha(data), http_status=200, rows=len(table), labels=labels)
        else:
            problem = response.get_json(silent=True) or response.data.decode("utf-8", "replace")[:300]
            st.error(f"The file was not accepted ({response.status_code}): {problem}")
            machine("batch", file_sha=short_sha(data), http_status=response.status_code, error=problem)

with tab_about:
    response = app.test_client().get("/about", headers={"Accept": "application/json"})
    about = response.get_json(silent=True) or {}
    confusion = about.get("confusion") or {}
    if confusion:
        st.subheader(f"Results on the held-out test set ({sum(int(v) for v in confusion.values()):,} tweets)")
        st.table(
            pd.DataFrame(
                [[confusion.get("tn"), confusion.get("fp")], [confusion.get("fn"), confusion.get("tp")]],
                index=["Actually not a disaster", "Actually a disaster"],
                columns=["Predicted not a disaster", "Predicted disaster"],
            )
        )
    if about.get("metrics"):
        st.dataframe(pd.DataFrame(about["metrics"]), hide_index=True)
    if about.get("decision"):
        st.json(about["decision"], expanded=True)
    for item in about.get("limitations", []):
        st.markdown(f"- {item}")
    machine("about", confusion=confusion, decision=about.get("decision"), results_sha256=about.get("results_sha256"))
