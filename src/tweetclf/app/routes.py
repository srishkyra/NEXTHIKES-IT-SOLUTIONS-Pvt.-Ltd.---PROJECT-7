"""The routes: ``/``, ``/health``, ``/version``, ``/about``, ``/predict``, ``/explain`` and ``/predict_batch``."""

from __future__ import annotations

import sys
import time
from typing import Any

import sklearn
from flask import Blueprint, Response, current_app, g, jsonify, render_template, request

from tweetclf import __version__
from tweetclf.app.csvio import ALLOWED_CONTENT_TYPES, build_csv, parse_upload
from tweetclf.app.errors import APIError
from tweetclf.inference.predict import Predictor
from tweetclf.inference.validation import InputError
from tweetclf.io import SCHEMA_VERSION

bp = Blueprint("tweetclf", __name__)
PREDICT_FIELDS = {"text", "keyword"}


def _state() -> Any:
    return current_app.extensions["tweetclf"]


def _predictor() -> Predictor:
    predictor: Predictor = _state().predictor
    return predictor


@bp.get("/")
def index() -> str:
    """The single-page interface (text box, batch upload, About and limitations)."""
    return render_template("index.html", model_version=_state().identity["model_version"])


@bp.get("/health")
def health() -> tuple[Response, int]:
    """Model version and hash from results.json, checked against the model that is actually loaded."""
    state, predictor = _state(), _predictor()
    identity = state.identity
    matches = predictor.model_sha256 == identity["model_sha256"] and predictor.model_version == identity["model_version"]
    body = {
        "status": "ok" if matches else "degraded",
        "model_version": identity["model_version"],
        "model_sha256": identity["model_sha256"],
        "results_sha256": identity["results_sha256"],
        "artifact_sha256": predictor.artifact_sha256,
        "model_matches_results": matches,
        "load_warnings": list(predictor.load_warnings),
    }
    return jsonify(body), (200 if matches else 503)


@bp.get("/version")
def version() -> Response:
    """Versions of the service, the model file schema and the decision rule."""
    predictor = _predictor()
    return jsonify(
        {
            "package_version": __version__,
            "schema_version": SCHEMA_VERSION,
            "model_version": predictor.model_version,
            "threshold": predictor.threshold,
            "uncertain_band": predictor.metadata["uncertain_band"],
            "python": sys.version.split()[0],
            "scikit_learn": sklearn.__version__,
        }
    )


def _read_text_request() -> dict[str, Any]:
    """Shared checks of the JSON body of /predict and /explain."""
    config = _state().config
    if request.mimetype != "application/json":
        raise APIError(415, "unsupported_media_type", "Send the request as application/json.")
    if request.content_length is not None and request.content_length > config.max_json_bytes:
        raise APIError(413, "payload_too_large", f"The request is larger than {config.max_json_bytes} bytes.")
    body = request.get_json(silent=True)
    if body is None:
        raise APIError(400, "malformed_json", "The body is not valid JSON.")
    if not isinstance(body, dict):
        raise APIError(422, "invalid_body", "The JSON body must be an object with a 'text' field.")
    unknown = sorted(set(body) - PREDICT_FIELDS)
    if unknown:
        raise APIError(422, "unknown_field", f"Unknown field(s): {', '.join(unknown)[:80]}. Allowed: text, keyword.")
    return body


def _log_single(text: object, prediction: Any) -> None:
    assert isinstance(text, str)
    g.log_fields = {
        **getattr(g, "log_fields", {}),
        "text_chars": len(text),
        "text_bytes": len(text.encode("utf-8")),
        "label": prediction.label,
        "probability": round(prediction.probability or 0.0, 4),
        "band": prediction.band,
        "decision": prediction.decision,
        "warnings": [w["code"] for w in prediction.warnings],
    }


@bp.post("/predict")
def predict() -> Response:
    """Predict for one tweet: ``{"text": "...", "keyword": "optional"}``."""
    body = _read_text_request()
    try:
        prediction = _predictor().predict([body.get("text")], body.get("keyword"))[0]
    except InputError as error:
        error.index = None  # one text per request: an index would only confuse
        raise
    _log_single(body["text"], prediction)
    return jsonify({**prediction.to_dict(), "request_id": g.request_id})


@bp.post("/explain")
def explain() -> Response:
    """Like ``/predict``, plus the contribution of each word to the model's log-odds."""
    body = _read_text_request()
    try:
        prediction, explanation = _predictor().explain(body.get("text"), body.get("keyword"))
    except InputError as error:
        error.index = None
        raise
    _log_single(body["text"], prediction)
    rule = _predictor().pipeline.rule
    detail = {**explanation.to_dict(), "band_low": rule.band_low, "band_high": rule.band_high}
    return jsonify({**prediction.to_dict(), "explanation": detail, "request_id": g.request_id})


@bp.get("/about")
def about() -> Response:
    """The model, the data, the decision rule, the test metrics with intervals and the limitations, from results.json."""
    config = _state().config
    limits = {"max_batch_rows": config.max_batch_rows, "max_upload_bytes": config.max_upload_bytes, "max_text_chars": config.max_text_chars}
    return jsonify({**_state().about, "limits": limits})


@bp.post("/predict_batch")
def predict_batch() -> Response:
    """Upload a CSV with a ``text`` column (optional ``id``); get a CSV with one prediction per row."""
    config = _state().config
    if request.mimetype != "multipart/form-data":
        raise APIError(415, "unsupported_media_type", "Upload the file as multipart/form-data in the field 'file'.")
    upload = request.files.get("file")
    if upload is None or not upload.filename:
        raise APIError(422, "missing_file", "No file was uploaded in the field 'file'.")
    if not upload.filename.lower().endswith(".csv"):
        raise APIError(415, "unsupported_file_type", "Only .csv files are accepted.")
    if (upload.mimetype or "").lower() not in ALLOWED_CONTENT_TYPES:
        raise APIError(415, "unsupported_file_type", "The file does not look like a CSV file.")
    raw = upload.stream.read(config.max_upload_bytes + 1)
    rows = parse_upload(raw, max_bytes=config.max_upload_bytes, max_rows=config.max_batch_rows)
    started = time.perf_counter()
    predictions = _predictor().predict([r.text for r in rows], None, on_invalid="mark")
    accepted = sum(p.status == "ok" for p in predictions)
    g.log_fields = {
        **getattr(g, "log_fields", {}),
        "rows": len(rows),
        "accepted": accepted,
        "rejected": len(rows) - accepted,
        "needs_review": sum(p.decision == "needs_human_review" for p in predictions),
        "labelled_disaster": sum(p.label == 1 for p in predictions),
        "bytes": len(raw),
        "score_ms": round((time.perf_counter() - started) * 1000, 1),
    }
    response = Response(build_csv(rows, predictions), mimetype="text/csv")
    response.headers["Content-Disposition"] = 'attachment; filename="predictions.csv"'
    return response
