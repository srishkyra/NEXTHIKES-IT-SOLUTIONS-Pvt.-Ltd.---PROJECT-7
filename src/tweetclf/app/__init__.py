"""The Flask service. ``create_app`` loads and verifies the model once, then wires routes, errors, headers and logs."""

from __future__ import annotations

import json
import logging
import sys
import time
import uuid
from dataclasses import dataclass
from typing import Any

from flask import Flask, Response, g, request
from werkzeug.middleware.proxy_fix import ProxyFix

from tweetclf.app.config import AppConfig, ConfigError
from tweetclf.app.errors import APIError, register_error_handlers
from tweetclf.app.routes import bp
from tweetclf.app.security import RateLimiter, apply_security_headers
from tweetclf.inference.predict import Predictor
from tweetclf.app.about import build_about
from tweetclf.io import read_json, read_results_identity

LOG = logging.getLogger("tweetclf")
LIMITED_ENDPOINTS = {"tweetclf.predict": "single", "tweetclf.explain": "single", "tweetclf.predict_batch": "batch"}


@dataclass
class AppState:
    """Everything the routes share; built once at start-up."""

    config: AppConfig
    predictor: Predictor
    identity: dict[str, Any]
    limiters: dict[str, RateLimiter]
    about: dict[str, Any]


def _configure_logging(level: str) -> None:
    LOG.setLevel(level)
    if not LOG.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        LOG.addHandler(handler)
    LOG.propagate = False


def create_app(config: AppConfig | None = None, predictor: Predictor | None = None) -> Flask:
    """Build the application. A model that fails its checks, or a results.json that disagrees with the loaded
    model's version, stops the start-up: the service never runs with a model it cannot vouch for."""
    config = config or AppConfig.from_env()
    _configure_logging(config.log_level)
    app = Flask(__name__)
    app.config.update(DEBUG=False, TESTING=False, PROPAGATE_EXCEPTIONS=False, MAX_CONTENT_LENGTH=config.max_upload_bytes + 65_536)
    if config.trust_proxy:
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1)  # type: ignore[method-assign]
    predictor = predictor or Predictor.load(config.model_dir, expected_sha256=config.expected_sha256, strict_versions=config.strict_versions, max_chars=config.max_text_chars)
    identity = read_results_identity(config.results_path)
    if identity["model_sha256"] != predictor.model_sha256:
        raise ConfigError("results.json describes a different model than the one that was loaded")
    limiters = {kind: RateLimiter(*limit) for kind, limit in (("single", config.rate_limit), ("batch", config.batch_rate_limit)) if limit is not None}
    app.extensions["tweetclf"] = AppState(config, predictor, identity, limiters, build_about(read_json(config.results_path), identity))
    register_error_handlers(app)
    app.register_blueprint(bp)

    @app.before_request
    def _start() -> None:
        g.request_id = uuid.uuid4().hex[:12]
        g.started = time.perf_counter()
        g.log_fields = {}
        kind = LIMITED_ENDPOINTS.get(request.endpoint or "")
        limiter = app.extensions["tweetclf"].limiters.get(kind) if kind else None
        if limiter is not None:
            allowed, wait = limiter.check(request.remote_addr or "unknown")
            if not allowed:
                raise APIError(429, "rate_limited", "Too many requests. Try again later.", None, {"Retry-After": str(int(wait) + 1)})

    @app.after_request
    def _finish(response: Response) -> Response:
        response.headers["X-Request-ID"] = getattr(g, "request_id", "-")
        apply_security_headers(response, request)
        route = request.url_rule.rule if request.url_rule else "unmatched"  # never the raw path: it is user input
        LOG.info(
            json.dumps(
                {
                    "event": "request",
                    "request_id": getattr(g, "request_id", None),
                    "method": request.method,
                    "route": route,
                    "status": response.status_code,
                    "ms": round((time.perf_counter() - getattr(g, "started", time.perf_counter())) * 1000, 1),
                    **getattr(g, "log_fields", {}),
                },
                sort_keys=True,
            )
        )
        return response

    return app
