"""JSON errors for every failure. No stack trace, file path or library message ever reaches the client."""

from __future__ import annotations

import logging
from typing import Any

from flask import Flask, Response, g, jsonify
from werkzeug.exceptions import HTTPException

from tweetclf.inference.validation import InputError

LOG = logging.getLogger("tweetclf")

STATUS_TEXT = {
    400: ("bad_request", "The request could not be understood."),
    404: ("not_found", "There is nothing at this address."),
    405: ("method_not_allowed", "This method is not allowed here."),
    413: ("payload_too_large", "The request is larger than the service accepts."),
    415: ("unsupported_media_type", "The content type of the request is not supported here."),
    422: ("unprocessable", "The request was understood but its content cannot be processed."),
    429: ("rate_limited", "Too many requests. Try again later."),
    500: ("internal_error", "The service failed to process the request."),
    503: ("unavailable", "The service is not ready."),
}


class APIError(Exception):
    """An error with a status, a stable code and a message written for people."""

    def __init__(self, status: int, code: str, message: str, details: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> None:
        super().__init__(message)
        self.status, self.code, self.message, self.details, self.headers = status, code, message, details, headers or {}


def error_response(status: int, code: str, message: str, details: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> Response:
    """The one shape of every error: ``{"error": {"status", "code", "message", "request_id", ...}}``."""
    body: dict[str, Any] = {"status": status, "code": code, "message": message, "request_id": getattr(g, "request_id", None)}
    if details:
        body["details"] = details
    response = jsonify({"error": body})
    response.status_code = status
    for name, value in (headers or {}).items():
        response.headers[name] = value
    g.log_fields = {**getattr(g, "log_fields", {}), "error_code": code}
    return response


def register_error_handlers(app: Flask) -> None:
    """Attach the handlers; anything unexpected becomes a plain 500 and only the exception class is logged."""

    @app.errorhandler(APIError)
    def _api_error(error: APIError) -> Response:
        return error_response(error.status, error.code, error.message, error.details, error.headers)

    @app.errorhandler(InputError)
    def _input_error(error: InputError) -> Response:
        details = {"index": error.index} if error.index is not None else None
        return error_response(422, error.code, error.message, details)

    @app.errorhandler(HTTPException)
    def _http_error(error: HTTPException) -> Response:
        status = error.code or 500
        code, message = STATUS_TEXT.get(status, ("http_error", "The request failed."))
        allowed = getattr(error, "valid_methods", None)  # only the 405 error carries the list of allowed methods
        headers = {"Allow": ", ".join(sorted(allowed))} if status == 405 and allowed else None
        return error_response(status, code, message, None, headers)

    @app.errorhandler(Exception)
    def _unexpected(error: Exception) -> Response:
        LOG.error("unexpected error of type %s (request %s)", type(error).__name__, getattr(g, "request_id", None))
        code, message = STATUS_TEXT[500]
        return error_response(500, code, message)
