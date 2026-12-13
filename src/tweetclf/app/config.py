"""Configuration of the service, read from environment variables (nothing is hard-wired, nothing is secret)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from tweetclf.inference.validation import MAX_TEXT_CHARS


class ConfigError(ValueError):
    """An environment variable has a value the service cannot use."""


def _int(env: Mapping[str, str], name: str, default: int, minimum: int = 1) -> int:
    raw = env.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a whole number, got {raw!r}") from None
    if value < minimum:
        raise ConfigError(f"{name} must be at least {minimum}, got {value}")
    return value


def _bool(env: Mapping[str, str], name: str, default: bool) -> bool:
    raw = env.get(name)
    if raw is None or raw == "":
        return default
    if raw.lower() in ("1", "true", "yes", "on"):
        return True
    if raw.lower() in ("0", "false", "no", "off"):
        return False
    raise ConfigError(f"{name} must be true or false, got {raw!r}")


def _rate(env: Mapping[str, str], name: str, default: str) -> tuple[int, int] | None:
    """``"60/60"`` means 60 requests per 60 seconds; ``"off"`` or ``"0"`` switches the limit off."""
    raw = env.get(name, default)
    if raw.lower() in ("off", "0", "none", ""):
        return None
    try:
        count, seconds = (int(part) for part in raw.split("/"))
    except ValueError:
        raise ConfigError(f"{name} must look like 60/60 (requests/seconds) or off, got {raw!r}") from None
    if count < 1 or seconds < 1:
        raise ConfigError(f"{name} needs positive numbers, got {raw!r}")
    return count, seconds


@dataclass(frozen=True)
class AppConfig:
    """All settings of the service."""

    model_dir: Path = Path("models/serving")
    results_path: Path = Path("reports/results.json")
    expected_sha256: str | None = None
    strict_versions: bool = False
    max_text_chars: int = MAX_TEXT_CHARS
    max_json_bytes: int = 262_144
    max_upload_bytes: int = 1_048_576
    max_batch_rows: int = 2_000
    rate_limit: tuple[int, int] | None = (60, 60)
    batch_rate_limit: tuple[int, int] | None = (6, 60)
    trust_proxy: bool = False
    log_level: str = "INFO"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> AppConfig:
        """Build the configuration from ``TWEETCLF_*`` environment variables; raises ``ConfigError`` on a bad value."""
        e = os.environ if env is None else env
        level = e.get("TWEETCLF_LOG_LEVEL", "INFO").upper()
        if level not in ("DEBUG", "INFO", "WARNING", "ERROR"):
            raise ConfigError(f"TWEETCLF_LOG_LEVEL must be DEBUG, INFO, WARNING or ERROR, got {level!r}")
        pinned = e.get("TWEETCLF_EXPECTED_SHA256") or None
        if pinned is not None and (len(pinned) != 64 or any(c not in "0123456789abcdef" for c in pinned)):
            raise ConfigError("TWEETCLF_EXPECTED_SHA256 must be 64 lower-case hexadecimal characters")
        defaults = cls()
        return cls(
            model_dir=Path(e.get("TWEETCLF_MODEL_DIR", str(defaults.model_dir))),
            results_path=Path(e.get("TWEETCLF_RESULTS_PATH", str(defaults.results_path))),
            expected_sha256=pinned,
            strict_versions=_bool(e, "TWEETCLF_STRICT_VERSIONS", defaults.strict_versions),
            max_text_chars=_int(e, "TWEETCLF_MAX_TEXT_CHARS", defaults.max_text_chars, 10),
            max_json_bytes=_int(e, "TWEETCLF_MAX_JSON_BYTES", defaults.max_json_bytes, 1024),
            max_upload_bytes=_int(e, "TWEETCLF_MAX_UPLOAD_BYTES", defaults.max_upload_bytes, 1024),
            max_batch_rows=_int(e, "TWEETCLF_MAX_BATCH_ROWS", defaults.max_batch_rows),
            rate_limit=_rate(e, "TWEETCLF_RATE_LIMIT", "60/60"),
            batch_rate_limit=_rate(e, "TWEETCLF_BATCH_RATE_LIMIT", "6/60"),
            trust_proxy=_bool(e, "TWEETCLF_TRUST_PROXY", defaults.trust_proxy),
            log_level=level,
        )
