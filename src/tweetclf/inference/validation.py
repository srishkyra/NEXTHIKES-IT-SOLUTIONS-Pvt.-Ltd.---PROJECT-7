"""Input validation and edge cases (12.2).

Rules, in the order they are applied to one text:

1. ``None``, a value that is not a string, an empty string, text with nothing visible (white space, zero-width
   characters) and text that cannot be encoded as UTF-8 are REJECTED with a structured error.
2. Text longer than ``max_chars`` is TRUNCATED, with a warning.
3. Everything else is accepted. Warnings describe what the service noticed (control characters, right-to-left
   script, characters dropped by the repair step, links only). Texts the model cannot judge are sent to a person
   ("needs human review") whatever their probability: no letters or digits left after repair, or mostly
   non-ASCII script (the model was trained on English text with non-ASCII characters removed).
"""

from __future__ import annotations

from dataclasses import dataclass

from tweetclf import preprocessing as prep

MAX_TEXT_CHARS = 10_000
MAX_KEYWORD_CHARS = 100
MOSTLY_NON_ASCII = 0.5


class InputError(ValueError):
    """A rejected input. ``code`` is stable and meant for programs; ``message`` is meant for people."""

    def __init__(self, code: str, message: str, index: int | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.index = index

    def to_dict(self) -> dict[str, object]:
        """The error as a JSON-ready dictionary."""
        error: dict[str, object] = {"code": self.code, "message": self.message}
        if self.index is not None:
            error["index"] = self.index
        return error


@dataclass(frozen=True)
class Issue:
    """A non-blocking observation about an input."""

    code: str
    message: str

    def to_dict(self) -> dict[str, str]:
        """The warning as a JSON-ready dictionary."""
        return {"code": self.code, "message": self.message}


@dataclass(frozen=True)
class CheckedText:
    """A text that passed validation."""

    original_length: int
    model_text: str
    warnings: tuple[Issue, ...]
    review_reasons: tuple[str, ...]


def check_text(value: object, *, max_chars: int = MAX_TEXT_CHARS) -> CheckedText:
    """Validate one text; raise ``InputError`` when it must be rejected."""
    if value is None:
        raise InputError("missing_text", "text is required")
    if not isinstance(value, str):
        raise InputError("not_a_string", f"text must be a string, not {type(value).__name__}")
    if value == "":
        raise InputError("empty_text", "text is empty")
    if all(prep.is_invisible(ch) for ch in value):
        raise InputError("blank_text", "text contains only white space or invisible characters")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise InputError("invalid_unicode", "text contains characters that cannot be encoded as UTF-8") from None

    warnings: list[Issue] = []
    original_length = len(value)
    if original_length > max_chars:
        value = value[:max_chars]
        warnings.append(Issue("truncated", f"text had {original_length} characters; only the first {max_chars} were used"))
    controls = prep.count_control_characters(value)
    if controls:
        warnings.append(Issue("control_characters", f"text contains {controls} control character(s)"))
    if prep.has_right_to_left(value):
        warnings.append(Issue("right_to_left", "text contains right-to-left script; the model was trained on English"))
    dropped = prep.count_non_ascii(value)
    if dropped:
        warnings.append(Issue("non_ascii_removed", f"{dropped} non-ASCII character(s) are removed before scoring"))

    model_text = prep.prepare_text(value)
    reasons: list[str] = []
    if not prep.has_linguistic_content(model_text):
        reasons.append("no_linguistic_content")
        if prep.count_urls(model_text):
            code, message = "url_only", "only links and @mentions remain after cleaning"
        elif prep.count_mentions(model_text):
            code, message = "mentions_only", "only @mentions remain after cleaning"
        else:
            code, message = "symbols_only", "no letters or digits remain after cleaning"
        warnings.append(Issue(code, message))
    if prep.non_ascii_share(value) >= MOSTLY_NON_ASCII:
        reasons.append("mostly_non_ascii_text")
    return CheckedText(original_length, model_text, tuple(warnings), tuple(reasons))


def check_keyword(value: object) -> str | None:
    """Validate the optional keyword. The final model does not use it, but a bad value is still an error."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise InputError("invalid_keyword", f"keyword must be a string or null, not {type(value).__name__}")
    if len(value) > MAX_KEYWORD_CHARS:
        raise InputError("invalid_keyword", f"keyword is longer than {MAX_KEYWORD_CHARS} characters")
    return value.strip() or None
