"""Text preparation shared by training and inference.

This is the only place where a tweet is turned into the string the model reads. The notebook built its
training text (``text_raw``) with exactly these steps, so a tweet is prepared the same way when the model is
fitted and when it is used. The functions are small, pure and free of any dependency beyond the standard library.
"""

from __future__ import annotations

import html
import re
import unicodedata
from typing import Final

# Excel writes a control character as _x0089_; non-ASCII characters were dropped when the training text was made.
EXCEL_ESCAPE_RE: Final = re.compile(r"_x[0-9A-Fa-f]{4}_")
NON_ASCII_RE: Final = re.compile(r"[^\x00-\x7F]")

# Curly punctuation that was mis-decoded upstream. ORDER MATTERS: the longer "_x0089_U^_x009d_" must be
# replaced before "_x0089_U^_", which is its prefix.
MOJIBAKE_MAP: Final[tuple[tuple[str, str], ...]] = (
    ("_x0089_Ûª", "'"),
    ("_x0089_Û÷", "'"),
    ("_x0089_ÛÏ", '"'),
    ("_x0089_Û_x009d_", '"'),
    ("_x0089_ÛÒ", " - "),
    ("_x0089_ÛÓ", " - "),
    ("_x0089_Û_", " ... "),
    ("åÊ", " "),
)

URL_RE: Final = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE: Final = re.compile(r"@\w+")
HASHTAG_RE: Final = re.compile(r"#\w+")
WORD_RE: Final = re.compile(r"(?u)\b\w+\b")


def repair_mojibake(text: str) -> str:
    """Map known mis-decoded punctuation back to real characters, then drop what cannot be recovered."""
    for bad, good in MOJIBAKE_MAP:
        text = text.replace(bad, good)
    text = EXCEL_ESCAPE_RE.sub(" ", text)
    return NON_ASCII_RE.sub(" ", text)


def fix_text_encoding(text: str) -> str:
    """Repair encoding artefacts, then decode HTML entities (repeatedly: some tweets are double-encoded)."""
    text = repair_mojibake(str(text))
    for _ in range(3):
        decoded = html.unescape(text)
        if decoded == text:
            break
        text = decoded
    return text


def prepare_text(text: str) -> str:
    """The model input: the encoding-repaired tweet without leading or trailing white space."""
    return fix_text_encoding(text).strip()


def count_urls(text: str) -> int:
    """Number of links (http, https or www) in the text."""
    return len(URL_RE.findall(text))


def count_mentions(text: str) -> int:
    """Number of @mentions in the text."""
    return len(MENTION_RE.findall(text))


def count_hashtags(text: str) -> int:
    """Number of #hashtags in the text."""
    return len(HASHTAG_RE.findall(text))


def count_words(text: str) -> int:
    """Number of word tokens, counted with the same pattern as the word vectoriser."""
    return len(WORD_RE.findall(text))


def strip_links_and_mentions(text: str) -> str:
    """The text with links and @mentions replaced by a space."""
    return MENTION_RE.sub(" ", URL_RE.sub(" ", text))


def has_linguistic_content(text: str) -> bool:
    """True when at least one letter or digit is left once links and @mentions are taken away."""
    return any(ch.isalnum() for ch in strip_links_and_mentions(text))


def count_control_characters(text: str) -> int:
    """Control characters other than tab, line feed and carriage return."""
    return sum(1 for ch in text if unicodedata.category(ch) == "Cc" and ch not in "\t\n\r")


def count_non_ascii(text: str) -> int:
    """Characters outside ASCII (they are dropped by the repair step)."""
    return len(NON_ASCII_RE.findall(text))


def non_ascii_share(text: str) -> float:
    """Share of the visible (non-space) characters that are outside ASCII; 0.0 for empty text."""
    visible = [ch for ch in text if not ch.isspace()]
    return sum(1 for ch in visible if ord(ch) > 127) / len(visible) if visible else 0.0


def has_right_to_left(text: str) -> bool:
    """True when the text contains a character from a right-to-left script."""
    return any(unicodedata.bidirectional(ch) in ("R", "AL") for ch in text)


def is_invisible(ch: str) -> bool:
    """White space, control and format characters (zero-width space, byte-order mark and so on)."""
    return ch.isspace() or unicodedata.category(ch) in ("Cc", "Cf", "Zs", "Zl", "Zp")
