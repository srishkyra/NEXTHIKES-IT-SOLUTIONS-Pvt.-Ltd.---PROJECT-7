"""Every text-preparation function against a hand calculation (R-04 cleaning, R-05 tokenising, R-10 counts)."""

import pytest

from tweetclf import preprocessing as p

pytestmark = pytest.mark.unit


@pytest.mark.req("R-04")
@pytest.mark.parametrize("bad, good", p.MOJIBAKE_MAP)
def test_every_mojibake_entry_is_repaired(bad, good):
    assert p.repair_mojibake(f"a{bad}b") == f"a{good}b"


@pytest.mark.req("R-04")
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("don_x0089_Ûªt", "don't"),  # curly apostrophe
        ("x_x0041_y", "x y"),  # an Excel escape becomes a space
        ("café", "caf "),  # a character outside ASCII becomes a space
        ("🔥fire", " fire"),  # one emoji, one space
        ("日本語", "   "),  # three characters, three spaces
    ],
)
def test_repair_mojibake_hand_cases(raw, expected):
    assert p.repair_mojibake(raw) == expected


@pytest.mark.req("R-04")
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Tom &amp; Jerry", "Tom & Jerry"),
        ("&amp;amp;", "&"),  # double-encoded
        ("&amp;amp;amp;amp;", "&amp;"),  # the loop stops after three rounds (documented bound)
        ("&lt;3 &#39;hi&#39; &quot;x&quot;", "<3 'hi' \"x\""),
    ],
)
def test_fix_text_encoding_decodes_entities(raw, expected):
    assert p.fix_text_encoding(raw) == expected


@pytest.mark.req("R-04")
@pytest.mark.parametrize("raw, expected", [("  hello  ", "hello"), ("\n\tfire\n", "fire"), ("a  b", "a  b"), ("é", "")])
def test_prepare_text(raw, expected):
    assert p.prepare_text(raw) == expected


@pytest.mark.req("R-10")
@pytest.mark.parametrize("raw, n", [("no link", 0), ("see https://x.org/a?b=1 and www.example.com", 2), ("HTTP://UP.COM", 1), ("httpx://no", 0)])
def test_count_urls(raw, n):
    assert p.count_urls(raw) == n


@pytest.mark.req("R-10")
@pytest.mark.parametrize("raw, n", [("@a @b", 2), ("@", 0), ("mail a@b.com", 1)])
def test_count_mentions(raw, n):
    assert p.count_mentions(raw) == n


@pytest.mark.req("R-10")
@pytest.mark.parametrize("raw, n", [("#fire #flood", 2), ("C#", 0), ("a#b", 1), ("##x", 1)])
def test_count_hashtags(raw, n):
    assert p.count_hashtags(raw) == n


@pytest.mark.req("R-05")
@pytest.mark.parametrize("raw, n", [("fire in the hole", 4), ("", 0), ("don't", 2), ("3,000", 2), ("🔥", 0)])
def test_count_words_uses_the_vectoriser_pattern(raw, n):
    assert p.count_words(raw) == n


@pytest.mark.req("R-04")
@pytest.mark.parametrize("raw, expected", [("hi @bob see http://x.co now", "hi   see   now"), ("@a@b", "  "), ("plain", "plain")])
def test_strip_links_and_mentions(raw, expected):
    assert p.strip_links_and_mentions(raw) == expected


@pytest.mark.req("R-04")
@pytest.mark.parametrize("raw, expected", [("hello", True), ("123", True), ("@bob", False), ("http://x.co", False), ("!!!", False), ("@bob hi", True)])
def test_has_linguistic_content(raw, expected):
    assert p.has_linguistic_content(raw) is expected


@pytest.mark.req("R-04")
@pytest.mark.parametrize("raw, n", [("a\x00b", 1), ("a\tb\nc\r", 0), ("\x07\x08", 2), ("\u200b", 0)])
def test_count_control_characters(raw, n):
    assert p.count_control_characters(raw) == n


@pytest.mark.req("R-04")
@pytest.mark.parametrize("raw, n", [("abc", 0), ("café", 1), ("日本語", 3), ("🔥🔥", 2)])
def test_count_non_ascii(raw, n):
    assert p.count_non_ascii(raw) == n


@pytest.mark.req("R-04")
@pytest.mark.parametrize("raw, share", [("é", 1.0), ("日本 ab", 0.5), ("   ", 0.0), ("", 0.0)])
def test_non_ascii_share_ignores_white_space(raw, share):
    assert p.non_ascii_share(raw) == share


@pytest.mark.req("R-04")
@pytest.mark.parametrize("raw, expected", [("hello", False), ("שלום", True), ("مرحبا", True), ("日本語", False)])
def test_has_right_to_left(raw, expected):
    assert p.has_right_to_left(raw) is expected


@pytest.mark.req("R-04")
@pytest.mark.parametrize("ch, expected", [("a", False), (" ", True), ("\u200b", True), ("\ufeff", True), ("\x00", True), (".", False)])
def test_is_invisible(ch, expected):
    assert p.is_invisible(ch) is expected
