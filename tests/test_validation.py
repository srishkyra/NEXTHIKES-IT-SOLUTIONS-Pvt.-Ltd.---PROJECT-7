"""Input validation: bad values, warnings, review reasons, keywords, uploaded CSV edge cases, non-English scripts (R-16, R-19)."""

from __future__ import annotations

import pytest

from tweetclf.app.csvio import parse_upload
from tweetclf.app.errors import APIError
from tweetclf.inference import InputError, check_keyword, check_text

pytestmark = [pytest.mark.validation, pytest.mark.req("R-19")]


@pytest.mark.parametrize(
    "value, code",
    [
        (None, "missing_text"),
        (5, "not_a_string"),
        (["a"], "not_a_string"),
        ("", "empty_text"),
        ("   ", "blank_text"),
        ("\u200b\u200b", "blank_text"),
        ("\ud800", "invalid_unicode"),
    ],
)
def test_bad_text_is_rejected_with_a_stable_code(value, code):
    with pytest.raises(InputError) as caught:
        check_text(value)
    assert caught.value.code == code and caught.value.message and "index" not in caught.value.to_dict()


def test_a_rejection_carries_its_index_when_it_has_one():
    error = InputError("empty_text", "text is empty", index=3)
    assert error.to_dict() == {"code": "empty_text", "message": "text is empty", "index": 3}


@pytest.mark.parametrize("n, truncated", [(10_000, False), (10_001, True), (50_000, True)])
def test_truncation_at_the_character_limit(n, truncated):
    checked = check_text("a" * n)
    assert len(checked.model_text) == min(n, 10_000) and ("truncated" in [w.code for w in checked.warnings]) is truncated and checked.original_length == n


def test_a_custom_limit_is_applied():
    checked = check_text("abcdef", max_chars=3)
    assert checked.model_text == "abc" and checked.warnings[0].code == "truncated"


@pytest.mark.parametrize(
    "text, codes",
    [
        ("a\x00b fire", ["control_characters"]),
        ("שלום fire now", ["right_to_left", "non_ascii_removed"]),
        ("http://x.co", ["url_only"]),
        ("!!! ???", ["symbols_only"]),
        ("fire in the city", []),
    ],
)
def test_warnings_describe_what_was_noticed(text, codes):
    assert [w.code for w in check_text(text).warnings] == codes


@pytest.mark.parametrize(
    "text, reasons",
    [
        ("fire in the city", ()),
        ("🔥🔥🔥 ok", ("mostly_non_ascii_text",)),  # 3 of 5 visible characters are outside ASCII
        ("éa", ("mostly_non_ascii_text",)),  # exactly half counts
        ("éaa", ()),  # a third does not
        ("http://x.co", ("no_linguistic_content",)),
        ("سلام دنيا", ("no_linguistic_content", "mostly_non_ascii_text")),
    ],
)
def test_review_reasons(text, reasons):
    assert check_text(text).review_reasons == reasons


@pytest.mark.parametrize("value, expected", [(None, None), ("  fire ", "fire"), ("   ", None)])
def test_keyword_accepted(value, expected):
    assert check_keyword(value) == expected


@pytest.mark.parametrize("value", [5, "a" * 101])
def test_keyword_rejected(value):
    with pytest.raises(InputError) as caught:
        check_keyword(value)
    assert caught.value.code == "invalid_keyword"


# ------------------------------------------------------------------ uploaded CSV files
def _parse(raw, max_bytes=10_000, max_rows=100):
    return parse_upload(raw if isinstance(raw, bytes) else raw.encode("utf-8"), max_bytes=max_bytes, max_rows=max_rows)


@pytest.mark.parametrize(
    "raw, status, code",
    [
        (b"  \n \n", 422, "empty_file"),
        (b"\xff\xfet\x00e\x00", 422, "encoding_error"),
        (b"text\ncaf\xe9\n", 422, "encoding_error"),
        (b"id,body\n1,x\n", 422, "missing_column"),
        (b"text,Text\n1,2\n", 422, "duplicate_columns"),
        (b"text\n", 422, "no_rows"),
        (b'text\n"' + b"a" * 140_000 + b'"\n', 422, "malformed_csv"),
    ],
)
def test_unusable_files_are_refused_with_a_code(raw, status, code):
    with pytest.raises(APIError) as caught:
        _parse(raw, max_bytes=1_000_000)
    assert (caught.value.status, caught.value.code) == (status, code)


def test_a_file_over_the_byte_limit_is_refused():
    with pytest.raises(APIError) as caught:
        _parse("text\n" + "x\n" * 100, max_bytes=50)
    assert (caught.value.status, caught.value.code) == (413, "file_too_large")


def test_a_file_over_the_row_limit_is_refused():
    with pytest.raises(APIError) as caught:
        _parse("text\na\nb\nc\n", max_rows=2)
    assert caught.value.code == "too_many_rows"


@pytest.mark.parametrize(
    "raw, texts",
    [
        (b"\xef\xbb\xbftext\nhi\n", ["hi"]),  # byte-order mark from Excel
        (b"text\r\nhi\r\nyo\r\n", ["hi", "yo"]),  # Windows line endings
        ('text\n"line one\nline two"\n', ["line one\nline two"]),  # a quoted cell with a line break
        (" TEXT ,Id\nhi,7\n", ["hi"]),  # header case and spaces
    ],
)
def test_awkward_but_valid_files_are_read(raw, texts):
    assert [r.text for r in _parse(raw)] == texts


def test_ragged_rows_keep_their_position_and_id():
    rows = _parse("id,text\n1\n2,ok,extra\n")
    assert [(r.row, r.id, r.text) for r in rows] == [(1, "1", ""), (2, "2", "ok")]


# ------------------------------------------------------------------ non-English scripts and the Predictor
@pytest.mark.req("R-16")
@pytest.mark.parametrize("text", ["حريق كبير في المدينة", "城市发生大火灾", "शहर में भयंकर आग लगी है", "Сильный пожар в городе"])
def test_text_in_another_script_is_scored_but_sent_to_a_person(predictor, text):
    p = predictor.predict([text])[0]
    assert p.status == "ok" and p.decision == "needs_human_review" and "mostly_non_ascii_text" in p.review_reasons
    assert "non_ascii_removed" in [w["code"] for w in p.warnings]


@pytest.mark.req("R-16")
def test_a_few_foreign_characters_in_english_text_do_not_force_a_review(predictor):
    p = predictor.predict(["Wildfire evacuation ordered near the highway 火事"])[0]
    assert "mostly_non_ascii_text" not in p.review_reasons


def test_on_invalid_raise_stops_at_the_first_bad_text_with_its_index(predictor):
    with pytest.raises(InputError) as caught:
        predictor.predict(["fine", "", "also fine"])
    assert caught.value.index == 1 and caught.value.code == "empty_text"


def test_on_invalid_mark_scores_the_rest(predictor):
    out = predictor.predict(["fire", None, "  ", "calm day"], on_invalid="mark")
    assert [p.status for p in out] == ["ok", "rejected", "rejected", "ok"] and out[1].error["code"] == "missing_text" and out[2].decision == "rejected"


@pytest.mark.parametrize("kwargs", [{"on_invalid": "ignore"}])
def test_bad_predict_arguments_are_refused(predictor, kwargs):
    with pytest.raises((ValueError, InputError)):
        predictor.predict(["one text"], **kwargs)
