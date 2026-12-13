"""Reading an uploaded CSV, writing the result CSV, and protecting spreadsheet users from formula injection."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from typing import Any

from tweetclf.app.errors import APIError
from tweetclf.inference.predict import Prediction

ALLOWED_CONTENT_TYPES = {"text/csv", "application/csv", "application/vnd.ms-excel", "text/plain", "application/octet-stream"}
FORMULA_PREFIXES = ("=", "+", "-", "@")
OUTPUT_COLUMNS = ("row", "id", "text", "status", "label", "label_name", "probability", "threshold", "band", "decision", "review_reasons", "warnings", "error_code", "model_version")


@dataclass(frozen=True)
class UploadRow:
    """One data row of the upload (``row`` counts data rows from 1)."""

    row: int
    text: object
    id: str | None


def sanitize_cell(value: object) -> str:
    """Neutralise a cell that a spreadsheet would run as a formula: a leading ``=``, ``+``, ``-`` or ``@``
    (also after leading white space) gets a single quote in front, as does a leading tab or carriage return."""
    text = "" if value is None else str(value)
    if text[:1] in ("\t", "\r") or text.lstrip().startswith(FORMULA_PREFIXES):
        return "'" + text
    return text


def parse_upload(raw: bytes, *, max_bytes: int, max_rows: int) -> list[UploadRow]:
    """Check size, encoding and structure of an uploaded CSV and return its rows; raises ``APIError`` otherwise."""
    if len(raw) > max_bytes:
        raise APIError(413, "file_too_large", f"The file is larger than {max_bytes} bytes.")
    if not raw.strip():
        raise APIError(422, "empty_file", "The file is empty.")
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        raise APIError(422, "encoding_error", "The file is UTF-16. Save it as UTF-8 and upload it again.")
    if b"\x00" in raw:
        raise APIError(422, "binary_content", "The file contains null bytes, so it is not a text file.")
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise APIError(422, "encoding_error", "The file is not valid UTF-8. Save it as UTF-8 and upload it again.") from None
    try:
        records = [record for record in csv.reader(io.StringIO(content, newline="")) if record]
    except csv.Error:
        raise APIError(422, "malformed_csv", "The file is not a valid CSV file, or a cell is longer than 131072 characters.") from None
    if not records:
        raise APIError(422, "empty_file", "The file is empty.")
    header = [name.strip().lower() for name in records[0]]
    if len(set(header)) != len(header):
        raise APIError(422, "duplicate_columns", "Two columns have the same name.")
    if "text" not in header:
        raise APIError(422, "missing_column", "The file needs a column named 'text'.", {"columns_found": len(header)})
    data = records[1:]
    if not data:
        raise APIError(422, "no_rows", "The file has a header but no rows.")
    if len(data) > max_rows:
        raise APIError(422, "too_many_rows", f"The file has {len(data)} rows; the limit is {max_rows}.")
    text_at, id_at = header.index("text"), header.index("id") if "id" in header else None
    rows = []
    for number, record in enumerate(data, start=1):
        ragged = len(record) != len(header)
        text = None if ragged and len(record) <= text_at else record[text_at]
        ident = record[id_at] if id_at is not None and len(record) > id_at else None
        rows.append(UploadRow(number, "" if text is None else text, ident))
    return rows


def build_csv(rows: list[UploadRow], predictions: list[Prediction]) -> bytes:
    """The result file: one line per uploaded row, UTF-8 with a byte-order mark so that Excel shows every character.
    Text and id cells are sanitised against formula injection."""
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\r\n")
    writer.writerow(OUTPUT_COLUMNS)
    for row, prediction in zip(rows, predictions):
        values: dict[str, Any] = {
            "row": row.row,
            "id": sanitize_cell(row.id),
            "text": sanitize_cell(row.text),
            "status": prediction.status,
            "label": "" if prediction.label is None else prediction.label,
            "label_name": prediction.label_name or "",
            "probability": "" if prediction.probability is None else repr(prediction.probability),
            "threshold": prediction.threshold,
            "band": prediction.band or "",
            "decision": prediction.decision,
            "review_reasons": "; ".join(prediction.review_reasons),
            "warnings": "; ".join(w["code"] for w in prediction.warnings),
            "error_code": "" if prediction.error is None else prediction.error["code"],
            "model_version": prediction.model_version,
        }
        writer.writerow([values[name] for name in OUTPUT_COLUMNS])
    return buffer.getvalue().encode("utf-8-sig")
