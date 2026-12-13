"""Cross-deliverable consistency audit (Section 12.10, AC-16): every document quotes the numbers of reports/results.json.

    python scripts/consistency_audit.py README.md reports/NextHikes_Project7_Report.docx reports/NextHikes_Project7_Presentation.pptx

The facts come from results.json (the confusion counts, the decision threshold, the test size) and the reload reference
(the model hash). Each document is read as text (Markdown, HTML, notebook markdown cells, Word and PowerPoint through
their XML) and checked two ways: the required facts appear, and no number written next to a fact's keyword contradicts
it. A document that does not exist yet is reported as pending, never as passed. Exit code 0: no document failed.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def find_value(obj: Any, key: str) -> Any:
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for value in obj.values():
            found = find_value(value, key)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for value in obj:
            found = find_value(value, key)
            if found is not None:
                return found
    return None


def facts(threshold: float | None) -> dict[str, Any]:
    results = json.loads((ROOT / "reports" / "results.json").read_text(encoding="utf-8"))
    counts = results["confusion_matrix"]["counts"]
    meta = json.loads((ROOT / "reports" / "reload_reference.json").read_text(encoding="utf-8"))["meta"]
    found = {k: int(counts[k]) for k in ("tn", "fp", "fn", "tp")}
    found["n_test"] = sum(found.values())
    found["threshold"] = float(threshold if threshold is not None else find_value(results, "threshold"))
    found["model"] = str(meta["model_sha256"])[:12]
    return found


def load_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in (".md", ".txt", ".html", ".htm"):
        return path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".ipynb":
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        return "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")
    if suffix in (".docx", ".pptx"):
        with zipfile.ZipFile(path) as archive:
            names = sorted(n for n in archive.namelist() if n == "word/document.xml" or re.match(r"ppt/(slides|notesSlides)/\w+\d+\.xml$", n))
            xml = "\n".join(archive.read(n).decode("utf-8", "replace") for n in names)
        xml = re.sub(r"</w:p>|</a:p>", "\n", xml)
        return html.unescape(re.sub(r"<[^>]+>", "", xml))
    raise ValueError(f"unsupported file type: {suffix}")


def has_number(text: str, value: int) -> bool:
    return any(re.search(r"(?<![\d.,])" + re.escape(form) + r"(?!\d)", text) for form in {f"{value:,}", str(value)})


def audit(text: str, f: dict[str, Any], required: list[str]) -> tuple[list[str], list[str]]:
    present = {
        "tn": has_number(text, f["tn"]),
        "fp": has_number(text, f["fp"]),
        "fn": has_number(text, f["fn"]),
        "tp": has_number(text, f["tp"]),
        "n_test": has_number(text, f["n_test"]),
        "threshold": bool(re.search(r"(?<![\d.])" + re.escape(f"{f['threshold']:.2f}") + r"(?!\d)", text)),
        "model": f["model"] in text,
    }
    missing = [k for k in required if not present.get(k, False)]
    problems: list[str] = []
    for m in re.finditer(r"threshold\D{0,40}?(\d+\.\d+)", text, re.IGNORECASE):
        if abs(float(m.group(1)) - f["threshold"]) > 0.005:
            problems.append(f"threshold written as {m.group(1)}")
    for m in re.finditer(r"(\d[\d,]*)\s+(?:unseen|held-out|test|never-seen)\s+tweets", text, re.IGNORECASE):
        if int(m.group(1).replace(",", "")) != f["n_test"]:
            problems.append(f"test size written as {m.group(1)}")
    for m in re.finditer(r"\bmodel\b[^\n]{0,30}?\b([0-9a-f]{12})\b", text, re.IGNORECASE):
        if m.group(1).lower() != f["model"]:
            problems.append(f"model hash written as {m.group(1)}")
    for m in re.finditer(r"\b(TN|FP|FN|TP)\b\W{0,3}(\d[\d,]*)", text):
        if int(m.group(2).replace(",", "")) != f[m.group(1).lower()]:
            problems.append(f"{m.group(1)} written as {m.group(2)}")
    return missing, problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("documents", nargs="+")
    parser.add_argument("--require", default="tn,fp,fn,tp,threshold,n_test")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--report", default="reports/consistency_report.json")
    args = parser.parse_args()
    f = facts(args.threshold)
    required = [r.strip() for r in args.require.split(",") if r.strip()]
    documents = []
    for name in args.documents:
        path = Path(name) if Path(name).is_absolute() else ROOT / name
        if not path.exists():
            documents.append({"document": name, "status": "pending", "missing": [], "contradictions": [], "detail": "does not exist yet"})
            continue
        try:
            missing, problems = audit(load_text(path), f, required)
        except (ValueError, KeyError, zipfile.BadZipFile) as error:
            documents.append({"document": name, "status": "failed", "missing": [], "contradictions": [], "detail": f"could not be read: {error}"})
            continue
        status = "passed" if not missing and not problems else "failed"
        documents.append({"document": name, "status": status, "missing": missing, "contradictions": problems, "detail": ""})
    for d in documents:
        print(f"[{d['status']:7}] {d['document']}: missing {d['missing'] or 'nothing'}, contradictions {d['contradictions'] or 'none'} {d['detail']}")
    report = {"facts": f, "required": required, "documents": documents, "passed": all(d["status"] != "failed" for d in documents)}
    out = Path(args.report) if Path(args.report).is_absolute() else ROOT / args.report
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
