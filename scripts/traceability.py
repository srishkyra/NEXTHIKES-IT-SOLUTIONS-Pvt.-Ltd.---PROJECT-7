"""Requirements-to-evidence traceability matrix from the req("R-nn") markers and the JUnit results.

    python scripts/traceability.py --junit reports/tests/junit_run3.xml reports/tests/junit_perf.xml --gates reports/gate_log.json

A requirement is VERIFIED when at least one test marked with it passed and none of its tests failed. A requirement with no
passing test is UNVERIFIED (never "assumed fine"); a requirement with a failing test is FAILING; a requirement the owner took
out of scope is WITHDRAWN. The notebook gate evidence is listed in its own column and does not change the test status.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_junit(paths: list[Path]) -> dict[str, dict]:
    """test id -> {outcome, reqs, kinds}. A test passes only if it passed in every file that contains it."""
    tests: dict[str, dict] = {}
    for path in paths:
        for case in ET.parse(path).getroot().iter("testcase"):
            name = f"{case.get('classname')}::{case.get('name')}"
            props = {p.get("name"): p.get("value") for p in case.iter("property")}
            outcome = "failed" if (case.find("failure") is not None or case.find("error") is not None) else "skipped" if case.find("skipped") is not None else "passed"
            entry = tests.setdefault(name, {"outcome": outcome, "reqs": [r for r in props.get("reqs", "").split(",") if r], "kinds": props.get("kinds", "")})
            if outcome == "failed" or (outcome == "skipped" and entry["outcome"] == "passed"):
                entry["outcome"] = outcome
    return tests


def section_tokens(text: str) -> list[str]:
    return re.findall(r"\d+(?:\.\d+)*", text)


def gates_for(sections: str, gates: dict) -> tuple[list[str], str]:
    """The notebook gates that cover the listed sections: gate 5 covers 5.1; gate 12.4 covers section 12."""
    if "to" in sections:
        covered = [g for g in gates]
    else:
        covered = sorted({g for g in gates for s in section_tokens(sections) if s == g or s.startswith(g + ".") or g.startswith(s + ".")}, key=lambda x: [int(p) for p in x.split(".")])
    if not covered:
        return [], "no gate record"
    return covered, "all passed" if all(gates[g].get("checks") == gates[g].get("passed") for g in covered) else "some failed"


def build(requirements: Path, junit: list[Path], gates: dict) -> list[dict]:
    tests = read_junit(junit)
    rows = []
    for req in csv.DictReader(requirements.open(encoding="utf-8")):
        mine = {name: t for name, t in tests.items() if req["id"] in t["reqs"]}
        passed = sorted(n for n, t in mine.items() if t["outcome"] == "passed")
        failed = sorted(n for n, t in mine.items() if t["outcome"] == "failed")
        skipped = sorted(n for n, t in mine.items() if t["outcome"] == "skipped")
        if req["scope"] == "withdrawn":
            status = "WITHDRAWN"
        elif failed:
            status = "FAILING"
        elif passed:
            status = "VERIFIED"
        else:
            status = "UNVERIFIED"
        covered, gate_status = gates_for(req["sections"], gates)
        rows.append(
            {
                "requirement": req["id"],
                "title": req["requirement"],
                "source": req["source"],
                "deliverable (notebook section)": req["sections"],
                "planned evidence": req["planned_evidence"],
                "tests passed": len(passed),
                "tests failed": len(failed),
                "tests skipped": len(skipped),
                "status": status,
                "notebook gates": ", ".join(covered),
                "notebook gate status": gate_status,
                "kinds": ",".join(sorted({k for n in passed for k in tests[n]["kinds"].split(",") if k})),
                "scope note": req["scope_note"],
                "_passed_tests": passed,
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--requirements", default=str(ROOT / "configs" / "requirements.csv"))
    parser.add_argument("--junit", nargs="+", required=True)
    parser.add_argument("--gates", default=None, help="JSON written by the notebook: {gate: {checks, passed}}")
    parser.add_argument("--out", default=str(ROOT / "reports" / "traceability"))
    args = parser.parse_args()
    gates = json.loads(Path(args.gates).read_text(encoding="utf-8")) if args.gates and Path(args.gates).is_file() else {}
    rows = build(Path(args.requirements), [Path(p) for p in args.junit], gates)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    columns = [c for c in rows[0] if not c.startswith("_")]
    with out.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    counts = {s: sum(r["status"] == s for r in rows) for s in ("VERIFIED", "UNVERIFIED", "FAILING", "WITHDRAWN")}
    out.with_suffix(".json").write_text(
        json.dumps({"counts": counts, "unverified": [r["requirement"] for r in rows if r["status"] == "UNVERIFIED"], "rows": [{k: v for k, v in r.items() if not k.startswith("_") or k == "_passed_tests"} for r in rows]}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(counts))
    return 0 if not counts["FAILING"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
