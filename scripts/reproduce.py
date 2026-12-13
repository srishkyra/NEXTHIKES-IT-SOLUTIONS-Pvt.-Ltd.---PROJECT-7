"""Fresh-run reproduction (AC-04 and AC-05): execute the whole notebook from the top, twice, on copies of the project, and compare.

    python scripts/reproduce.py --notebook "NextHikes Solutions - Notebook - 2.ipynb"
    python scripts/reproduce.py --self-test            # proves the checks themselves on four tiny notebooks (good, error cell, unseeded number, writes into the original project)

Each run: copy the project into a new folder, delete the files the notebook must regenerate (--regenerate), execute every
cell in a new kernel (nbclient, the engine behind nbmake and papermill) with a different PYTHONHASHSEED, then check
  AC-04  no cell raised an error, and the execution counts of the code cells are exactly 1..N in order;
  AC-05  the data, split and test-id hashes, every feature-matrix hash and every classical test metric are equal between the two runs
         and equal to the values of the original project.
The report goes to reports/reproduce_report.json. The model hash and the predictions hash are reported as extra information.
Run it inside a fresh virtual environment (make reproduce builds one); the notebook's own folder is never modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IGNORE = shutil.ignore_patterns(".git", ".venv*", "__pycache__", ".ipynb_checkpoints", "node_modules", ".pytest_cache", ".import_linter_cache", "executed")
DEFAULT_REGENERATE = ("reports/results.json", "reports/reload_reference.json")
FEATURE_HASHES = "configs/feature_matrix_hashes.json"
RESULTS = "reports/results.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def collect(project: Path) -> dict:
    """The values AC-05 compares, read from a project folder after a run."""
    out: dict = {"required": {}, "extra": {}}
    results_path = project / RESULTS
    if results_path.is_file():
        r = json.loads(results_path.read_text(encoding="utf-8"))
        for key in ("data_hash", "split_hash", "test_ids_sha256"):
            out["required"][f"data.{key}"] = r.get("data", {}).get(key)
        for name, m in r.get("test_metrics", {}).items():
            out["required"][f"metric.{name}"] = m.get("estimate")
        for name, value in r.get("confusion_matrix", {}).get("counts", {}).items():
            out["required"][f"confusion.{name}"] = value
        for key in ("model_sha256", "predictions_sha256"):
            out["extra"][f"identity.{key}"] = r.get("identity", {}).get(key)
    features = project / FEATURE_HASHES
    if features.is_file():
        for name, entry in json.loads(features.read_text(encoding="utf-8")).items():
            out["required"][f"features.{name}.matrix_sha256"] = entry.get("matrix_sha256")
    return out


def differences(a: dict, b: dict, label_a: str, label_b: str) -> list[str]:
    found = []
    for key in sorted(set(a) | set(b)):
        x, y = a.get(key), b.get(key)
        same = (abs(x - y) <= 1e-15 * max(1.0, abs(x))) if isinstance(x, float) and isinstance(y, float) else x == y
        if not same:
            found.append(f"{key}: {label_a} {x!r} but {label_b} {y!r}")
    return found


def check_notebook(nb) -> dict:
    """AC-04 on an executed notebook: error cells and execution counts."""
    errors, counts, code_cells = [], [], 0
    for index, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        if cell.source.strip():
            code_cells += 1
            counts.append(cell.get("execution_count"))
        for output in cell.get("outputs", []):
            if output.get("output_type") == "error":
                errors.append({"cell": index, "error": output.get("ename"), "message": str(output.get("evalue"))[:300]})
    return {"code_cells": code_cells, "error_cells": errors, "execution_counts_one_to_n": counts == list(range(1, len(counts) + 1))}


def execute(notebook: Path, workdir: Path, hash_seed: str, env_extra: dict[str, str], timeout: int, kernel: str, executed_out: Path | None) -> tuple[dict, float]:
    import nbformat
    from nbclient import NotebookClient

    nb = nbformat.read(workdir / notebook.name, as_version=4)
    os.environ["PYTHONHASHSEED"] = hash_seed  # the kernel is started from this process and inherits it
    for k, v in env_extra.items():
        os.environ[k] = v
    started = time.perf_counter()
    client = NotebookClient(nb, timeout=timeout, kernel_name=kernel, allow_errors=True, resources={"metadata": {"path": str(workdir)}})
    client.execute()
    seconds = time.perf_counter() - started
    if executed_out is not None:
        executed_out.parent.mkdir(parents=True, exist_ok=True)
        nbformat.write(nb, executed_out)
    return check_notebook(nb), seconds


def snapshot(project: Path) -> dict[str, tuple[int, int]]:
    """Size and modification time of every file: a run that writes into the ORIGINAL project (a hard-coded path) changes this."""
    found = {}
    for path in project.rglob("*"):
        rel = path.relative_to(project)
        if path.is_file() and not any(part in {".git", "__pycache__", "executed", ".ipynb_checkpoints", ".pytest_cache"} or part.startswith(".venv") for part in rel.parts):
            stat = path.stat()
            found[str(rel)] = (stat.st_size, stat.st_mtime_ns)
    return found


def reproduce(project: Path, notebook_name: str, regenerate: list[str], runs: int, timeout: int, kernel: str, env_extra: dict[str, str], keep_executed: Path | None) -> dict:
    notebook = project / notebook_name
    original = collect(project)
    before = snapshot(project)
    report: dict = {"notebook": notebook_name, "runs": [], "original": original, "regenerated": regenerate}
    with tempfile.TemporaryDirectory(prefix="reproduce-") as tmp:
        for k in range(1, runs + 1):
            workdir = Path(tmp) / f"run{k}"
            shutil.copytree(project, workdir, ignore=IGNORE)
            for rel in regenerate:
                target = workdir / rel
                if target.is_file():
                    target.unlink()
            seed = str(1000 + k)
            check, seconds = execute(notebook, workdir, seed, env_extra, timeout, kernel, (keep_executed / f"run{k}.ipynb") if keep_executed else None)
            missing = [rel for rel in regenerate if not (workdir / rel).is_file()]
            report["runs"].append({"run": k, "hash_seed": seed, "seconds": round(seconds, 1), **check, "not_regenerated": missing, "collected": collect(workdir)})
    touched = sorted(k for k in set(before) | set(snapshot(project)) if before.get(k) != snapshot(project).get(k))
    report["original_project_untouched"] = not touched
    report["touched_files"] = touched[:20]
    first, second = report["runs"][0], report["runs"][-1]
    report["ac04"] = {
        "passed": not touched and all(not r["error_cells"] and r["execution_counts_one_to_n"] and not r["not_regenerated"] for r in report["runs"]),
        "error_cells": sum(len(r["error_cells"]) for r in report["runs"]),
        "counts_ok": all(r["execution_counts_one_to_n"] for r in report["runs"]),
    }
    diffs = differences(first["collected"]["required"], second["collected"]["required"], "run 1", f"run {runs}") + differences(original["required"], first["collected"]["required"], "original", "run 1")
    empty = not original["required"] or not first["collected"]["required"]
    report["ac05"] = {"passed": (not diffs) and (not empty), "compared_values": len(original["required"]), "differences": diffs[:20], "extra_information": {"identical_model_hash": first["collected"]["extra"] == second["collected"]["extra"]}}
    report["passed"] = bool(report["ac04"]["passed"] and report["ac05"]["passed"])
    return report


# ------------------------------------------------------------------------------------------------ the self-test
TOY_NOTEBOOK = """
import json, hashlib, random, numpy as np
from pathlib import Path
{mode_setup}
rng = np.random.default_rng(42)
values = rng.random(1000)
Path("reports").mkdir(exist_ok=True); Path("configs").mkdir(exist_ok=True)
data_hash = hashlib.sha256(values.tobytes()).hexdigest()
metric = float(values[:500].mean()) + {noise}
results = {{"data": {{"data_hash": data_hash, "split_hash": hashlib.sha256(values[:10].tobytes()).hexdigest(), "test_ids_sha256": "x"}},
           "test_metrics": {{"F1": {{"estimate": metric}}}}, "confusion_matrix": {{"counts": {{"tp": 3, "tn": 4, "fp": 1, "fn": 2}}}}, "identity": {{"model_sha256": "m", "predictions_sha256": "p"}}}}
Path("reports/results.json").write_text(json.dumps(results)); Path("configs/feature_matrix_hashes.json").write_text(json.dumps({{"linear_A": {{"matrix_sha256": data_hash}}}}))
"""


def make_toy(folder: Path, name: str, noise: str, error: bool, leak: str | None = None) -> None:
    import nbformat
    from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

    cells = [new_markdown_cell("toy"), new_code_cell(TOY_NOTEBOOK.format(noise=noise, mode_setup="")), new_code_cell("print('second cell')")]
    if error:
        cells.append(new_code_cell("raise ValueError('a deliberate error cell')"))
    if leak:
        cells.append(new_code_cell(f"from pathlib import Path; Path(r'{leak}').write_text('written outside the copy')"))
    cells.append(new_code_cell("print('last cell')"))
    nbformat.write(new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}), folder / name)


def self_test(kernel: str) -> dict:
    """Four tiny notebooks: a good one must pass both checks, one with an error cell and one that writes into the original project must fail AC-04, one with an unseeded number must fail AC-05."""
    scenarios = {"good": ("0.0", False, True, True, False), "error cell": ("0.0", True, False, True, False), "unseeded number": ("random.random()", False, True, False, False), "writes into the original project": ("0.0", False, False, True, True)}
    out = {}
    for name, (noise, error, expect04, expect05, leak) in scenarios.items():
        with tempfile.TemporaryDirectory(prefix="repro-selftest-") as tmp:
            project = Path(tmp) / "project"
            project.mkdir()
            make_toy(project, "toy.ipynb", noise, error, str(project / "leak.txt") if leak else None)
            # the "original" results come from one more execution of the same notebook, as in a real project
            original = project / "original"
            shutil.copytree(project, original, ignore=IGNORE)
            execute(project / "toy.ipynb", original, "7", {}, 120, kernel, None)
            for rel in ("reports", "configs"):
                if (original / rel).is_dir():
                    shutil.copytree(original / rel, project / rel)
            shutil.rmtree(original)
            report = reproduce(project, "toy.ipynb", ["reports/results.json"], 2, 120, kernel, {}, None)
        got04, got05 = report["ac04"]["passed"], report["ac05"]["passed"]
        out[name] = {
            "expected_ac04": expect04,
            "got_ac04": got04,
            "expected_ac05": expect05,
            "got_ac05": got05,
            "ok": (got04 == expect04 and got05 == expect05),
            "differences": report["ac05"]["differences"][:2],
            "error_cells": report["ac04"]["error_cells"],
        }
    return {"scenarios": out, "passed": all(v["ok"] for v in out.values())}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--notebook", help="notebook file name, inside the project folder")
    parser.add_argument("--project", default=str(ROOT))
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--regenerate", nargs="*", default=list(DEFAULT_REGENERATE), help="files that are deleted in each copy and must be written again by the notebook")
    parser.add_argument("--env", nargs="*", default=[], help="KEY=VALUE pairs for the kernel (for example a fast-mode switch of the notebook)")
    parser.add_argument("--timeout", type=int, default=14400, help="seconds allowed for each cell")
    parser.add_argument("--kernel", default="python3")
    parser.add_argument("--report", default="reports/reproduce_report.json")
    parser.add_argument("--keep-executed", default=None, help="folder for the executed copies of the notebook")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        result = self_test(args.kernel)
        print(json.dumps(result))
        return 0 if result["passed"] else 1
    if not args.notebook:
        parser.error("--notebook is required")
    project = Path(args.project).resolve()
    report = reproduce(project, args.notebook, args.regenerate, args.runs, args.timeout, args.kernel, dict(p.split("=", 1) for p in args.env), Path(args.keep_executed) if args.keep_executed else None)
    out = Path(args.report) if Path(args.report).is_absolute() else project / args.report
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "ac04": report["ac04"], "ac05": {k: report["ac05"][k] for k in ("passed", "compared_values", "differences")}}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
