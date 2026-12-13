"""A small, hand-picked mutation check: change one thing in a critical module, run the fast tests, and require that they fail.

    python scripts/mutation_check.py --out reports/tests/mutation.json

Each mutant is applied to a COPY of the repository, so the real source is never touched. A mutant that the tests do not
notice ("survived") means a test is missing; the exit code is 1 in that case.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S = "src/tweetclf/"
MUTANTS = [
    ("M01 non-ASCII characters are deleted instead of replaced by a space", S + "preprocessing.py", 'NON_ASCII_RE.sub(" ", text)', 'NON_ASCII_RE.sub("", text)'),
    ("M02 entity decoding stops after one round", S + "preprocessing.py", "for _ in range(3):", "for _ in range(1):"),
    ("M03 the threshold is exclusive", S + "models.py", "int(probability >= self.threshold)", "int(probability > self.threshold)"),
    ("M04 the lower band edge is treated as confident", S + "models.py", "probability < self.band_low or", "probability <= self.band_low or"),
    ("M05 a text of exactly the limit is truncated", S + "inference/validation.py", "if original_length > max_chars:", "if original_length >= max_chars:"),
    ("M06 mostly-non-ASCII needs 90 percent instead of 50", S + "inference/validation.py", "MOSTLY_NON_ASCII = 0.5", "MOSTLY_NON_ASCII = 0.9"),
    ("M07 a leading @ is not neutralised in result files", S + "app/csvio.py", 'FORMULA_PREFIXES = ("=", "+", "-", "@")', 'FORMULA_PREFIXES = ("=", "+", "-")'),
    ("M08 the nosniff header is wrong", S + "app/security.py", 'headers["X-Content-Type-Options"] = "nosniff"', 'headers["X-Content-Type-Options"] = "sniff"'),
    ("M09 the rate limit allows one request too many", S + "app/security.py", "if len(hits) >= self.limit:", "if len(hits) > self.limit:"),
    ("M10 the model file hash is not compared with the metadata", S + "io.py", 'if digest != metadata["artifact_sha256"]:', "if False:"),
    ("M11 the uncertain band no longer sends a text to a person", S + "inference/predict.py", '(["uncertain_band"] if band == "uncertain" else [])', "[]"),
    (
        "M12 word and character columns are joined in the other order",
        S + "features.py",
        "[self.word_vectorizer.transform(texts), self.char_vectorizer.transform(texts)]",
        "[self.char_vectorizer.transform(texts), self.word_vectorizer.transform(texts)]",
    ),
    ("M13 the explained probability is the sigmoid of the mean log-odds", S + "inference/explain.py", "float(_sigmoid(fold_logits).mean())", "float(_sigmoid(fold_logits.mean()))"),
    ("M14 a zero rate limit count is accepted", S + "app/config.py", "if count < 1 or seconds < 1:", "if count < 0 or seconds < 1:"),
    ("M15 empty histogram bins are not floored", S + "inference/drift.py", "np.clip(ref / ref.sum(), epsilon, None)", "ref / ref.sum()"),
    ("M16 a path in the artifact name is accepted", S + "io.py", "if Path(name).name != name:", "if False:"),
]
FAST = ["-m", "not perf and not slow and not ui and not smoke", "-k", "not real_server", "-x", "-q", "-p", "no:cacheprovider", "--no-header"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="reports/tests/mutation.json")
    args = parser.parse_args()
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "repo"
        shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns(".git", ".venv*", "__pycache__", ".import_linter_cache", ".pytest_cache", "ui", "tests_out"))
        env = {**os.environ, "PYTHONPATH": str(copy / "src")}
        for name, rel, old, new in MUTANTS:
            path = copy / rel
            original = path.read_text(encoding="utf-8")
            if original.count(old) != 1:
                results.append({"mutant": name, "file": rel, "killed": None, "note": f"the text to change occurs {original.count(old)} times"})
                continue
            path.write_text(original.replace(old, new), encoding="utf-8")
            started = time.perf_counter()
            run = subprocess.run([sys.executable, "-m", "pytest", "tests", *FAST], cwd=copy, env=env, capture_output=True, text=True, timeout=900)
            path.write_text(original, encoding="utf-8")
            failed = [line.split(" ")[1] for line in run.stdout.splitlines() if line.startswith("FAILED ")]
            results.append({"mutant": name, "file": rel, "killed": run.returncode != 0, "first_failing_test": failed[0] if failed else None, "seconds": round(time.perf_counter() - started, 1)})
    summary = {"total": len(results), "killed": sum(r["killed"] is True for r in results), "survived": [r["mutant"] for r in results if r["killed"] is False], "not_applied": [r["mutant"] for r in results if r["killed"] is None], "mutants": results}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "mutants"}))
    return 0 if summary["killed"] == summary["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
