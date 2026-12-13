"""Check the serving model file against its metadata and against a pinned hash, using only the standard library.

    python scripts/verify_model.py --model-dir models/serving --expected <sha256 of the .joblib file>

Used twice: while the image is built (a damaged or wrong model stops the build) and, through the service's own loader and
TWEETCLF_EXPECTED_SHA256, again when the container starts. Exit code 0 means the file is the pinned one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(model_dir: Path, expected: str | None) -> list[str]:
    """Return the problems found (an empty list means the model file is the pinned one)."""
    problems: list[str] = []
    if not expected:
        return ["no expected hash was given: refusing to accept an unpinned model"]
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        return [f"the expected hash is not 64 lower-case hexadecimal characters: {expected[:20]!r}"]
    try:
        metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
        artifact = model_dir / metadata["artifact_file"]
    except (OSError, ValueError, KeyError) as error:
        return [f"metadata.json could not be read: {error}"]
    if not artifact.is_file():
        return [f"the model file {artifact.name} is missing"]
    actual = sha256_file(artifact)
    if actual != metadata.get("artifact_sha256"):
        problems.append(f"the model file does not match its metadata: {actual[:12]} is not {str(metadata.get('artifact_sha256'))[:12]}")
    if actual != expected:
        problems.append(f"the model file is not the pinned one: {actual[:12]} is not {expected[:12]}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", default="models/serving")
    parser.add_argument("--expected", default=None)
    args = parser.parse_args()
    problems = verify(Path(args.model_dir), args.expected)
    for problem in problems:
        print(f"verify_model: {problem}", file=sys.stderr)
    if not problems:
        print(f"verify_model: ok ({args.expected[:12]})")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
