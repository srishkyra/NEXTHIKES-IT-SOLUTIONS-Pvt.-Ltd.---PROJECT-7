"""Write the current digest of the base image into the FROM lines of the Dockerfile.

    python scripts/pin_base_image.py                          # asks Docker for the digest of python:3.13-slim
    python scripts/pin_base_image.py --digest sha256:<64 hex> # or give it (for example from the registry page)

Why a script: a base image tag moves; a digest does not. Run it again only when you decide to update the base image
(then rebuild, re-run the container checks and the Trivy scan).
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FROM = re.compile(r"^(FROM\s+python:3\.13-slim)(@sha256:[0-9a-f]{64})?(\s+AS\s+\S+)\s*$", re.M | re.I)


def digest_from_docker(image: str) -> str:
    """The manifest-list digest (valid for every platform), from the registry."""
    out = subprocess.run(["docker", "buildx", "imagetools", "inspect", image, "--format", "{{json .Manifest.Digest}}"], capture_output=True, text=True)
    text = out.stdout.strip().strip('"')
    if out.returncode != 0 or not re.fullmatch(r"sha256:[0-9a-f]{64}", text):
        raise SystemExit(f"could not read the digest of {image} from Docker: {out.stderr.strip()[:300] or out.stdout.strip()[:300]}")
    return text


def pin(text: str, digest: str) -> str:
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest) or set(digest[7:]) == {"0"}:
        raise ValueError(f"not a usable digest: {digest}")
    new, count = FROM.subn(lambda m: f"{m.group(1)}@{digest}{m.group(3)}", text)
    if count != 2:
        raise ValueError(f"expected two FROM python:3.13-slim lines, found {count}")
    return new


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dockerfile", default=str(ROOT / "Dockerfile"))
    parser.add_argument("--image", default="python:3.13-slim")
    parser.add_argument("--digest", default=None)
    args = parser.parse_args()
    path = Path(args.dockerfile)
    digest = args.digest or digest_from_docker(args.image)
    path.write_text(pin(path.read_text(encoding="utf-8"), digest), encoding="utf-8")
    print(f"pinned {args.image} to {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
