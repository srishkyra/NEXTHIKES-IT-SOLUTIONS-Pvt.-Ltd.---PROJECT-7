"""Container health check: ask the service on this machine for /health and exit 0 only when it reports status ok."""

from __future__ import annotations

import json
import os
import sys
import urllib.request


def main() -> int:
    url = f"http://127.0.0.1:{os.environ.get('PORT', '8000')}/health"
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            body = json.loads(response.read())
            return 0 if response.status == 200 and body.get("status") == "ok" else 1
    except Exception as error:  # any failure to answer means unhealthy
        print(f"healthcheck: {type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
