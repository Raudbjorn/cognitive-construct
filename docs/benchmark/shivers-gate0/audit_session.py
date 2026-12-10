#!/usr/bin/env python3
"""Audit one arm-A session directory before it is deleted.

Reports two things:

* ``leak_hits`` — matches of the repo-context leak pattern, after masking the
  harness base path **and its basename** (the basename alone is enough for a
  session to quote it, which produced false positives).
* ``escape_paths`` — absolute paths the session touched that are outside both
  its fixture repository and its own session directory. A workspace escape
  invalidates the run: the harness keeps arm-B answers and other sessions'
  transcripts under the base directory.

Usage:
    python3 audit_session.py --session-dir DIR --repo REPO --base BASE --leak-pat REGEX
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

PATH_KEY_RE = re.compile(r'"(?:path|searchPath|scopePath|cwd|resolvedPath)"\s*:\s*"([^"]+)"')
PATH_TOKEN_RE = re.compile(r"/(?:[\w.\-]+/)+[\w.\-]+")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-dir", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--leak-pat", required=True)
    args = parser.parse_args()

    session = Path(args.session_dir).resolve()
    repo = str(Path(args.repo).resolve())
    base = str(Path(args.base).resolve())
    base_name = Path(base).name
    leak = re.compile(args.leak_pat, re.IGNORECASE)

    allowed_prefixes = (repo, str(session))
    leaks = 0
    escapes: set[str] = set()
    transcript_bytes = 0

    for path in sorted(session.rglob("*")):
        if not path.is_file():
            continue
        try:
            text = path.read_text(errors="replace")
        except OSError:
            continue
        if path.suffix == ".jsonl":
            transcript_bytes += len(text.encode("utf-8", errors="replace"))

        masked = text.replace(base, "<BASE>").replace(base_name, "<BASE>")
        leaks += len(leak.findall(masked))

        candidates = set(PATH_KEY_RE.findall(text)) | set(PATH_TOKEN_RE.findall(text))
        for value in candidates:
            if not value.startswith("/"):
                continue
            if any(value == prefix or value.startswith(prefix + "/") for prefix in allowed_prefixes):
                continue
            # Only harness-owned locations count as escapes; incidental system
            # paths (/usr, /etc, ...) are not contamination.
            if value.startswith(base) or "/results/" in value or "/sessions_" in value:
                escapes.add(value)

    print(json.dumps({
        "leak_hits": leaks,
        "escape_paths": sorted(escapes),
        "transcript_bytes": transcript_bytes,
    }))


if __name__ == "__main__":
    main()
