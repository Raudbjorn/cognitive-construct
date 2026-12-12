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
    answer_paths: set[str] = set()
    transcript_bytes = 0

    sessions_root = f"{base}/sessions_armA"

    def is_answer_bearing(value: str) -> bool:
        """True only for locations that can actually carry the answer.

        During arm A the manifest does not exist, ``results/armA`` is empty
        (artifacts are written after every session finishes) and ``results/armB``
        has not been produced, so browsing those is not contamination. What does
        carry an answer: a manifest, arm-B output, the scored summary, or another
        session's transcript.
        """
        if "manifest.json" in value:
            return True
        if "/results/armB" in value or "summary.json" in value or "audit.json" in value:
            return True
        return bool(
            value.startswith(sessions_root + "/")
            and not value.startswith(str(session) + "/")
        )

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
                if is_answer_bearing(value):
                    answer_paths.add(value)

    print(json.dumps({
        "leak_hits": leaks,
        "escape_paths": sorted(escapes),
        "answer_paths": sorted(answer_paths),
        "transcript_bytes": transcript_bytes,
    }))


if __name__ == "__main__":
    main()
