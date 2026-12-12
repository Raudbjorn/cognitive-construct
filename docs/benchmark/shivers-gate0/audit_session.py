#!/usr/bin/env python3
"""Audit one arm-A session directory before it is deleted.

Reports four things:

* ``leak_hits`` — matches of the broad plan pattern (reported, not enforced).
  It contains bare words like ``temporal`` and ``associative`` that a model
  reasoning about co-change uses constantly, so it over-counts by design.
* ``leak_hits_strict`` — matches of the repo-identifier pattern (enforced).
  This is what "repo context leaked into arm A" actually means: a skill name,
  a repo path, a manifest, or an injected memory block.
* ``leak_breakdown`` — per-token counts for the broad pattern, so an
  over-count is visible rather than inferred.
* ``escape_paths`` / ``answer_paths`` — absolute paths the session touched
  outside its fixture repo and its own session directory. An escape counts as
  answer-bearing only when the path both could carry the answer **and existed
  at audit time**; arm A runs before the manifest, arm-B output and the scored
  summary exist, so a probe of those paths is not contamination.

Usage:
    python3 audit_session.py --session-dir DIR --repo REPO --base BASE \
        --leak-pat REGEX --strict-leak-pat REGEX
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

PATH_KEY_RE = re.compile(r'"(?:path|searchPath|scopePath|cwd|resolvedPath)"\s*:\s*"([^"]+)"')
PATH_TOKEN_RE = re.compile(r"/(?:[\w.\-]+/)+[\w.\-]+")
# Only tokens under a real filesystem root are paths; the token regex also
# matches prose fragments such as "/grep/glob" in help text and URL paths in
# error messages, which are not reads.
FS_ROOTS = (
    "/tmp", "/var", "/home", "/root", "/usr", "/etc", "/opt", "/srv",
    "/mnt", "/media", "/run", "/nix", "/snap", "/dev/shm",
)

DEFAULT_STRICT = (
    r"cognitive-construct|toulmin|volition|rhetoric|inland-empire|encyclopedia|"
    r"shivers|shared/(temporal|blackboard)\.py|(?<![\w-])SKILL\.md|"
    r"<memories>|<mental_models>|Only use memories"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-dir", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--leak-pat", required=True)
    parser.add_argument("--strict-leak-pat", default=DEFAULT_STRICT)
    args = parser.parse_args()

    session = Path(args.session_dir).resolve()
    repo = str(Path(args.repo).resolve())
    base = str(Path(args.base).resolve())
    base_name = Path(base).name
    broad = re.compile(args.leak_pat, re.IGNORECASE)
    strict = re.compile(args.strict_leak_pat, re.IGNORECASE)

    allowed_prefixes = (repo, str(session))
    leaks = 0
    leaks_strict = 0
    breakdown: dict[str, int] = {}
    escapes: set[str] = set()
    answer_paths: set[str] = set()
    strict_samples: list[str] = []
    transcript_bytes = 0

    sessions_root = f"{base}/sessions_armA"

    def is_answer_bearing(value: str) -> bool:
        """True only for locations that can actually carry an answer *now*."""
        omp_home = os.path.expanduser("~/.omp")
        if value.startswith(omp_home + "/"):
            # The harness's own agent directory holds this session's and other
            # sessions' transcripts, which contain repo context and fixture
            # answers. The sandbox masks it; a hit here means the mask failed.
            return Path(value).exists()
        named = (
            "manifest.json" in value
            or "/results/armB" in value
            or "summary.json" in value
            or "audit.json" in value
            or (
                value.startswith(sessions_root + "/")
                and not value.startswith(str(session) + "/")
            )
        )
        if not named:
            return False
        # A probe of a path that does not exist cannot have leaked anything.
        return Path(value).exists()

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
        for match in broad.finditer(masked):
            leaks += 1
            token = match.group(0).lower()
            breakdown[token] = breakdown.get(token, 0) + 1
        leaks_strict += len(strict.findall(masked))
        # A bare count cannot be judged: a strict token may be the model
        # reasoning about a generic concept or a real leak. Keep a few
        # surrounding snippets so the hit can be adjudicated from the report.
        for match in strict.finditer(masked):
            if len(strict_samples) >= 4:
                break
            start = max(0, match.start() - 120)
            end = min(len(masked), match.end() + 120)
            strict_samples.append(masked[start:end].replace("\n", " "))

        candidates = set(PATH_KEY_RE.findall(text)) | set(PATH_TOKEN_RE.findall(text))
        for value in candidates:
            if not value.startswith("/"):
                continue
            if not value.startswith(FS_ROOTS):
                continue
            if any(value == prefix or value.startswith(prefix + "/") for prefix in allowed_prefixes):
                continue
            # Every path outside the session's own repo and session directory is
            # an escape. The previous rule only watched base-relative paths and
            # missed reads of the harness's own session store under ~/.omp.
            escapes.add(value)
            if is_answer_bearing(value):
                answer_paths.add(value)

    print(json.dumps({
        "leak_hits": leaks,
        "leak_hits_strict": leaks_strict,
        "leak_breakdown": breakdown,
        "strict_samples": strict_samples,
        "escape_paths": sorted(escapes),
        "answer_paths": sorted(answer_paths),
        "transcript_bytes": transcript_bytes,
    }))


if __name__ == "__main__":
    main()
