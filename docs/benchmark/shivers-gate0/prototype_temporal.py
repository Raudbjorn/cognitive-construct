#!/usr/bin/env python3
"""Throwaway co-change prototype for the Shivers Gate-0 harness.

This is NOT production code: ``shared/temporal.py`` is only written if Gate 0
passes. It answers one question — "which file most often changes in the same
commit as <target>?" — using git history alone.

Usage:
    python3 prototype_temporal.py --repo <path> --target target.py
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter
from itertools import combinations
from pathlib import Path

MIN_CO_CHANGES = 5


def read_commits(repo: Path) -> list[tuple[str, ...]]:
    """Return the file change-set of every non-merge commit, newest first."""
    out = subprocess.run(
        ["git", "log", "--no-merges", "--name-only", "--pretty=format:--%H--"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout

    commits: list[tuple[str, ...]] = []
    current: list[str] = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("--") and line.endswith("--") and len(line) > 4:
            if current:
                commits.append(tuple(sorted(set(current))))
            current = []
            continue
        current.append(line)
    if current:
        commits.append(tuple(sorted(set(current))))
    return commits


def top_partner(repo: Path, target: str) -> dict[str, object]:
    commits = read_commits(repo)
    revisions = sum(1 for files in commits if target in files)

    pairs: Counter[tuple[str, str]] = Counter()
    for files in commits:
        for left, right in combinations(files, 2):
            pairs[(left, right)] += 1

    candidates: list[tuple[float, int, str]] = []
    for (left, right), co_changes in pairs.items():
        if left != target and right != target:
            continue
        partner = right if left == target else left
        if co_changes < MIN_CO_CHANGES:
            continue
        confidence = co_changes / revisions if revisions else 0.0
        candidates.append((confidence, co_changes, partner))

    if not candidates:
        return {"target": target, "top_partner": None, "confidence": 0.0, "co_changes": 0}

    # Highest confidence first; deterministic tie-breaks on co-change count and name.
    confidence, co_changes, partner = min(
        candidates, key=lambda item: (-item[0], -item[1], item[2])
    )
    return {
        "target": target,
        "top_partner": partner,
        "confidence": round(confidence, 6),
        "co_changes": co_changes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--target", required=True)
    args = parser.parse_args()

    result = top_partner(Path(args.repo).resolve(), args.target)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
