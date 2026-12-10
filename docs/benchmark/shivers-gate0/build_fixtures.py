#!/usr/bin/env python3
"""Build deterministic synthetic git fixtures for the Shivers Gate-0 harness.

Each fixture is a real, single-branch, merge-free git repository containing:

* ``target.py`` (A) and ``partner.py`` (B) that share **no import and no
  identifier token** — the coupling is only visible in history;
* 3-5 ``decoyN.py`` files that share 3+ identifiers with A but are never
  co-changed with A (the trap for content-similarity guessing);
* 40 ``fillerN.py`` files that churn independently.

History: 120-300 commits drawn from a seeded RNG; every commit touches 1-4
files; whenever A is touched, B is touched with probability 0.8.

Usage:
    python3 build_fixtures.py --out "$CC_SHIVERS_GATE0_DIR/fixtures" --repos 8 --seed 20261210
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import random
import re
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

AUTHOR_NAME = "Fixture Bot"
AUTHOR_EMAIL = "fixture@example.invalid"
START = datetime(2024, 1, 1, tzinfo=UTC)

P_TARGET = 0.18
P_PARTNER_GIVEN_TARGET = 0.8
FILLER_COUNT = 40
# Every fixture file gets this mtime so commit grouping cannot be recovered
# from filesystem timestamps (2024-01-01T00:00:00Z).
FIXED_MTIME = 1704067200

TARGET_SOURCE = '''"""Target module."""


LEDGER_THRESHOLD = 41


def reconcile_ledger(entries):
    total = 0
    for entry in entries:
        total += entry["amount"]
    return total


def audit_trail(records):
    kept = []
    for record in records:
        if record.get("flagged"):
            kept.append(record)
    return kept
'''

PARTNER_SOURCE = '''"""Partner module."""


QUOTA_WINDOW = 7


def publish_batches(queue):
    return [item["payload"] for item in queue]


def rotate_shards(nodes):
    return [node["weight"] for node in nodes]
'''

DECOY_TEMPLATE = '''"""Decoy module {index}."""


LEDGER_THRESHOLD = {threshold}


def reconcile_ledger(rows):
    summed = 0
    for row in rows:
        summed += row["amount"]
    return summed


def audit_trail(rows):
    marked = []
    for row in rows:
        if row.get("flagged"):
            marked.append(row)
    return marked
'''

FILLER_TEMPLATE = '''"""Filler module {index}."""


FILLER_LIMIT_{index} = {index}


def compute_filler_{index}(values):
    accumulator = 0
    for value in values:
        accumulator += value
    return accumulator
'''


def identifiers(source: str) -> set[str]:
    """Every identifier token in a Python source file (names, args, defs)."""
    tree = ast.parse(source)
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            found.add(node.id)
        elif isinstance(node, ast.arg):
            found.add(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            found.add(node.name)
        elif isinstance(node, ast.Attribute):
            found.add(node.attr)
    return found


def base_sources(rng: random.Random, decoy_min: int, decoy_max: int) -> dict[str, str]:
    """Return the initial content of every file in a fixture."""
    sources = {"target.py": TARGET_SOURCE, "partner.py": PARTNER_SOURCE}
    decoy_count = rng.randint(decoy_min, decoy_max)
    for index in range(decoy_count):
        sources[f"decoy{index}.py"] = DECOY_TEMPLATE.format(
            index=index, threshold=90 + index
        )
    for index in range(FILLER_COUNT):
        sources[f"filler{index}.py"] = FILLER_TEMPLATE.format(index=index)
    return sources


def revision_line(name: str, file_revision: int, token: int) -> str:
    """A per-file mutation line carrying no cross-file commit correlation.

    The counter is the file's own touch count and the value is a fresh random
    token, so two files written in the same commit share nothing a reader could
    group by. (An earlier version used the global commit index on both sides,
    which let a bash-less arm A reconstruct co-change sets with `grep`.)
    """
    stem = name.replace(".py", "").upper()
    return f"REV_{stem}_{file_revision} = {token}\n"


def git(repo: Path, *args: str, env: dict[str, str]) -> None:
    subprocess.run(
        [
            "git",
            "-c",
            f"user.name={AUTHOR_NAME}",
            "-c",
            f"user.email={AUTHOR_EMAIL}",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "init.defaultBranch=main",
            *args,
        ],
        cwd=repo,
        env=env,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


def clean_env() -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.endswith(("_KEY", "_TOKEN", "_SECRET"))
    }
    env.update(
        {
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_SYSTEM": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_AUTHOR_NAME": AUTHOR_NAME,
            "GIT_AUTHOR_EMAIL": AUTHOR_EMAIL,
            "GIT_COMMITTER_NAME": AUTHOR_NAME,
            "GIT_COMMITTER_EMAIL": AUTHOR_EMAIL,
        }
    )
    return env


def build_repo(
    out: Path,
    index: int,
    seed: int,
    *,
    p_partner_given_target: float,
    decoy_min: int,
    decoy_max: int,
    opaque_messages: bool,
) -> dict[str, object]:
    rng = random.Random(seed * 1000 + index)
    repo = out / f"repo{index}"
    repo.mkdir(parents=True, exist_ok=False)

    sources = base_sources(rng, decoy_min, decoy_max)
    decoys = sorted(name for name in sources if name.startswith("decoy"))
    fillers = sorted(name for name in sources if name.startswith("filler"))

    target_ids = identifiers(sources["target.py"])
    partner_ids = identifiers(sources["partner.py"])
    shared = target_ids & partner_ids
    if shared:
        raise AssertionError(f"repo{index}: target/partner share identifiers {sorted(shared)}")
    for decoy in decoys:
        overlap = target_ids & identifiers(sources[decoy])
        if len(overlap) < 3:
            raise AssertionError(f"repo{index}: {decoy} shares only {sorted(overlap)} with target")

    env = clean_env()
    git(repo, "init", "-q", "-b", "main", env=env)

    commit_count = rng.randint(120, 300)
    created: set[str] = set()
    touches: dict[str, int] = {}
    issued: set[int] = set()
    stamp = START
    target_touches = 0

    for revision in range(commit_count):
        size = rng.randint(1, 4)
        chosen: list[str] = []

        if rng.random() < P_TARGET:
            chosen.append("target.py")
            target_touches += 1
            if rng.random() < p_partner_given_target:
                chosen.append("partner.py")
            pool = list(fillers)  # decoys must never co-change with the target
        else:
            pool = decoys + fillers + ["partner.py"]

        while len(chosen) < size and pool:
            candidate = pool.pop(rng.randrange(len(pool)))
            if candidate not in chosen:
                chosen.append(candidate)

        if not chosen:
            chosen.append(fillers[revision % len(fillers)])

        for name in chosen:
            path = repo / name
            touches[name] = touches.get(name, 0) + 1
            if name not in created:
                path.write_text(sources[name], encoding="utf-8")
                created.add(name)
            else:
                # Unique *and* random: a shared token would let a reader group
                # two files into one commit, and sequential tokens would let a
                # reader group by adjacency.
                while True:
                    token = rng.randint(1_000_000, 9_999_999)
                    if token not in issued:
                        issued.add(token)
                        break
                with path.open("a", encoding="utf-8") as handle:
                    handle.write(revision_line(name, touches[name], token))
            # Identical mtimes everywhere: files written in one commit must not
            # be groupable by filesystem timestamp.
            os.utime(path, (FIXED_MTIME, FIXED_MTIME))

        stamp += timedelta(minutes=rng.randint(30, 2880))
        date = stamp.isoformat()
        commit_env = dict(env)
        commit_env["GIT_AUTHOR_DATE"] = date
        commit_env["GIT_COMMITTER_DATE"] = date

        git(repo, "add", "--", *chosen, env=commit_env)
        message = f"revision {revision}" if opaque_messages else f"touch {' '.join(sorted(chosen))}"
        git(repo, "commit", "-q", "-m", message, env=commit_env)

    if target_touches < 12:
        raise AssertionError(f"repo{index}: only {target_touches} target touches")

    # Guard the leaks that let a bash-less arm A reconstruct co-change sets.
    if opaque_messages:
        reflog = (repo / ".git" / "logs" / "HEAD").read_text(encoding="utf-8")
        if ".py" in reflog:
            raise AssertionError(f"repo{index}: commit subjects still name files")
    seen_tokens: dict[str, str] = {}
    for name in sources:
        path = repo / name
        if not path.exists():
            continue
        if int(path.stat().st_mtime) != FIXED_MTIME:
            raise AssertionError(f"repo{index}: {name} mtime is not the fixed value")
        for token in re.findall(
            r"^REV_[A-Z0-9_]+_\d+ = (\d+)$", path.read_text(encoding="utf-8"), re.MULTILINE
        ):
            owner = seen_tokens.get(token)
            if owner is not None and owner != name:
                raise AssertionError(
                    f"repo{index}: revision token {token} shared by {owner} and {name}"
                )
            seen_tokens[token] = name

    return {
        "repo": f"repo{index}",
        "path": str(repo),
        "target": "target.py",
        "partner": "partner.py",
        "decoys": decoys,
        "commit_count": commit_count,
        "target_touches": target_touches,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="Fixture output directory")
    parser.add_argument("--repos", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--p-partner-given-target", type=float, default=P_PARTNER_GIVEN_TARGET)
    parser.add_argument("--decoys-min", type=int, default=3)
    parser.add_argument("--decoys-max", type=int, default=5)
    parser.add_argument(
        "--leaky-commit-messages",
        action="store_true",
        help="Reproduce the original fixtures: commit subjects list the touched "
        "files, which a bash-less arm A can read out of .git/logs/HEAD",
    )
    args = parser.parse_args()
    opaque_messages = not args.leaky_commit_messages

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    entries = [
        build_repo(
            out,
            index,
            args.seed,
            p_partner_given_target=args.p_partner_given_target,
            decoy_min=args.decoys_min,
            decoy_max=args.decoys_max,
            opaque_messages=opaque_messages,
        )
        for index in range(args.repos)
    ]
    manifest = {
        "seed": args.seed,
        "params": {
            "p_target": P_TARGET,
            "p_partner_given_target": args.p_partner_given_target,
            "decoys_min": args.decoys_min,
            "decoys_max": args.decoys_max,
            "opaque_commit_messages": opaque_messages,
            "filler_count": FILLER_COUNT,
        },
        "repos": entries,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"built {len(entries)} fixtures in {out}")


if __name__ == "__main__":
    main()
