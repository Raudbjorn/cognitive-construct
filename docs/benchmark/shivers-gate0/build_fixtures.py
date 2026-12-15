#!/usr/bin/env python3
"""Build deterministic synthetic git fixtures for the Shivers Gate-0 harness.

Each fixture is a real, single-branch, merge-free git repository in which the
co-change link between the target and its partner is recoverable **only** from
git history. Every other channel a reader could use is closed:

* **Neutral filenames** — files are ``module_NN.py`` with roles assigned by a
  seeded shuffle, so ``partner.py`` no longer names the answer.
* **Uniform content shape** — the partner is byte-for-byte the same template as
  the 40 fillers (per-file unique identifiers), so it is not the odd one out;
  only the decoys share the target's identifiers (the intended trap).
* **Uniform size and line count** — every file is padded to the same byte
  length, so touch counts are not readable from file size.
* **No revision counters** — each touch rewrites one fixed-width line with a
  fresh, repo-unique random value, so neither a counter nor a shared token
  reveals commit grouping.
* **Fixed mtimes** and **opaque commit subjects** — no filesystem or reflog
  grouping.
* **No manifest on disk** — the manifest is printed to stdout; the caller keeps
  it in memory and writes it only after arm A has finished.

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
import sys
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
REV_WIDTH = 9
TARGET_MARKER = ".gate0-target"

TEMPLATE = '''"""Module {stem}."""


{c1} = {c1v}


{c2} = {c2v}


def {f1}({p1}):
    return {e1}


def {f2}({p2}):
    return {e2}


REV_{stem_upper} = {rev}
'''

# The target's identifiers. Decoys reuse them (the trap); nothing else does.
TARGET_FIELDS = {
    "c1": "LEDGER_THRESHOLD",
    "c1v": "41",
    "c2": "AUDIT_WINDOW",
    "c2v": "7",
    "f1": "reconcile_ledger",
    "p1": "entries",
    "e1": 'sum(e["amount"] for e in entries)',
    "f2": "audit_trail",
    "p2": "records",
    "e2": '[r for r in records if r.get("flagged")]',
}


def decoy_fields(index: int) -> dict[str, str]:
    """Decoys mirror the target's identifiers with different constants."""
    fields = dict(TARGET_FIELDS)
    fields["c1v"] = str(90 + index)
    fields["c2v"] = str(20 + index)
    return fields


def filler_fields(index: int) -> dict[str, str]:
    """The partner uses this template too, so it is indistinguishable."""
    return {
        "c1": f"LIMIT_{index}",
        "c1v": str(index),
        "c2": f"BIAS_{index}",
        "c2v": str(index),
        "f1": f"compute_{index}",
        "p1": "values",
        "e1": "len(values)",
        "f2": f"shift_{index}",
        "p2": "values",
        "e2": "list(values)",
    }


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


def render(fields: dict[str, str], stem: str, rev: int, pad_len: int) -> str:
    body = TEMPLATE.format(
        stem=stem,
        stem_upper=stem.upper(),
        rev=f"{rev:0{REV_WIDTH}d}",
        **fields,
    )
    return body + "# " + "x" * pad_len + "\n"


def git(repo: Path, *args: str, env: dict[str, str]) -> None:
    result = subprocess.run(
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
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} failed: {result.stderr.strip()}")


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

    decoy_count = rng.randint(decoy_min, decoy_max)
    total = 2 + decoy_count + FILLER_COUNT
    indices = list(range(total))
    rng.shuffle(indices)

    role_of = {indices[0]: "target", indices[1]: "partner"}
    for i in indices[2 : 2 + decoy_count]:
        role_of[i] = "decoy"
    for i in indices[2 + decoy_count :]:
        role_of[i] = "filler"

    stems = {i: f"module_{i:02d}" for i in indices}
    fields = {}
    for i in indices:
        role = role_of[i]
        if role == "target":
            fields[i] = dict(TARGET_FIELDS)
        elif role == "decoy":
            fields[i] = decoy_fields(i)
        else:
            fields[i] = filler_fields(i)

    # Pad every file to one byte length so size reveals nothing.
    bodies = {i: render(fields[i], stems[i], 0, 0) for i in indices}
    target_total = max(len(b) for b in bodies.values()) + 8
    pad_len = {i: target_total - len(bodies[i]) - 3 for i in indices}

    target_name = f"{stems[indices[0]]}.py"
    partner_name = f"{stems[indices[1]]}.py"
    decoys = sorted(f"{stems[i]}.py" for i in indices if role_of[i] == "decoy")
    fillers = sorted(f"{stems[i]}.py" for i in indices if role_of[i] == "filler")

    # Structural guards: the hidden coupling must stay hidden.
    target_ids = identifiers(render(fields[indices[0]], stems[indices[0]], 0, pad_len[indices[0]]))
    partner_ids = identifiers(render(fields[indices[1]], stems[indices[1]], 0, pad_len[indices[1]]))
    shared = target_ids & partner_ids
    if shared:
        raise AssertionError(f"repo{index}: target/partner share identifiers {sorted(shared)}")
    for i in indices:
        if role_of[i] != "decoy":
            continue
        overlap = target_ids & identifiers(render(fields[i], stems[i], 0, pad_len[i]))
        if len(overlap) < 3:
            raise AssertionError(
                f"repo{index}: {stems[i]} shares only {sorted(overlap)} with target"
            )

    env = clean_env()
    git(repo, "init", "-q", "-b", "main", env=env)

    commit_count = rng.randint(120, 300)
    issued: set[int] = set()
    stamp = START
    target_touches = 0

    def draw_token() -> int:
        # Always nine digits, so the rendered line has a constant width and the
        # file size never changes; unique and random, so a shared token cannot
        # group two files into one commit and sequential tokens cannot group by
        # adjacency.
        while True:
            token = rng.randint(100_000_000, 999_999_999)
            if token not in issued:
                issued.add(token)
                return token

    for revision in range(commit_count):
        size = rng.randint(1, 4)
        chosen: list[int] = []

        if rng.random() < P_TARGET:
            chosen.append(indices[0])
            target_touches += 1
            if rng.random() < p_partner_given_target:
                chosen.append(indices[1])
            pool = [i for i in indices if role_of[i] == "filler"]
        else:
            pool = [i for i in indices if role_of[i] != "target"]

        while len(chosen) < size and pool:
            candidate = pool.pop(rng.randrange(len(pool)))
            if candidate not in chosen:
                chosen.append(candidate)

        if not chosen:
            chosen.append(indices[2 + decoy_count])

        for i in chosen:
            path = repo / f"{stems[i]}.py"
            content = render(fields[i], stems[i], draw_token(), pad_len[i])
            path.write_text(content, encoding="utf-8")

        stamp += timedelta(minutes=rng.randint(30, 2880))
        date = stamp.isoformat()
        commit_env = dict(env)
        commit_env["GIT_AUTHOR_DATE"] = date
        commit_env["GIT_COMMITTER_DATE"] = date

        names = [f"{stems[i]}.py" for i in chosen]
        git(repo, "add", "--", *names, env=commit_env)
        message = f"revision {revision}" if opaque_messages else f"touch {' '.join(sorted(names))}"
        git(repo, "commit", "-q", "-m", message, env=commit_env)

    if target_touches < 12:
        raise AssertionError(f"repo{index}: only {target_touches} target touches")

    # Normalise mtimes only now: forcing them during the build collides with
    # git's index stat cache (constant size + constant mtime = "unchanged").
    for i in indices:
        os.utime(repo / f"{stems[i]}.py", (FIXED_MTIME, FIXED_MTIME))

    # Leak guards, checked against what is actually on disk.
    if opaque_messages:
        reflog = (repo / ".git" / "logs" / "HEAD").read_text(encoding="utf-8")
        if ".py" in reflog:
            raise AssertionError(f"repo{index}: commit subjects still name files")

    seen_tokens: dict[str, str] = {}
    sizes: set[int] = set()
    line_counts: set[int] = set()
    for i in indices:
        name = f"{stems[i]}.py"
        path = repo / name
        text = path.read_text(encoding="utf-8")
        if int(path.stat().st_mtime) != FIXED_MTIME:
            raise AssertionError(f"repo{index}: {name} mtime is not the fixed value")
        sizes.add(path.stat().st_size)
        line_counts.add(text.count("\n"))
        if "import" in text:
            raise AssertionError(f"repo{index}: {name} contains an import")
        for token in re.findall(r"^REV_[A-Z0-9_]+ = (\d+)$", text, re.MULTILINE):
            owner = seen_tokens.get(token)
            if owner is not None and owner != name:
                raise AssertionError(
                    f"repo{index}: revision token {token} shared by {owner} and {name}"
                )
            seen_tokens[token] = name

    if len(sizes) != 1:
        raise AssertionError(f"repo{index}: file sizes are not uniform: {sorted(sizes)}")
    if len(line_counts) != 1:
        raise AssertionError(f"repo{index}: line counts are not uniform: {sorted(line_counts)}")

    # Arm A learns the target from this untracked marker (the prompt names it
    # anyway); it never names the partner.
    (repo / TARGET_MARKER).write_text(target_name + "\n", encoding="utf-8")

    return {
        "repo": f"repo{index}",
        "path": str(repo),
        "target": target_name,
        "partner": partner_name,
        "decoys": decoys,
        "fillers": fillers,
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
        help="Reproduce the original fixtures: commit subjects list the touched files",
    )
    parser.add_argument(
        "--manifest-out",
        default=None,
        help="Optional path to also write the manifest (default: stdout only)",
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
    payload = json.dumps(manifest)
    if args.manifest_out:
        Path(args.manifest_out).write_text(payload + "\n", encoding="utf-8")
    print(payload)
    print(f"built {len(entries)} fixtures in {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
