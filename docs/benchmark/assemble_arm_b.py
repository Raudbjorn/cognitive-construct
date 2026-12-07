#!/usr/bin/env python3
"""Assemble per-task answer artifacts for arm B (the repo's local core).

Each artifact is the raw CLI output a user would actually receive, with the
exit code and elapsed time recorded separately.

Usage: python3 docs/benchmark/assemble_arm_b.py
"""
from __future__ import annotations

import json
import os
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
B = pathlib.Path(os.environ.get("CC_BENCH_DIR", "/tmp/cc-bench"))
OUT = B / "results" / "armB"

# task id -> list of arm-B run ids whose output makes up that answer
PARTS = {
    "IE1": ["IE1"],
    "IE2": ["IE2", "IE2b"],
    "IE3": ["IE3"],
    "IE4": ["IE4", "IE4b", "IE4c"],
    "IE5": ["IE5"],
    "V1": ["V1"],
    "V2": ["V2"],
    "V3": ["V3"],
    "V4": ["V4"],
    "V5": ["V5"],
    "V6": ["V6", "V6b"],
    "V7": ["V7"],
    "V8": ["V8"],
    "R1": ["R1"],
    "R2": ["R2"],
    "R3": ["R3"],
    "R4": ["R4"],
    "R5": ["R5"],
    "R6": ["R6"],
    "R7": ["R7"],
}


def read(run_id: str) -> tuple[str, str, int, int]:
    out = (OUT / f"{run_id}.stdout").read_text(errors="replace")
    err = (OUT / f"{run_id}.stderr").read_text(errors="replace")
    rc = int((OUT / f"{run_id}.rc").read_text().strip())
    ms = int((OUT / f"{run_id}.ms").read_text().strip())
    return out, err, rc, ms


def main() -> None:
    tasks = json.loads((HERE / "tasks.json").read_text())["tasks"]
    index = []
    for task in tasks:
        tid = task["id"]
        chunks, total_ms, rcs = [], 0, []
        for part in PARTS[tid]:
            out, err, rc, ms = read(part)
            total_ms += ms
            rcs.append(rc)
            if out.strip():
                chunks.append(out.rstrip())
            if err.strip():
                chunks.append(f"[stderr]\n{err.rstrip()}")
        answer = "\n\n".join(chunks)
        (OUT / f"{tid}.answer.txt").write_text(answer)
        index.append(
            {
                "id": tid,
                "skill": task["skill"],
                "prompt": task["prompt"],
                "answer": answer,
                "exit_codes": rcs,
                "ms": total_ms,
                "must_contain": task.get("must_contain", []),
                "anti_contains": task.get("anti_contains", []),
                "nice_to_have": task.get("nice_to_have", []),
            }
        )
    (B / "results" / "armB.json").write_text(json.dumps(index, indent=2))
    print(f"wrote {len(index)} arm-B answer artifacts")


if __name__ == "__main__":
    main()
