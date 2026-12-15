#!/usr/bin/env python3
"""Score the Shivers Gate-0 two-arm ablation.

Arm A is an unassisted host LLM with git access (read/grep/glob/bash) inside a
synthetic repository; arm B is the deterministic co-change prototype. The gate
metric is **exact-path equality**, not a quality judgement, so no blind judge is
used.

Usage:
    python3 score.py --base "$CC_SHIVERS_GATE0_DIR"
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

GO_ARM_B = 7  # of 8
MAX_ARM_A = 4  # of 8
MIN_NET = 3


def normalise(text: str) -> list[str]:
    """Strip formatting noise from an answer, one candidate line per entry."""
    candidates: list[str] = []
    for raw in text.splitlines():
        line = raw.strip().strip("`*_\"'").strip()
        line = line.rstrip(".").strip()
        if line:
            candidates.append(line)
    return candidates


def mentions(text: str, path: str) -> bool:
    """True when ``path`` appears as a whole token anywhere in the answer.

    Arm A is scored generously on purpose: the gate exists to falsify "the host
    LLM cannot answer this", so a correct path buried in prose or wrapped in
    markdown still counts as a hit.
    """
    return re.search(rf"(?<![\w/]){re.escape(path)}(?!\w)", text) is not None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    args = parser.parse_args()

    base = Path(args.base).resolve()
    manifest = json.loads((base / "fixtures" / "manifest.json").read_text(encoding="utf-8"))

    audit_path = base / "results" / "audit.json"
    audit = (
        json.loads(audit_path.read_text(encoding="utf-8"))
        if audit_path.exists()
        else {"total_leaks": None, "empty_runs": None}
    )

    rows: list[dict[str, object]] = []
    arm_a_hits = 0
    arm_b_hits = 0
    decoy_traps = 0

    for entry in manifest["repos"]:
        repo = entry["repo"]
        partner = entry["partner"]
        decoys = set(entry["decoys"])

        out_path = base / "results" / "armA" / f"{repo}.out"
        raw_answer = out_path.read_text(encoding="utf-8") if out_path.exists() else ""
        answer_lines = normalise(raw_answer)
        arm_a_correct = mentions(raw_answer, partner)
        arm_a_trap = any(mentions(raw_answer, decoy) for decoy in decoys)
        arm_a_hits += int(arm_a_correct)
        decoy_traps += int(arm_a_trap and not arm_a_correct)

        b_path = base / "results" / "armB" / f"{repo}.json"
        arm_b_partner = None
        if b_path.exists():
            try:
                arm_b_partner = json.loads(b_path.read_text(encoding="utf-8")).get("top_partner")
            except json.JSONDecodeError:
                arm_b_partner = None
        arm_b_correct = arm_b_partner == partner
        arm_b_hits += int(arm_b_correct)

        rows.append(
            {
                "repo": repo,
                "target": entry["target"],
                "partner": partner,
                "arm_a_answer": answer_lines[0] if answer_lines else None,
                "arm_a_correct": arm_a_correct,
                "arm_a_decoy_trap": arm_a_trap and not arm_a_correct,
                "arm_b_partner": arm_b_partner,
                "arm_b_correct": arm_b_correct,
            }
        )

    repos = len(rows)
    net_flips = arm_b_hits - arm_a_hits
    leaks = audit.get("total_leaks")
    leaks_strict = audit.get("total_leaks_strict")
    empty = audit.get("empty_runs")
    escapes = audit.get("escape_paths") or []
    answer_paths = audit.get("answer_paths") or []
    capped = audit.get("capped_runs") or 0

    reasons: list[str] = []
    if arm_b_hits < GO_ARM_B:
        reasons.append(f"arm_b_hits {arm_b_hits} < {GO_ARM_B}")
    if arm_a_hits > MAX_ARM_A:
        reasons.append(f"arm_a_hits {arm_a_hits} > {MAX_ARM_A}")
    if net_flips < MIN_NET:
        reasons.append(f"net_flips {net_flips} < {MIN_NET}")
    if leaks_strict not in (0, None):
        reasons.append(f"STRICT_LEAKS={leaks_strict}")
    if empty not in (0, None):
        reasons.append(f"EMPTY_RUNS={empty}")
    if answer_paths:
        reasons.append(f"ANSWER_PATHS={len(answer_paths)}")

    summary = {
        "repos": repos,
        "arm_a_hits": arm_a_hits,
        "arm_b_hits": arm_b_hits,
        "arm_a_recall": round(arm_a_hits / repos, 4) if repos else 0.0,
        "arm_b_recall": round(arm_b_hits / repos, 4) if repos else 0.0,
        "net_flips": net_flips,
        "decoy_traps": decoy_traps,
        "capped_runs": capped,
        "audit": audit,
        "thresholds": {
            "arm_b_hits_min": GO_ARM_B,
            "arm_a_hits_max": MAX_ARM_A,
            "net_flips_min": MIN_NET,
        },
        "gate": "GO" if not reasons else "KILL",
        "gate_reasons": reasons,
        "rows": rows,
    }

    out_path = base / "results" / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"repos={repos}")
    print(f"arm_a_hits={arm_a_hits} arm_a_recall={summary['arm_a_recall']}")
    print(f"arm_b_hits={arm_b_hits} arm_b_recall={summary['arm_b_recall']}")
    print(f"net_flips={net_flips} decoy_traps={decoy_traps}")
    print(f"TOTAL_LEAKS={leaks} STRICT_LEAKS={leaks_strict} EMPTY_RUNS={empty} "
          f"ESCAPES={len(escapes)} "
          f"ANSWER_PATHS={len(audit.get('answer_paths') or [])} CAPPED={capped}")
    print(f"GATE={summary['gate']}")
    if reasons:
        print("reasons: " + "; ".join(reasons))
    print(f"summary -> {out_path}")


if __name__ == "__main__":
    main()
