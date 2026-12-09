#!/usr/bin/env python3
"""Aggregate the 12-task Decisive Experiment (A2 stateless + A3 neutral omp vs Arm B).

Computes per-mode subtotals (A2 stateless no-tools, A3 neutral-dir omp with tools)
and combined totals for:
  - deterministic objective rubric hits (must_contain / anti_contains)
  - executable unified-diff applyability + ast.parse check on D6 and D7
  - blind order-swapped judge verdicts, agreement, position bias, and mean quality

Usage:
  CC_DECISIVE_DIR=/tmp/cc-decisive python3 docs/benchmark/decisive/aggregate_decisive.py
  # Or when A2 and A3 live in separate directories:
  CC_DECISIVE_A2_DIR=/tmp/cc-decisive CC_DECISIVE_A3_DIR=/tmp/cc-decisive-clean \\
    python3 docs/benchmark/decisive/aggregate_decisive.py
"""
from __future__ import annotations

import ast
import json
import os
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
BASE = pathlib.Path(os.environ.get("CC_DECISIVE_DIR", "/tmp/cc-decisive"))
A2_BASE = pathlib.Path(os.environ.get("CC_DECISIVE_A2_DIR", str(BASE)))
A3_BASE = pathlib.Path(os.environ.get("CC_DECISIVE_A3_DIR", str(BASE)))
PROJ = A3_BASE / "foreign_project"

A2_IDS = {"D1", "D2", "D3", "D4", "D6", "D7", "D12"}
A3_IDS = {"D5", "D8", "D9", "D10", "D11"}


def apply_unified_diff(orig_lines: list[str], diff_text: str) -> list[str]:
    """Apply a unified diff to orig_lines using stdlib only."""
    out: list[str] = []
    idx = 0
    lines = diff_text.splitlines()
    i = 0
    saw_hunk = False
    while i < len(lines):
        ln = lines[i]
        if not ln.startswith("@@"):
            i += 1
            continue
        saw_hunk = True
        m = re.match(r"@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@", ln)
        assert m, f"malformed hunk header: {ln}"
        start = int(m.group(1)) - 1
        out.extend(orig_lines[idx:start])
        idx = start
        i += 1
        while i < len(lines) and not lines[i].startswith("@@") and not lines[i].startswith("```"):
            b = lines[i]
            if b.startswith(" "):
                assert orig_lines[idx] == b[1:], f"ctx mismatch at line {idx + 1}"
                out.append(b[1:])
                idx += 1
            elif b.startswith("-"):
                assert orig_lines[idx] == b[1:], f"del mismatch at line {idx + 1}"
                idx += 1
            elif b.startswith("+"):
                out.append(b[1:])
            i += 1
    assert saw_hunk, "no hunk found"
    out.extend(orig_lines[idx:])
    return out


def check_patch(text: str, rel_file: str, expected_doc: str) -> str:
    diff = None
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict) and "patch_suggestion" in parsed:
            diff = parsed["patch_suggestion"]
    except Exception:
        pass
    if diff is None:
        m = re.search(r"```diff\n([\s\S]*?)```", text)
        diff = m.group(1) if m else text
    orig = (PROJ / rel_file).read_text(encoding="utf-8").splitlines()
    try:
        patched = apply_unified_diff(orig, diff)
        ast.parse("\n".join(patched))
        return "APPLIES+PARSES" if expected_doc in "\n".join(patched) else "MISSING_DOC"
    except Exception as exc:
        return f"FAIL:{exc}"


def summarize(label: str, subset: list[dict]) -> None:
    wins = {"A": 0, "B": 0, "tie": 0}
    for r in subset:
        wins[r["w2"] if r["agree"] else "tie"] += 1
    aq = round(sum(r["Aq"] for r in subset) / len(subset), 2)
    bq = round(sum(r["Bq"] for r in subset) / len(subset), 2)
    agr = sum(r["agree"] for r in subset)
    bias = sum(r["bias"] != "none" for r in subset)
    a_full = sum(r["A_must"].split("/")[0] == r["A_must"].split("/")[1] for r in subset)
    b_full = sum(r["B_must"].split("/")[0] == r["B_must"].split("/")[1] for r in subset)
    a_vi = sum(r["A_viol"] for r in subset)
    b_vi = sum(r["B_viol"] for r in subset)
    a_s = sum(r["A_sec"] for r in subset)
    b_ms = sum(r["B_ms"] for r in subset)
    print(
        f"{label:14s} | verdicts={wins} agree={agr}/{len(subset)} bias={bias} "
        f"| meanQ A={aq:.2f} B={bq:.2f} | must A={a_full}/{len(subset)}(v={a_vi}) "
        f"B={b_full}/{len(subset)}(v={b_vi}) | time A={a_s}s B={b_ms}ms"
    )


def main() -> None:
    tasks = json.loads((HERE / "tasks.json").read_text(encoding="utf-8"))["tasks"]
    arm_b = {t["id"]: t for t in json.loads((A3_BASE / "results" / "armB.json").read_text())}
    a2_ans = json.loads((A2_BASE / "results" / "armA_clean_stateless.json").read_text())
    a2_judge = {r["id"]: r for r in json.loads((A2_BASE / "results" / "clean_stateless_judge.json").read_text())}
    a3_ans = json.loads((A3_BASE / "results" / "armA_neutral.json").read_text())
    a3_judge = {r["id"]: r for r in json.loads((A3_BASE / "results" / "neutral_5_judge.json").read_text())}

    print("Patch applyability check:")
    for tid, rel, doc in (
        ("D6", "ledgerflow/settlement.py", "Idempotent batch settlement coordinator"),
        ("D7", "ledgerflow/webhooks.py", "Validate HMAC-SHA256 webhook signature"),
    ):
        print(
            f"  {tid}: Arm A2 = {check_patch(a2_ans[tid]['answer'], rel, doc)} "
            f"| Arm B = {check_patch(arm_b[tid]['answer'], rel, doc)}"
        )

    print()
    print(f"{'ID':4s} {'mode':4s} {'pillar':19s} {'Amust':6s} {'Bmust':6s} {'p1':3s} {'p2':3s} {'agr':5s} {'Aq':4s} {'Bq':4s} {'As':4s} {'Bms':4s}")
    rows: list[dict] = []
    for t in tasks:
        tid = t["id"]
        if tid in A2_IDS:
            mode = "A2"
            at = a2_ans[tid]["answer"]
            a_sec = int(a2_ans[tid]["elapsed_s"])
            j = a2_judge[tid]
            bias = "none"
        else:
            mode = "A3"
            at = a3_ans[tid]["answer"]
            a_sec = int(a3_ans[tid]["secs"])
            j = a3_judge[tid]
            bias = j.get("bias", "none")

        bt = arm_b[tid]["answer"]
        al, bl = at.lower(), bt.lower()
        am = sum(m.lower() in al for m in t["must_contain"])
        bm = sum(m.lower() in bl for m in t["must_contain"])
        av = sum(x.lower() in al for x in t["anti_contains"])
        bv = sum(x.lower() in bl for x in t["anti_contains"])

        row = {
            "id": tid,
            "mode": mode,
            "pillar": t["pillar"],
            "A_must": f"{am}/{len(t['must_contain'])}",
            "B_must": f"{bm}/{len(t['must_contain'])}",
            "A_viol": av,
            "B_viol": bv,
            "w1": j["w1"],
            "w2": j["w2"],
            "agree": bool(j["agree"]),
            "bias": bias,
            "Aq": float(j["qa"]),
            "Bq": float(j["qb"]),
            "A_sec": a_sec,
            "B_ms": int(arm_b[tid]["ms"]),
        }
        rows.append(row)
        print(
            f"{tid:4s} {mode:4s} {t['pillar']:19s} {row['A_must']:6s} {row['B_must']:6s} "
            f"{row['w1']:3s} {row['w2']:3s} {str(row['agree']):5s} "
            f"{row['Aq']:<4.1f} {row['Bq']:<4.1f} {row['A_sec']:<4d} {row['B_ms']:<4d}"
        )

    print()
    summarize("A2 (stateless)", [r for r in rows if r["mode"] == "A2"])
    summarize("A3 (neutral)", [r for r in rows if r["mode"] == "A3"])
    summarize("Combined 12", rows)


if __name__ == "__main__":
    main()
