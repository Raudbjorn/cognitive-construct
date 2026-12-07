#!/usr/bin/env python3
"""Aggregate the 20-task blind-judge benchmark.

Reports, per task:
  - deterministic (non-LLM) rubric hits for each arm
  - blind-judge verdict from two order-swapped passes
  - position-bias check (does the verdict follow the text or the slot?)
"""
from __future__ import annotations

import json
import os
import pathlib

B = pathlib.Path(os.environ.get("CC_BENCH_DIR", "/tmp/cc-bench"))
R = B / "results"

arm_b = {t["id"]: t for t in json.loads((R / "armB.json").read_text())}
arm_a = json.loads((R / "armA.json").read_text())
pass1 = json.loads((R / "judge_pass1.json").read_text())
pass2 = json.loads((R / "judge_pass2.json").read_text())

IDS = [t["id"] for t in json.loads((R / "armB.json").read_text())]

# Optional per-task re-judge override (used in Run 1 after the V8 diff fix).
_v8_path = R / "v8_rejudge.json"
if _v8_path.exists():
    _v8 = json.loads(_v8_path.read_text())
    for _i, _tid in enumerate(IDS):
        if _tid == "V8":
            pass1[_i] = _v8["r1"]
            pass2[_i] = _v8["r2"]


def a_first(tid: str) -> bool:
    # Must match the JS dispatcher exactly: reduce starts at 7, >>> 0.
    h = 7
    for ch in tid:
        h = (h * 31 + ord(ch)) & 0xFFFFFFFF
    return h % 2 == 0


def rubric_hits(text: str, rubric: dict) -> tuple[int, int, list[str], list[str]]:
    low = text.lower()
    must = rubric.get("must_contain", [])
    anti = rubric.get("anti_contains", [])
    nice = rubric.get("nice_to_have", [])
    sat = [m for m in must if m.lower() in low]
    viol = [a for a in anti if a.lower() in low]
    nh = [n for n in nice if n.lower() in low]
    return len(sat), len(must), viol, nh


def slot_to_arm(tid: str, slot: str, swapped: bool) -> str:
    """Map a judge slot ('candidate_1'/'candidate_2') to an arm label."""
    if slot == "tie":
        return "tie"
    first_is_arm_a = a_first(tid)
    if swapped:
        first_is_arm_a = not first_is_arm_a
    is_first = slot == "candidate_1"
    return "A" if (is_first == first_is_arm_a) else "B"


rows = []
for i, tid in enumerate(IDS):
    rubric = {
        "must_contain": arm_b[tid]["must_contain"],
        "anti_contains": arm_b[tid]["anti_contains"],
        "nice_to_have": arm_b[tid]["nice_to_have"],
    }
    a_text, b_text = arm_a[tid]["answer"], arm_b[tid]["answer"]
    a_sat, a_must, a_viol, a_nice = rubric_hits(a_text, rubric)
    b_sat, b_must, b_viol, b_nice = rubric_hits(b_text, rubric)

    p1, p2 = pass1[i], pass2[i]
    w1 = slot_to_arm(tid, p1["winner"], swapped=False)
    w2 = slot_to_arm(tid, p2["winner"], swapped=True)
    if a_first(tid):
        q1 = {"A": p1["candidate_1"], "B": p1["candidate_2"]}
        q2 = {"A": p2["candidate_2"], "B": p2["candidate_1"]}
    else:
        q1 = {"A": p1["candidate_2"], "B": p1["candidate_1"]}
        q2 = {"A": p2["candidate_1"], "B": p2["candidate_2"]}
    qa1 = round((q1["A"]["quality"] + q2["A"]["quality"]) / 2, 1)
    qb1 = round((q1["B"]["quality"] + q2["B"]["quality"]) / 2, 1)

    # Position bias: in the raw (unmapped) slots, does the judge prefer slot 1?
    raw1 = p1["winner"]
    raw2 = p2["winner"]
    prefers_first = raw1 == "candidate_1" and raw2 == "candidate_1"
    prefers_second = raw1 == "candidate_2" and raw2 == "candidate_2"

    rows.append(
        {
            "id": tid,
            "skill": arm_b[tid]["skill"],
            "A_must_hit": f"{a_sat}/{a_must}",
            "B_must_hit": f"{b_sat}/{b_must}",
            "A_violations": a_viol,
            "B_violations": b_viol,
            "A_nice": len(a_nice),
            "B_nice": len(b_nice),
            "judge_p1": w1,
            "judge_p2": w2,
            "judge_agree": w1 == w2,
            "A_quality": qa1,
            "B_quality": qb1,
            "A_seconds": arm_a[tid]["elapsed_s"],
            "B_seconds": arm_b[tid]["ms"],
            "position_bias": "slot1" if prefers_first else ("slot2" if prefers_second else "none"),
        }
    )

print(f"{'ID':4s} {'skill':14s} {'A must':7s} {'B must':7s} {'A nice':6s} {'B nice':6s} "
      f"{'p1':4s} {'p2':4s} {'agree':5s} {'Aq':4s} {'Bq':4s} {'Asec':6s} {'Bsec':6s} bias")
for r in rows:
    print(f"{r['id']:4s} {r['skill']:14s} {r['A_must_hit']:7s} {r['B_must_hit']:7s} "
          f"{r['A_nice']:<6d} {r['B_nice']:<6d} {r['judge_p1']:4s} {r['judge_p2']:4s} "
          f"{str(r['judge_agree']):5s} {r['A_quality']:<4.1f} {r['B_quality']:<4.1f} "
          f"{r['A_seconds']:<6} {round(r['B_seconds'] / 1000, 2):<6} {r['position_bias']}")

wins = {"A": 0, "B": 0, "tie": 0}
for r in rows:
    wins[r["judge_p2"] if r["judge_agree"] else "tie"] += 1
print()
print("blind-judge verdicts (order-swapped pass, arm-mapped):", wins)
print("judge agreement across swapped passes:", sum(r["judge_agree"] for r in rows), "/", len(rows))
print("position bias counts:", {b: sum(r["position_bias"] == b for r in rows) for b in ("slot1", "slot2", "none")})
print("A mean quality:", round(sum(r["A_quality"] for r in rows) / len(rows), 2),
      "| B mean quality:", round(sum(r["B_quality"] for r in rows) / len(rows), 2))
print("A total seconds:", sum(r["A_seconds"] or 0 for r in rows),
      "| B total ms:", sum(r["B_seconds"] for r in rows))
a_full = sum(r["A_must_hit"].split("/")[0] == r["A_must_hit"].split("/")[1] for r in rows)
b_full = sum(r["B_must_hit"].split("/")[0] == r["B_must_hit"].split("/")[1] for r in rows)
print(f"must_contain fully satisfied — A: {a_full} / {len(rows)} | B: {b_full} / {len(rows)}")
viol_a = sum(len(r["A_violations"]) for r in rows)
viol_b = sum(len(r["B_violations"]) for r in rows)
print("anti_contains violations — A:", viol_a, "B:", viol_b)
(R / "summary.json").write_text(json.dumps(rows, indent=2))
