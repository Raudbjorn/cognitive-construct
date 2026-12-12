#!/usr/bin/env bash
# Orchestrate the Shivers Gate-0 two-arm falsification harness.
#
#   GO   iff arm_b_recall >= 7/8 AND arm_a_recall <= 4/8 AND net_flips >= 3
#        AND TOTAL_LEAKS=0 AND EMPTY_RUNS=0 AND ESCAPES=0
#   KILL iff arm_a_recall >= 7/8 OR net_flips < 3
#
# Arm A runs BEFORE arm B and writes nothing answer-bearing while its sessions
# are running (see run_arm_a.sh), so no session can read an answer off disk.
#
# Usage: bash docs/benchmark/shivers-gate0/run_all.sh
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="${CC_SHIVERS_GATE0_DIR:-/tmp/cc-gate0-run}"
PY="${PYTHON:-python3}"

# --- Isolation for every repo-side tool -------------------------------------
export HF_HUB_OFFLINE=1
export INLAND_EMPIRE_NO_DOTENV=1
export HTTPS_PROXY=http://127.0.0.1:9
export HTTP_PROXY=http://127.0.0.1:9
export https_proxy=http://127.0.0.1:9
export http_proxy=http://127.0.0.1:9

export CC_SHIVERS_LEAK_PAT='cognitive-construct|toulmin|volition|rhetoric|inland-empire|encyclopedia|shivers|temporal|associative|<memories>|<mental_models>|Only use memories'
# `shared/` is anchored to this repo's module names: a bare `shared/` matched the
# model's ordinary English ("many objects are shared/reused") in a 300s session.
export CC_SHIVERS_STRICT_LEAK_PAT='cognitive-construct|toulmin|volition|rhetoric|inland-empire|encyclopedia|shivers|shared/(temporal|blackboard)\.py|(?<![\w-])SKILL\.md|<memories>|<mental_models>|Only use memories'

# Scrub every credential-shaped variable from the repo-side tools. The arm-A
# omp session keeps the ambient environment (minus proxies) because it must
# reach its own model provider; it runs with --no-skills --no-extensions
# --no-tools, so no repo code executes inside it.
mapfile -t SECRET_VARS < <(
  env | sed -n 's/^\([A-Za-z_][A-Za-z0-9_]*\)=.*/\1/p' | grep -E '(_KEY|_TOKEN|_SECRET)$' || true
)
UNSET_ARGS=()
for name in "${SECRET_VARS[@]:-}"; do
  [ -n "$name" ] && UNSET_ARGS+=(-u "$name")
done

rm -rf "$BASE"
mkdir -p "$BASE/results"

echo "=== building fixtures ==="
# Fixture difficulty is opt-in so the committed defaults reproduce the recorded
# Gate-0 run exactly.
BUILD_ARGS=(--out "$BASE/fixtures" --repos 8 --seed 20261210)
[ -n "${CC_SHIVERS_P_PARTNER:-}" ] && BUILD_ARGS+=(--p-partner-given-target "$CC_SHIVERS_P_PARTNER")
[ -n "${CC_SHIVERS_DECOYS_MIN:-}" ] && BUILD_ARGS+=(--decoys-min "$CC_SHIVERS_DECOYS_MIN")
[ -n "${CC_SHIVERS_DECOYS_MAX:-}" ] && BUILD_ARGS+=(--decoys-max "$CC_SHIVERS_DECOYS_MAX")
[ "${CC_SHIVERS_LEAKY_MESSAGES:-0}" = "1" ] && BUILD_ARGS+=(--leaky-commit-messages)
echo "build args: ${BUILD_ARGS[*]}"
# The manifest names the partner, so it is captured into memory here and only
# written to disk after arm A has finished.
MANIFEST_JSON=$(env "${UNSET_ARGS[@]}" "$PY" "$HERE/build_fixtures.py" "${BUILD_ARGS[@]}") || exit 1

echo "=== arm A (isolated omp -p sessions, sequential) ==="
PYTHON="$PY" bash "$HERE/run_arm_a.sh" || exit 1

printf '%s\n' "$MANIFEST_JSON" > "$BASE/fixtures/manifest.json"

echo "=== arm B (deterministic prototype) ==="
env "${UNSET_ARGS[@]}" PYTHON="$PY" bash "$HERE/run_arm_b.sh" || exit 1

# --- Aggregate the per-session isolation audit ------------------------------
echo "=== isolation audit ==="
AUDIT_JSON=$("$PY" - "$BASE/results/armA" <<'PY'
import json
import sys
from pathlib import Path

arm_a = Path(sys.argv[1])
total_leaks = 0
total_leaks_strict = 0
escapes: set[str] = set()
answer_paths: set[str] = set()
empty = 0
capped = 0
capped_without_transcript = 0
for out_file in sorted(arm_a.glob("*.out")):
    repo = out_file.stem
    audit = json.loads((arm_a / f"{repo}.audit").read_text(encoding="utf-8"))
    capped_flag = int((arm_a / f"{repo}.capped").read_text(encoding="utf-8").strip() or 0)
    total_leaks += int(audit.get("leak_hits", 0))
    total_leaks_strict += int(audit.get("leak_hits_strict", 0))
    escapes.update(audit.get("escape_paths", []))
    answer_paths.update(audit.get("answer_paths", []))
    size = out_file.stat().st_size
    transcript_bytes = int(audit.get("transcript_bytes", 0))
    if capped_flag:
        capped += 1
        if transcript_bytes == 0:
            capped_without_transcript += 1
    elif size == 0:
        empty += 1
    print(f"audit {repo:<8} leaks={audit.get('leak_hits', 0)} "
          f"strict={audit.get('leak_hits_strict', 0)} "
          f"escapes={len(audit.get('escape_paths', []))} "
          f"answer_paths={len(audit.get('answer_paths', []))} stdout_bytes={size} "
          f"capped={capped_flag} transcript_bytes={transcript_bytes}")
    if audit.get("leak_breakdown"):
        print(f"        breakdown: {json.dumps(audit['leak_breakdown'], sort_keys=True)}")

print(json.dumps({"total_leaks": total_leaks,
                  "total_leaks_strict": total_leaks_strict,
                  "empty_runs": empty,
                  "capped_runs": capped,
                  "capped_without_transcript": capped_without_transcript,
                  "escape_paths": sorted(escapes),
                  "answer_paths": sorted(answer_paths)}))
PY
)
printf '%s\n' "$AUDIT_JSON" | tail -n 1 > "$BASE/results/audit.json"
TOTAL_LEAKS=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["total_leaks"])' "$BASE/results/audit.json")
TOTAL_LEAKS_STRICT=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["total_leaks_strict"])' "$BASE/results/audit.json")
EMPTY_RUNS=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["empty_runs"])' "$BASE/results/audit.json")
ESCAPES=$("$PY" -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["escape_paths"]))' "$BASE/results/audit.json")
ANSWER_PATHS=$("$PY" -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["answer_paths"]))' "$BASE/results/audit.json")
CAPPED=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["capped_runs"])' "$BASE/results/audit.json")
CAPPED_NO_TRANSCRIPT=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["capped_without_transcript"])' "$BASE/results/audit.json")
echo "TOTAL_LEAKS=$TOTAL_LEAKS STRICT_LEAKS=$TOTAL_LEAKS_STRICT EMPTY_RUNS=$EMPTY_RUNS ESCAPES=$ESCAPES ANSWER_PATHS=$ANSWER_PATHS CAPPED=$CAPPED CAPPED_NO_TRANSCRIPT=$CAPPED_NO_TRANSCRIPT"
# A capped session is a behavioural outcome (the host did not converge inside
# its budget), so its empty stdout is not an EMPTY_RUNS failure — but it must
# still prove the session ran, hence the transcript check. Enforcement uses the
# strict repo-identifier leak pattern (the broad one contains ordinary words a
# co-change task uses constantly) and answer-bearing escapes, which now require
# the path to have existed at audit time, so a probe is not a leak.
if [ "$TOTAL_LEAKS_STRICT" -ne 0 ] || [ "$EMPTY_RUNS" -ne 0 ] || [ "$ANSWER_PATHS" -ne 0 ] || [ "$CAPPED_NO_TRANSCRIPT" -ne 0 ]; then
  echo "ERROR: isolation or non-empty stdout check failed!" >&2
  exit 1
fi

echo "=== scoring ==="
env "${UNSET_ARGS[@]}" "$PY" "$HERE/score.py" --base "$BASE"
