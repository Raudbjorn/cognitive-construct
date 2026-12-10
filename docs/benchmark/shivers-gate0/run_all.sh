#!/usr/bin/env bash
# Orchestrate the Shivers Gate-0 two-arm falsification harness.
#
#   GO   iff arm_b_recall >= 7/8 AND arm_a_recall <= 4/8 AND net_flips >= 3
#        AND TOTAL_LEAKS=0 AND EMPTY_RUNS=0
#   KILL iff arm_a_recall >= 7/8 OR net_flips < 3
#
# Usage: bash docs/benchmark/shivers-gate0/run_all.sh
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="${CC_SHIVERS_GATE0_DIR:-/tmp/cc-shivers-gate0}"
PY="${PYTHON:-python3}"

# --- Isolation for every repo-side tool -------------------------------------
export HF_HUB_OFFLINE=1
export INLAND_EMPIRE_NO_DOTENV=1
export HTTPS_PROXY=http://127.0.0.1:9
export HTTP_PROXY=http://127.0.0.1:9
export https_proxy=http://127.0.0.1:9
export http_proxy=http://127.0.0.1:9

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
env "${UNSET_ARGS[@]}" "$PY" "$HERE/build_fixtures.py" \
  --out "$BASE/fixtures" --repos 8 --seed 20261210 || exit 1

echo "=== arm B (deterministic prototype) ==="
env "${UNSET_ARGS[@]}" PYTHON="$PY" bash "$HERE/run_arm_b.sh" || exit 1

echo "=== arm A (isolated omp -p sessions) ==="
PYTHON="$PY" bash "$HERE/run_arm_a.sh" || exit 1

# --- Automated broad isolation + non-empty audit over every session ----------
# The base directory name contains "shivers", so the harness path is masked
# before matching; a genuine repo-context leak still matches.
LEAK_PAT='cognitive-construct|toulmin|volition|rhetoric|inland-empire|encyclopedia|shivers|temporal|associative|<memories>|<mental_models>|Only use memories'
TOTAL_LEAKS=0
EMPTY_RUNS=0
for dir in "$BASE"/sessions_armA/*/; do
  [ -d "$dir" ] || continue
  id=$(basename "$dir")
  bytes=$(wc -c < "$BASE/results/armA/$id.out" 2>/dev/null || echo 0)
  hits=$(find "$dir" -type f -exec sed -e "s|$BASE|<BASE>|g" {} + 2>/dev/null \
    | grep -oiE "$LEAK_PAT" | wc -l)
  printf 'audit %-8s leak_hits=%d stdout_bytes=%d\n' "$id" "$hits" "$bytes"
  TOTAL_LEAKS=$(( TOTAL_LEAKS + hits ))
  [ "$bytes" -eq 0 ] && EMPTY_RUNS=$(( EMPTY_RUNS + 1 ))
done
echo "TOTAL_LEAKS=$TOTAL_LEAKS EMPTY_RUNS=$EMPTY_RUNS"
if [ "$TOTAL_LEAKS" -ne 0 ] || [ "$EMPTY_RUNS" -ne 0 ]; then
  echo "ERROR: isolation or non-empty stdout check failed!" >&2
  exit 1
fi
printf '{"total_leaks": %d, "empty_runs": %d}\n' "$TOTAL_LEAKS" "$EMPTY_RUNS" \
  > "$BASE/results/audit.json"

echo "=== scoring ==="
env "${UNSET_ARGS[@]}" "$PY" "$HERE/score.py" --base "$BASE"
