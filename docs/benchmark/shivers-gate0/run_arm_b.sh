#!/usr/bin/env bash
# Arm B: the deterministic co-change prototype, one run per fixture repo.
# Usage: CC_SHIVERS_GATE0_DIR=/tmp/cc-shivers-gate0 bash docs/benchmark/shivers-gate0/run_arm_b.sh
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="${CC_SHIVERS_GATE0_DIR:-/tmp/cc-shivers-gate0}"
FIX="$BASE/fixtures"
OUT="$BASE/results/armB"
PY="${PYTHON:-python3}"

rm -rf "$OUT"
mkdir -p "$OUT"

while IFS=$'\t' read -r id path target; do
  [ -z "$id" ] && continue
  "$PY" "$HERE/prototype_temporal.py" --repo "$path" --target "$target" \
    >"$OUT/$id.json" 2>"$OUT/$id.err"
  echo "armB $id rc=$? -> $OUT/$id.json"
done < <(
  "$PY" -c 'import json,sys
manifest = json.load(open(sys.argv[1]))
for entry in manifest["repos"]:
    print(entry["repo"], entry["path"], entry["target"], sep="\t")' "$FIX/manifest.json"
)
