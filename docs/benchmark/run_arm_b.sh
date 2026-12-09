#!/usr/bin/env bash
# Arm B: run the repo's local core CLIs for every task, in a sanitized
# offline environment, and record stdout/stderr/exit code/elapsed time.
#
# Usage: bash docs/benchmark/run_arm_b.sh
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
B="${CC_BENCH_DIR:-/tmp/cc-bench}"
O="$B/results/armB"

export HOME="$B/home"
export COGNITIVE_CONSTRUCT_STATE_DIR="$B/state/cc"
export INLAND_EMPIRE_STATE_DIR="$B/state/ie"
export INLAND_EMPIRE_NO_DOTENV=1
export LIBSQL_URL="file:$INLAND_EMPIRE_STATE_DIR/memory-tool.db"
export VOLITION_DIR="$B/state/volition"
export HTTPS_PROXY=http://127.0.0.1:9
export HF_HUB_OFFLINE=1
unset LIBSQL_AUTH_TOKEN MEM0_API_KEY POSTGRES_URL
while IFS= read -r var; do unset "$var" || true; done < <(
  env | grep -oE '^[A-Za-z0-9_]*(API_KEY|_KEY|_TOKEN|_SECRET)[A-Za-z0-9_]*=' | sed 's/=$//' || true
)

cd "$REPO" || exit 1

run_cmd() { # run_cmd <outfile> <cmd...>
  local out="$1"; shift
  local start end rc
  start=$(date +%s%N)
  "$@" >"$out.stdout" 2>"$out.stderr"
  rc=$?
  end=$(date +%s%N)
  printf '%s\n' "$rc" >"$out.rc"
  printf '%s\n' "$(( (end - start) / 1000000 ))" >"$out.ms"
}

PY=python3
VOL=("$REPO/volition/scripts/volition.py")
IE=("$REPO/inland-empire/scripts/inland_empire.py")
ARG=("$REPO/rhetoric/scripts/rhetoric.py")

# ---- inland empire -------------------------------------------------------
run_cmd "$O/IE1"  "$PY" "${IE[@]}" surface "container orchestration"
run_cmd "$O/IE2"  "$PY" "${IE[@]}" remember "the deploy pipeline requires a manual approval gate"
run_cmd "$O/IE2b" "$PY" "${IE[@]}" consult "manual approval gate"
run_cmd "$O/IE3"  "$PY" "${IE[@]}" consult "WAL journaling"
run_cmd "$O/IE4"  "$PY" "${IE[@]}" remember "the deploy pipeline requires a manual approval gate"
run_cmd "$O/IE4b" "$PY" "${IE[@]}" forget "manual approval gate"
run_cmd "$O/IE4c" "$PY" "${IE[@]}" consult "manual approval gate"
run_cmd "$O/IE5"  "$PY" "${IE[@]}" stats

# ---- volition -------------------------------------------------------------
run_cmd "$O/V1"  "$PY" "${VOL[@]}" act "add a docstring to classify_intent" --dry-run
run_cmd "$O/V2"  "$PY" "${VOL[@]}" act "refactor StateStore so it uses a connection pool"
run_cmd "$O/V3"  "$PY" "${VOL[@]}" act "status update" --dry-run
run_cmd "$O/V4"  "$PY" "${VOL[@]}" capabilities
run_cmd "$O/V5"  "$PY" "${VOL[@]}" query llm "summarize this project's architecture"
run_cmd "$O/V6"  "$PY" "${VOL[@]}" commit add "never deploy on Fridays"
run_cmd "$O/V6b" "$PY" "${VOL[@]}" commit list
run_cmd "$O/V7"  "$PY" "${VOL[@]}" self-model --json
run_cmd "$O/V8"  "$PY" "${VOL[@]}" edit StateStore "add a docstring" --replacement "Persistent local state store"

# ---- rhetoric ------------------------------------------------------------
run_cmd "$O/R1" "$PY" "${ARG[@]}" validate "$B/fixtures/graph_unaddressed.json"
run_cmd "$O/R2" "$PY" "${ARG[@]}" validate "$B/fixtures/graph_addressed.json"
run_cmd "$O/R3" "$PY" "${ARG[@]}" validate "$B/fixtures/graph_clean.json"
run_cmd "$O/R4" "$PY" "${ARG[@]}" validate "$B/fixtures/graph_malformed.json"
run_cmd "$O/R5" "$PY" "${ARG[@]}" demo
run_cmd "$O/R6" "$PY" "${ARG[@]}" plan "PostgreSQL 16 improves performance for most workloads"
run_cmd "$O/R7" "$PY" "${ARG[@]}" plan "Rust is best for all backends" --contradict "Compile times are slow"

echo "arm B done"
for f in "$O"/*.rc; do
  id=$(basename "$f" .rc)
  printf '%-6s rc=%-4s %7sms\n' "$id" "$(cat "$f")" "$(cat "${f%.rc}.ms")"
done
