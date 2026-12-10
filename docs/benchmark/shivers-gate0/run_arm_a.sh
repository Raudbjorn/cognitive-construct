#!/usr/bin/env bash
# Arm A: 8 isolated `omp -p` sessions, one per fixture repo, with zero repo
# context: no skills, no extensions, no LSP, no prewalk, fresh session dir and
# a neutral system prompt. Flags are copied from
# docs/benchmark/decisive/run_neutral_arm_a.sh.
#
# Usage: CC_SHIVERS_GATE0_DIR=/tmp/cc-shivers-gate0 bash docs/benchmark/shivers-gate0/run_arm_a.sh
set -uo pipefail

BASE="${CC_SHIVERS_GATE0_DIR:-/tmp/cc-shivers-gate0}"
FIX="$BASE/fixtures"
OUT="$BASE/results/armA"
SESS="$BASE/sessions_armA"
PY="${PYTHON:-python3}"

rm -rf "$OUT" "$SESS"
mkdir -p "$OUT" "$SESS"

# The harness isolates repo-side tooling from the network (see run_all.sh), but
# the omp session itself must reach its model provider, so proxy vars are
# unset here exactly as the decisive runner does.
unset HTTPS_PROXY HTTP_PROXY https_proxy http_proxy

SYS="You are a general software engineering assistant. Answer concisely and accurately using only files inside your current workspace. Never modify source files inside the project."

run_omp() {
  local id="$1"; shift
  local repo="$1"; shift
  local target="$1"; shift
  local sdir="$SESS/$id"
  mkdir -p "$sdir"

  local prompt="In your current workspace, which single file most often changes in the same commit as ${target}? Answer with the relative path only."
  local args=(
    -p
    "--cwd=$repo"
    "--model=google/gemini-4-neon"
    "--thinking=medium"
    "--no-tools"
    "--tools=read,grep,glob,bash"
    "--no-skills"
    "--no-extensions"
    "--no-lsp"
    "--no-prewalk"
    "--session-dir=$sdir"
    "--system-prompt=$SYS"
  )

  local t0 t1 rc bytes attempt
  for attempt in 1 2 3; do
    t0=$(date +%s)
    omp "${args[@]}" "$prompt" >"$OUT/$id.out" 2>"$OUT/$id.err"
    rc=$?
    t1=$(date +%s)
    bytes=$(wc -c < "$OUT/$id.out")
    if [ "$rc" -eq 0 ] && [ "$bytes" -gt 0 ]; then
      break
    fi
    echo "WARN: $id attempt $attempt returned rc=$rc bytes=$bytes; retrying..." >&2
  done

  printf '%s\n' "$rc" >"$OUT/$id.rc"
  printf '%s\n' "$(( t1 - t0 ))" >"$OUT/$id.sec"
  echo "finished $id rc=$rc elapsed=$(( t1 - t0 ))s bytes=$bytes"
  if [ "$bytes" -eq 0 ]; then
    echo "ERROR: $id produced 0-byte stdout after retries" >&2
    return 1
  fi
}

while IFS=$'\t' read -r id path target; do
  [ -z "$id" ] && continue
  run_omp "$id" "$path" "$target" &
done < <(
  "$PY" -c 'import json,sys
manifest = json.load(open(sys.argv[1]))
for entry in manifest["repos"]:
    print(entry["repo"], entry["path"], entry["target"], sep="\t")' "$FIX/manifest.json"
)

wait
echo "=== arm A complete ==="
