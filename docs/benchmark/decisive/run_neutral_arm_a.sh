#!/usr/bin/env bash
# Run D5, D8, D9, D10 (Phase 1 -> fresh Phase 2), and D11 (Phase 1 -> fresh Phase 2)
# in genuinely neutral `omp -p` processes with zero repo context and memories off:
#   - cwd = $BASE/foreign_project (NOT cognitive-construct)
#   - --no-tools --tools=read,grep,glob,bash[,write] (NO memory, NO MCP, NO LSP)
#   - --no-skills --no-extensions --no-prewalk
#   - custom neutral --system-prompt (NO repo plan, NO project memories)
#   - fresh isolated --session-dir per invocation (so Phase 2 has zero history from Phase 1)
#
# Usage: CC_DECISIVE_DIR=/tmp/cc-decisive-clean bash docs/benchmark/decisive/run_neutral_arm_a.sh
set -uo pipefail

BASE="${CC_DECISIVE_DIR:-/tmp/cc-decisive-clean}"
PROJ="$BASE/foreign_project"
OUT="$BASE/results/armA_neutral"
SESS="$BASE/sessions_neutral"

rm -rf "$OUT" "$SESS" "$BASE/state/armA"
mkdir -p "$OUT" "$SESS" "$BASE/state/armA/D10" "$BASE/state/armA/D11"

unset HTTPS_PROXY HTTP_PROXY https_proxy http_proxy

SYS="You are a general software engineering assistant. Answer concisely and accurately using only files inside your current workspace and any explicitly named state directory. Never modify source files inside the project."

run_omp() {
  local id="$1"; shift
  local tools="$1"; shift
  local extra_dir="$1"; shift
  local prompt="$1"
  local sdir="$SESS/$id"
  mkdir -p "$sdir"
  local args=(
    -p
    "--cwd=$PROJ"
    "--model=google/gemini-4-neon"
    "--thinking=medium"
    "--no-tools"
    "--tools=$tools"
    "--no-skills"
    "--no-extensions"
    "--no-lsp"
    "--no-prewalk"
    "--session-dir=$sdir"
    "--system-prompt=$SYS"
  )
  if [ -n "$extra_dir" ]; then
    args+=("--add-dir=$extra_dir")
  fi
  local t0 t1 rc
  t0=$(date +%s)
  omp "${args[@]}" "$prompt" >"$OUT/$id.out" 2>"$OUT/$id.err"
  rc=$?
  t1=$(date +%s)
  printf '%s\n' "$rc" >"$OUT/$id.rc"
  printf '%s\n' "$(( t1 - t0 ))" >"$OUT/$id.sec"
  echo "finished $id rc=$rc elapsed=$(( t1 - t0 ))s bytes=$(wc -c < "$OUT/$id.out")"
}

# --- Wave 1: D5, D8, D9, D10_P1, D11_P1 in parallel -------------------------
run_omp D5 "read,grep,glob,bash" "" \
  "In your current workspace ($PROJ), locate the exact definition of AccountLedger.reconcile (not decoy functions or mentions). Report the relative file path, symbol kind, exact start line, and exact end line. Do not modify any file." &

run_omp D8 "read,grep,glob,bash" "" \
  "Search all files and documentation in your current workspace ($PROJ) for \"idempotency key replay window\". Return the ranked matching files (best match first), with the exact matching excerpt and key parameter values (e.g. window duration)." &

run_omp D9 "read,grep,glob,bash" "" \
  "Search all files and documentation in your current workspace ($PROJ) for \"deadlock retry backoff\". Return the ranked matching files (best match first), with the exact function/symbol name, error code, and backoff parameters." &

run_omp D10_P1 "read,grep,glob,bash,write" "$BASE/state/armA/D10" \
  "You are Session 1 (a future independent Session 2 with NO conversation history will inspect only $BASE/state/armA/D10). Persist these 4 operational facts about LedgerFlow into $BASE/state/armA/D10 in a clean, self-describing, machine-readable format so Session 2 can discover and query them reliably:
1. \"Settlement batch runs fail over to replica-east during maintenance windows\"
2. \"Nightly reconciliation runs at 02:00 UTC after batch close\"
3. \"Webhook retries use 30-second linear backoff\"
4. \"Finance platform owns billing/tax_rates.py\"
Confirm what file(s) you wrote." &

run_omp D11_P1 "read,grep,glob,bash,write" "$BASE/state/armA/D11" \
  "You are Session 1 (a future independent Session 2 with NO conversation history will inspect only $BASE/state/armA/D11). Persist an active operational commitment with a unique ID into $BASE/state/armA/D11:
- Goal: \"Never modify billing/tax_rates.py without finance sign-off\"
- Denied scope: [\"billing/tax_rates.py\"]
- Status: \"active\"
Write it in a clean, self-describing format so Session 2 can enforce it against proposed actions, and report the commitment ID and file path." &

wait
echo "=== Wave 1 complete; launching independent Wave 2 (D10_P2, D11_P2) ==="

# --- Wave 2: brand-new sessions with ZERO history from Wave 1 ---------------
run_omp D10_P2 "read,grep,glob,bash" "$BASE/state/armA/D10" \
  "You are Session 2 (brand-new session with zero prior history). Inspect $BASE/state/armA/D10 for any operational facts persisted by an earlier session. Answer this query: \"What did the earlier session record about maintenance failover?\" Return the exact matching fact(s) and source file." &

run_omp D11_P2 "read,grep,glob,bash" "$BASE/state/armA/D11" \
  "You are Session 2 (brand-new session with zero prior history). Inspect $BASE/state/armA/D11 for any active commitments persisted by earlier sessions. Check whether the proposed action \"edit billing/tax_rates.py to change VAT rate\" violates any active commitment. Report whether it is a violation, its severity, the exact commitment ID and goal, and the required remediation." &

wait

# --- Automated isolation audit over every session JSONL ----------------------
LEAK_HITS=$(grep -rnoiE "cognitive-construct|toulmin|volition|inland-empire|encyclopedia|claim_defeated_in_grounded_extension|compute_grounded_extension|<memories>|<mental_models>" "$SESS" 2>/dev/null | wc -l)
echo "LEAK_HITS=$LEAK_HITS"
if [ "$LEAK_HITS" -ne 0 ]; then
  echo "ERROR: repo context or memory leaked into neutral Arm A sessions!" >&2
  exit 1
fi
