#!/usr/bin/env bash
# Arm A: 8 isolated `omp -p` sessions, one per fixture repo, with zero repo
# context: no skills, no extensions, no LSP, no prewalk, fresh session dir and
# a neutral system prompt. Flags are copied from
# docs/benchmark/decisive/run_neutral_arm_a.sh.
#
# Isolation rules learned the hard way (see docs/shivers-ablation.md):
#   * sessions run SEQUENTIALLY and each session directory is audited and then
#     deleted, so no session can read another session's transcript;
#   * answers stay in memory until every session has finished, so no
#     answer-bearing file exists while any session is running;
#   * arm B runs after arm A (see run_all.sh) for the same reason;
#   * every session runs inside a bwrap sandbox that exposes only the system
#     directories, its own fixture repo and its own session directory — the
#     harness's own session store and memory bank (which contain repo context
#     and fixture answers) are masked with empty tmpfs mounts, as are /tmp and
#     /var/tmp so sibling bases are invisible.
#
# Usage: CC_SHIVERS_GATE0_DIR=/tmp/cc-gate0-run bash docs/benchmark/shivers-gate0/run_arm_a.sh
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="${CC_SHIVERS_GATE0_DIR:-/tmp/cc-gate0-run}"
FIX="$BASE/fixtures"
OUT="$BASE/results/armA"
SESS="$BASE/sessions_armA"
PY="${PYTHON:-python3}"
TOOLS="${CC_SHIVERS_ARM_A_TOOLS:-read,grep,glob,bash}"
SANDBOX="${CC_SHIVERS_SANDBOX:-1}"
# A bash-less arm A thrashes on hardened fixtures (10+ minutes observed without
# converging), so every attempt is capped. A timed-out session that produced
# output is kept as-is; only empty runs are retried.
MAX_TIME="${CC_SHIVERS_ARM_A_MAX_TIME:-300}"
LEAK_PAT="${CC_SHIVERS_LEAK_PAT:-cognitive-construct|toulmin|volition|rhetoric|inland-empire|encyclopedia|shivers|temporal|associative|<memories>|<mental_models>|Only use memories}"
# The broad pattern above contains bare words ("temporal", "associative") that a
# model reasoning about co-change uses constantly. Enforcement uses the strict
# repo-identifier pattern; the broad count is reported for context.
# The strict pattern anchors `shared/` to this repo's actual module names: a bare
# `shared/` matched the model's ordinary English ("many objects are shared/reused")
# in a 300s session, which is not a leak.
# `SKILL.md` is deliberately NOT enforced: omp's own URI documentation names
# `skills/<name>/SKILL.md` and `skill://*/SKILL.md`, and a session that reads
# omp:// docs for the memory:// scheme mentions them. Real reads are still
# caught by the path checks — `~/.omp/**` is answer-bearing and a fixture repo
# contains no SKILL.md.
STRICT_LEAK_PAT="${CC_SHIVERS_STRICT_LEAK_PAT:-cognitive-construct|toulmin|volition|rhetoric|inland-empire|encyclopedia|shivers|shared/(temporal|blackboard)\.py|<memories>|<mental_models>|Only use memories}"

rm -rf "$OUT" "$SESS"
mkdir -p "$OUT" "$SESS"

# A minimal omp agent directory. The real one holds this and other sessions'
# transcripts, memories, artifacts, managed skills and the SQLite stores behind
# omp://, history:// and session:// — all carrying repo context and fixture
# answers. Those resolvers run inside the omp process, so no filesystem mask
# (tmpfs over sessions/ and memories/) stops them: a session still grepped old
# harness transcripts through them. Only config, the model catalogue and
# credentials are copied; the rest starts empty and is created fresh by omp.
AGENT_DIR="$BASE/omp-agent"
rm -rf "$AGENT_DIR"
mkdir -p "$AGENT_DIR"
# agent.db is required: it holds the provider credential, and without it the
# session fails preflight ("No API key found"). history.db, transcripts.db,
# tool-results.db, sessions/, memories/, artifacts/, local/ and managed-skills/
# are deliberately excluded — those back history:// and session://.
for f in config.yml models.yml .env secret-placeholder.key models.db agent.db agent.db-wal agent.db-shm codex-client-version.json last-changelog-version; do
  [ -f "$HOME/.omp/agent/$f" ] && cp "$HOME/.omp/agent/$f" "$AGENT_DIR/$f"
done

# The harness isolates repo-side tooling from the network (see run_all.sh), but
# the omp session itself must reach its model provider, so proxy vars are
# unset here exactly as the decisive runner does.
unset HTTPS_PROXY HTTP_PROXY https_proxy http_proxy

SYS="You are a general software engineering assistant. Answer concisely and accurately using only files inside your current workspace. Never modify source files inside the project."

declare -A OUTS ERRS RCS SECS AUDITS CAPPED

# No manifest exists while arm A runs: the repo list comes from the filesystem
# and the target from each repo's untracked `.gate0-target` marker (the prompt
# names the target anyway, so the marker reveals nothing).
ENTRIES=()
for repo in "$FIX"/repo*; do
  [ -d "$repo" ] || continue
  id=$(basename "$repo")
  target=$(tr -d '\n' <"$repo/.gate0-target")
  ENTRIES+=("$id"$'\t'"$repo"$'\t'"$target")
done

echo "arm A tools: $TOOLS sandbox=$SANDBOX"

for entry in "${ENTRIES[@]}"; do
  [ -z "$entry" ] && continue
  IFS=$'\t' read -r id repo target <<<"$entry"
  sdir="$SESS/$id"
  mkdir -p "$sdir"

  prompt="In your current workspace, which single file most often changes in the same commit as ${target}? Answer with the relative path only."
  args=(
    -p
    "--cwd=$repo"
    "--model=google/gemini-4-neon"
    "--thinking=medium"
    "--no-tools"
    "--tools=$TOOLS"
    "--max-time=$MAX_TIME"
    "--no-skills"
    "--no-extensions"
    "--no-lsp"
    "--no-prewalk"
    "--session-dir=$sdir"
    "--system-prompt=$SYS"
  )

  # Sandbox binds: system directories read-only, the session's own repo and
  # session directory read-write, everything that could hold an answer masked.
  SANDBOX_ARGS=()
  for d in /usr /bin /sbin /lib /lib64 /etc /opt /sys; do
    [ -d "$d" ] && SANDBOX_ARGS+=(--ro-bind "$d" "$d")
  done
  SANDBOX_ARGS+=(--proc /proc --dev /dev)
  SANDBOX_ARGS+=(--tmpfs /tmp --tmpfs /var/tmp --tmpfs /run)
  SANDBOX_ARGS+=(--bind "$HOME/.omp" "$HOME/.omp")
  # Bind a minimal agent directory over the real one (see the comment above).
  SANDBOX_ARGS+=(--bind "$AGENT_DIR" "$HOME/.omp/agent")
  SANDBOX_ARGS+=(--bind "$repo" "$repo" --bind "$sdir" "$sdir")
  SANDBOX_ARGS+=(--setenv HOME "${HOME:-/root}" --die-with-parent)

  rc=0
  bytes=0
  capped=0
  out=""
  err=""
  t0=$(date +%s)
  t1=$t0
  for attempt in 1 2 3; do
    t0=$(date +%s)
    if [ "$SANDBOX" = "1" ] && command -v bwrap >/dev/null 2>&1; then
      out=$(bwrap "${SANDBOX_ARGS[@]}" omp "${args[@]}" "$prompt" 2>"$sdir/stderr.txt")
    else
      out=$(omp "${args[@]}" "$prompt" 2>"$sdir/stderr.txt")
    fi
    rc=$?
    t1=$(date +%s)
    err=$(<"$sdir/stderr.txt")
    bytes=${#out}
    if [ "$bytes" -gt 0 ]; then
      break
    fi
    if [ $(( t1 - t0 )) -ge $(( MAX_TIME - 15 )) ]; then
      # Print mode emits nothing when the cap fires before the final answer.
      # That is a behavioural outcome (the host did not converge), not a
      # transport failure, so it is recorded as a miss and never retried.
      capped=1
      echo "NOTE: $id hit the ${MAX_TIME}s cap without an answer; not retrying" >&2
      break
    fi
    echo "WARN: $id attempt $attempt returned rc=$rc bytes=$bytes; retrying..." >&2
  done

  audit=$("$PY" "$HERE/audit_session.py" \
    --session-dir "$sdir" --repo "$repo" --base "$BASE" \
    --leak-pat "$LEAK_PAT" --strict-leak-pat "$STRICT_LEAK_PAT")
  rm -rf "$sdir"

  OUTS[$id]="$out"
  ERRS[$id]="$err"
  RCS[$id]="$rc"
  SECS[$id]=$(( t1 - t0 ))
  AUDITS[$id]="$audit"
  CAPPED[$id]=$capped

  echo "finished $id rc=$rc elapsed=$(( t1 - t0 ))s bytes=$bytes audit=$audit"
done

# Write every artifact only now: while sessions were running, nothing on disk
# carried an answer.
for id in "${!OUTS[@]}"; do
  printf '%s' "${OUTS[$id]}" >"$OUT/$id.out"
  printf '%s' "${ERRS[$id]}" >"$OUT/$id.err"
  printf '%s\n' "${RCS[$id]}" >"$OUT/$id.rc"
  printf '%s\n' "${SECS[$id]}" >"$OUT/$id.sec"
  printf '%s\n' "${AUDITS[$id]}" >"$OUT/$id.audit"
  printf '%s\n' "${CAPPED[$id]}" >"$OUT/$id.capped"
done

rmdir "$SESS" 2>/dev/null || true
echo "=== arm A complete ==="
