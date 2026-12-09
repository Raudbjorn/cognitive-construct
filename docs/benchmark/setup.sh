#!/usr/bin/env bash
# Benchmark setup: sanitized env, seeded state, and a per-task arm-A working
# copy of the repository with the four skill entrypoints disabled (so the host
# arm cannot use the repo's CLI as an oracle).
#
# Usage: bash docs/benchmark/setup.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
B="${CC_BENCH_DIR:-/tmp/cc-bench}"

rm -rf "$B/state" "$B/armA" "$B/results"
mkdir -p "$B/state" "$B/results/armA" "$B/results/armB" "$B/armA" "$B/fixtures"

# --- shared sanitized environment -------------------------------------------
export HOME="$B/home"
export COGNITIVE_CONSTRUCT_STATE_DIR="$B/state/cc"
export INLAND_EMPIRE_STATE_DIR="$B/state/ie-seed"
export INLAND_EMPIRE_NO_DOTENV=1
export LIBSQL_URL="file:$INLAND_EMPIRE_STATE_DIR/memory-tool.db"
export VOLITION_DIR="$B/state/volition"
export HTTPS_PROXY=http://127.0.0.1:9
export HF_HUB_OFFLINE=1
unset LIBSQL_AUTH_TOKEN MEM0_API_KEY POSTGRES_URL
mkdir -p "$HOME" "$B/state/cc" "$B/state/volition" "$B/state/ie-seed"

while IFS= read -r var; do unset "$var" || true; done < <(
  env | grep -oE '^[A-Za-z0-9_]*(API_KEY|_KEY|_TOKEN|_SECRET)[A-Za-z0-9_]*=' | sed 's/=$//' || true
)

# --- argument-graph fixtures (used by the rhetoric tasks) -------------------
cp "$HERE"/graph_*.json "$B/fixtures/"

# --- seed a pristine memory store, then clone it per arm ---------------------
IE="$REPO/inland-empire/scripts/inland_empire.py"
python3 "$IE" remember "Kubernetes orchestrates container scheduling across nodes" --type fact >/dev/null
python3 "$IE" remember "PostgreSQL uses WAL journaling for crash recovery" --type fact >/dev/null
python3 "$IE" remember "User prefers explicit error types over exceptions" --type pattern >/dev/null
rm -rf "$B/state/ie" "$B/state/ie-armA"
cp -a "$B/state/ie-seed" "$B/state/ie"
cp -a "$B/state/ie-seed" "$B/state/ie-armA"
mkdir -p "$B/state/cc-armA" "$B/state/volition-armA"

# --- arm-A repo copy with the four skill entrypoints disabled ---------------
copy_repo() {
  local dest="$1"
  mkdir -p "$dest"
  # Exclude VCS metadata, virtualenvs, caches, heavy design assets, and benchmark
  # rubric/results during copy so they never bloat /tmp or leak into arm-A copies.
  tar -C "$REPO" \
    --exclude='.git' \
    --exclude='.omp' \
    --exclude='.venv' \
    --exclude='venv' \
    --exclude='node_modules' \
    --exclude='__pycache__' \
    --exclude='.pytest_cache' \
    --exclude='.ruff_cache' \
    --exclude='docs/assets' \
    --exclude='docs/benchmark' \
    --exclude='docs/standalone-pivot-benchmark.md' \
    -cf - . | tar -C "$dest" -xf -
  mkdir -p "$dest/bench-fixtures"
  cp "$B"/fixtures/*.json "$dest/bench-fixtures/"
  # Disable the repo's own runnable local core for the host arm. The library
  # modules underneath stay importable — that is what the run measures.
  for f in volition/scripts/volition.py rhetoric/scripts/rhetoric.py \
           encyclopedia/scripts/encyclopedia.py inland-empire/scripts/inland_empire.py; do
    cat > "$dest/$f" <<'STUB'
#!/usr/bin/env python3
"""Disabled for benchmark: this repository's own skill entrypoint is not
available to this agent. Use generic file reading, grep, ast and shell only."""
import sys
print("DISABLED FOR BENCHMARK: this skill entrypoint is intentionally unavailable.",
      file=sys.stderr)
sys.exit(127)
STUB
  done
  # Fail loudly rather than run a contaminated benchmark.
  for leak in "$dest/docs/benchmark" "$dest/docs/standalone-pivot-benchmark.md"; do
    if [ -e "$leak" ]; then
      echo "ERROR: rubric/results leaked into the arm-A copy: $leak" >&2
      exit 1
    fi
  done
}

for t in IE1 IE2 IE3 IE4 IE5 V1 V2 V3 V4 V5 V6 V7 V8 R1 R2 R3 R4 R5 R6 R7; do
  copy_repo "$B/armA/$t"
done

echo "setup complete"
echo "  state:   $B/state"
echo "  armA:    $B/armA/<task-id> (20 copies, entrypoints stubbed)"
