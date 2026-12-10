---
name: inland-empire
description: >-
  Subconscious memory layer. Absorbs observations, surfaces associative memories
  as hypotheses, and builds context across sessions. Commands: remember, consult,
  surface, forget, stats.
version: 2.1.0
license: MIT
dependencies:
  - memory_libsql
optional_dependencies:
  - openmemory  # optional
metadata:
  env_vars:
    required: []
    optional:
      - LIBSQL_URL
      - LIBSQL_AUTH_TOKEN
      - MEM0_API_KEY
      - POSTGRES_URL
      - INLAND_EMPIRE_STATE_DIR
---

# Inland Empire
<img src="../docs/assets/designs/pale-circuit-inland-empire.png" alt="Inland Empire — Pale Circuit Software box art" width="260" />

> "This is your gut feeling. The raw data of the soul. When logic fails, consult the Empire."

## What It Is

Inland Empire is the **subconscious memory** of the Cognitive Construct. It does not merely store and retrieve — it *absorbs* observations, *associates* related memories, and *surfaces* relevant context without being asked.

Where other memory tools are filing cabinets, Inland Empire is a gut feeling that interrupts you mid-thought: *"This reminds me of something..."*

Inland Empire speaks in **two registers**. When you `consult`, it behaves like a colleague's research — returning evidence you evaluate on its merits. When you `surface`, it behaves like a colleague's hunch — an associative leap that may not be literally true but points toward something your conscious reasoning missed.

This distinction matters for how you *receive* output. Consult results are data to verify. Surface associations are hypotheses to hold lightly — provocations that should inflect your thinking even when they don't directly answer your question.

## How It Works

You interact through five commands. Inland Empire handles storage, routing, and retrieval internally — you never specify backends or worry about where memories live.

### `remember "<text>"`

Commit something to memory. Inland Empire classifies it automatically and stores it in the appropriate backend.

```bash
python3 scripts/inland_empire.py remember "User prefers verbose error messages"
python3 scripts/inland_empire.py remember "The auth flow has a race condition on concurrent logins"
python3 scripts/inland_empire.py remember "Currently debugging the payment webhook timeout"
```

Inland Empire infers the memory type from content:

| Inferred Type | What It Looks Like | Storage |
|---|---|---|
| **fact** | Stable knowledge, preferences, decisions | Structured graph (LibSQL) |
| **pattern** | Recurring observations, behaviors, tendencies | Semantic memory (Mem0) |
| **context** | Session-specific notes, transient state | Local session file (JSONL) |

The `--type` flag exists as an override but should rarely be needed:

```bash
python3 scripts/inland_empire.py remember "Flaky test in CI every Monday" --type pattern
```

**Response:**
```json
{
  "status": "ok",
  "command": "remember",
  "result": {
    "stored": true,
    "inferred_type": "fact"
  }
}
```

### `consult "<query>"`

Actively search memory. Queries all available backends and returns results ranked by relevance.

```bash
python3 scripts/inland_empire.py consult "authentication"
python3 scripts/inland_empire.py consult "user preferences" --depth deep
```

**Options:**
- `--depth shallow|deep`: Controls per-backend result count (shallow: up to 5, deep: up to 20). Total results may exceed these when multiple backends are enabled.
- `--type fact|pattern|context`: Filter to one memory type

**Response:**
```json
{
  "status": "ok",
  "command": "consult",
  "result": {
    "query": "authentication",
    "depth": "shallow",
    "results": [
      {
        "summary": "The auth flow has a race condition on concurrent logins",
        "type": "pattern",
        "score": 0.87,
        "observed_at": "2025-12-10T14:30:00Z"
      },
      {
        "summary": "Auth service runs on port 8080 behind nginx proxy",
        "type": "fact",
        "score": null,
        "observed_at": null
      }
    ],
    "partial": false,
    "degraded_reasons": []
  }
}
```

The `partial` flag is `true` whenever a backend timed out/was unavailable **or** ranking degraded (listed in `degraded_reasons`). Specifically, when `degraded_reasons` contains only `["model2vec_unavailable"]`, all local backends succeeded and results are complete — only semantic re-ranking degraded to lexical overlap.

Consult results are **evidence** — evaluate them the way you'd evaluate search results. Check relevance, check recency, use or discard.

### `surface "<context>"`

Ask Inland Empire what it associates with the current situation. Unlike `consult` (which searches for specific terms), `surface` casts a wide net across all memory types looking for anything tangentially relevant.

This is the "gut feeling" command — use it when starting a new task, returning from a break, or when something feels familiar but you can't place it.

```bash
python3 scripts/inland_empire.py surface "refactoring the payment module"
python3 scripts/inland_empire.py surface --no-impression "refactoring the payment module"
```

#### Interpreting Associations & the Associative Field

Surface results are **hypotheses**, not evidence. Alongside `associations`, `surface` returns a deterministic `field` computed locally via Personalized PageRank, Determinantal Point Process (DPP) redundancy repulsion, and Fiedler/Forman bridge detection — zero LLM calls, running offline in milliseconds:

1. **Follow `field.bridge_paths` across seams.** A bridge path links your surface context through an intermediate anchor to a distant memory that shares zero keywords with the prompt (`fiedler_cut: true`, negative `forman_curvature`). Check whether that distant mechanism explains the surface symptom better than repetitive surface matches.
2. **Read `field.orthogonal_clusters` as distinct themes.** MAP DPP repels near-duplicate echoes (`repelled_redundant_count`) so each cluster represents a separate thread rather than five rewordings of the same observation.
3. **Treat `field.impression` as an oblique structural hunch.** When non-null (default; suppress with `--no-impression`), it points across the top bridge seam and surface tension. Absorb it as a cue to inspect the bridge path rather than paraphrasing it verbatim.

**Wrong:** *"Inland Empire surfaced 3 memories: [list each one with summary]."*

**Right:** *"The bridge path connects the webhook timeout cluster through the settlement clearing anchor to a 120s dedup-ledger TTL — that distant mechanism explains the duplicate billing better than raising the edge timeout."*

**Response:**
```json
{
  "status": "ok",
  "command": "surface",
  "result": {
    "context": "refactoring the payment module",
    "associations": [
      {
        "summary": "Payment webhook timeout issue was caused by missing retry logic",
        "type": "pattern",
        "relevance": "high",
        "score": 0.72,
        "observed_at": null
      }
    ],
    "field": {
      "engine": "ppr+dpp+fiedler_forman",
      "orthogonal_clusters": [],
      "bridge_paths": [],
      "impression": "Something beneath the surface connects ...",
      "repelled_redundant_count": 2,
      "cold_start_mode": false,
      "graph_nodes": 42,
      "graph_edges": 98,
      "explicit_edges": 34,
      "implicit_edges": 64,
      "compute_ms": 2.4,
      "degraded_reasons": []
    },
    "partial": false,
    "degraded_reasons": []
  }
}
```
### `forget "<query>"`

Selectively remove memories. Useful for clearing stale context, correcting wrong information, or pruning noise.

```bash
python3 scripts/inland_empire.py forget "payment webhook timeout"
python3 scripts/inland_empire.py forget --type context --before 7d
```

**Options:**
- `--type fact|pattern|context`: Restrict to one memory type
- `--before <duration>`: Forget entries older than duration (e.g., `7d`, `30d`)
- `--dry-run`: Show what would be forgotten without deleting

### `stats`

Backend health and memory statistics.

```bash
python3 scripts/inland_empire.py stats
```

**Response:**
```json
{
  "status": "ok",
  "command": "stats",
  "result": {
    "version": "2.1.0",
    "backends": {
      "graph": {"status": "available", "mode": "local"},
      "semantic": {"status": "available", "mode": "hosted"},
      "session": {"status": "available", "entries": 42},
      "associative_field": {"status": "available", "engine": "ppr+dpp+fiedler_forman", "embeddings": "model2vec"}
    }
  }
}
```

## Storage Architecture

Inland Empire unifies multiple backends behind a single interface. The user never selects a backend — routing is internal.

```text
                  ┌─────────────────────────┐
                  │     Inland Empire        │
                  │   (classify + route)     │
                  └────┬────────┬────────┬───┘
                       │        │        │
                ┌──────▼──┐ ┌───▼────┐ ┌─▼──────────┐
                │  Graph  │ │Semantic│ │  Session    │
                │ (facts) │ │(patterns)│ │ (context)  │
                ├─────────┤ ├────────┤ ├────────────┤
                │ LibSQL  │ │  Mem0  │ │   JSONL    │
                │ SQLite  │ │ Cloud  │ │   local    │
                └─────────┘ └────────┘ └────────────┘
                  always      optional     always
```

**Backend detection** (from environment):
- **Graph**: Always available. Uses `LIBSQL_URL` if set, otherwise local SQLite.
- **Semantic**: Requires `MEM0_API_KEY`. Gracefully disabled when not set — patterns stored in graph as fallback.
- **Session**: Always available. Local JSONL file in `INLAND_EMPIRE_STATE_DIR`.

## When to Use

- **Remember** something that doesn't belong in code or config files
- **Consult** before making decisions that might repeat past mistakes — results are facts to evaluate
- **Surface** for the question *what am I not seeing?* — when starting unfamiliar work, when something feels familiar but you can't place it, or when linear reasoning has stalled
- **Forget** stale context that's no longer relevant
- Build institutional memory that **survives context window compression**

## When NOT to Use

- Structured project data → use files, databases, or config
- Code-level documentation → use comments and docstrings
- Ephemeral debugging notes → use the session scratchpad, not persistent memory
- Anything that needs to be version-controlled → use git

## Synergies

Inland Empire integrates with other Cognitive Construct skills:

- **← Rhetoric**: Significant deliberation outcomes are worth remembering
- **← Encyclopedia**: Research findings can be stored as facts
- **→ Rhetoric**: Surfaced memories inform deliberation context
- **→ Volition**: Recalled patterns guide action selection

## Configuration

| Variable | Purpose | Default |
|---|---|---|
| `LIBSQL_URL` | Graph database URL | `file:./memory-tool.db` (local) |
| `LIBSQL_AUTH_TOKEN` | Remote Turso auth | (none) |
| `MEM0_API_KEY` | Mem0 Cloud API key | (none — semantic backend disabled) |
| `POSTGRES_URL` | Self-hosted Mem0 (reserved, not yet supported) | (none) |
| `INLAND_EMPIRE_STATE_DIR` | Storage directory override | current directory |

## Error Handling

All commands return JSON with `"status": "ok"` or `"status": "error"`:

```json
{
  "status": "error",
  "command": "remember",
  "error": {
    "message": "Not initialized",
    "code": "NOT_INITIALIZED"
  }
}
```

Backend failures are isolated — if one backend fails, others still return results. The `partial` flag is `true` when a backend fails/times out or when `degraded_reasons` is non-empty (e.g. `["model2vec_unavailable"]` means ranking degraded to lexical overlap, not that stored results are missing).

## Constitution

Seven inviolable rules govern Inland Empire's behaviour. See `constitution.md` for full text.
