---
name: volition
description: Agency and execution. Edit code semantically, invoke LLMs, search the web, and query security services.
version: 7.0.0
license: MIT
dependencies:
  - python>=3.12
  - httpx
  - numpy
  - pydantic
optional_dependencies:
  - model2vec  # optional — see pyproject [project.optional-dependencies].embeddings
metadata:
  phase: 7
---

# Volition: The Will to Act
<img src="../docs/assets/designs/pale-circuit-volition.png" alt="Volition — Pale Circuit Software box art" width="260" />

> "Between stimulus and response there is a space. In that space is our power
> to choose our response. In our response lies our growth and our freedom."
> — Viktor Frankl

## Overview

**Volition** is the executive function of the Cognitive Construct. It transforms intent into deliberate, recoverable action through a five-stage pipeline: classify intent, build an action plan, validate before acting, execute with fallback recovery, and learn from outcomes.

Volition replaces reactive keyword matching with semantic understanding. When you say "make the auth module more secure," it routes to code editing — not to Shodan — because it understands meaning, not just keywords.

## Architecture

Every action flows through this pipeline:

```text
user prompt → Trust-Zone Guard (S1-Evo) + Intent Classifier (RRF + APS Conformal) + MuddleBench 2×2
                    |
        [Optional System-2 Toulmin deliberation on low margin / --system2]
                    |
        Epistemic Gate (Beta-Bernoulli posteriors + 1-step Discrete EFE, Rule 5 monotonic)
        + CASEL 6-Mode Consequence Policy (EMA-calibrated p̂_t × ĉ_t × reversibility)
        ├── clarify / approve / abstain / sandbox_preview → user (+ frame_rejection_options)
        └── direct / verify
                    |
         Plan Builder (DAG steps)
                    |
         Pre-flight Validator (6 passes: capability, input, risk, DAG, BDI commitments, PrivacyFlow)
                    |
           all passes OK?
             yes /    \ no
              |        CRITICAL flags → hard block (Rule 3)
         Safe-Continuation Executor (effect_id, pre_state_hash, postconditions, taint gate)
              |── failure on read/reversible → EDGAR RecoveryController (FactLedger + TabuList)
              |── failure on irreversible    → hard abort (Rule 6)
              |
         Intention-vs-Outcome Faithfulness Check + Living iAm.md Self-Model
              |
         result → user
```

The classifier fuses two signals via Reciprocal Rank Fusion (RRF): embedding similarity (Model2Vec, weighted 0.7) and keyword overlap (weighted 0.3). Historical feedback from prior executions provides a conservative adjustment (+-10%). Alongside scalar routing scores, `epistemic.py` computes Adaptive Prediction Sets (`conformal_handler_set`), exponentially decayed Beta-Bernoulli reliability posteriors (`handler_posterior`: `mean_reliability`, `ci90_width`, `effective_samples`, `regime`), and a 1-step discrete Expected Free Energy advisory (`epistemic_advisory`: `proceed` | `investigate_first` | `clarify`), strictly monotonic per Constitution Rule 5.

## Commands

### `act "<action>"`
Execute a general action. Volition classifies intent, builds an action plan, validates it, and executes.

```bash
python3 volition.py act "refactor the authentication module for better security"
```

**Output:**
```json
{
  "status": "success",
  "handler": "code_edit",
  "confidence": 0.71,
  "plan_id": "plan-a1b2c3d4",
  "outcomes": [
    {"step_id": "step-1", "handler": "code_edit", "status": "success", "summary": "..."}
  ]
}
```

**Options:**
- `--handler <name>`: Override automatic routing (`code_edit`, `llm_call`, `web_search`, `security`)
- `--confirm`: Pre-confirm security actions (and commit sandboxed mutations)
- `--verbose`: Show full classification breakdown with embedding, keyword, and fused scores for all candidates
- `--dry-run`: Show the action plan, CASEL policy decision, and 6-pass pre-flight result without executing
- `--system2`: Force offline Rhetoric Toulmin System-2 deliberation on candidate handlers
- `--no-recovery`: Disable EDGAR bounded recovery (enforce strict Rule 6 abort on any step failure)

### `edit "<symbol>" "<change>"`
Locate a symbol by name with the local AST symbol locator and report its file, line range, and kind. Nothing is written: the result carries `"mode": "locate_only"` and `"applied": false`, plus an optional unapplied `patch_suggestion`.

```bash
python3 volition.py edit "UserAuth.validate" "add rate limiting check at start"
```

**Options:**
- `--project <path>`: Project root (default: current directory)
- `--fallback`: Ask the configured LLM for a unified-diff suggestion when no `--replacement` is given; the suggestion is never applied
- `--replacement "<text>"`: Set the located symbol's docstring to `<text>` and emit a deterministic unified-diff preview. The diff carries absolute line numbers and surrounding context, touches only the docstring, and is **never written to disk** (`"mode": "locate_only"`, `"applied": false`).

```bash
python3 volition.py edit "StateStore" "add a docstring" --replacement "Persistent local state store"
```

**Output:**
```json
{
  "status": "success",
  "handler": "code_edit",
  "summary": "Located function '_locate_symbol_in_project' at volition/scripts/volition.py:358-416",
  "data": {
    "symbol": "_locate_symbol_in_project",
    "file": "volition/scripts/volition.py",
    "start_line": 358,
    "end_line": 416,
    "kind": "function",
    "change": "add a docstring",
    "mode": "locate_only",
    "applied": false,
    "patch_suggestion": null
  }
}
```

### `query "<service>" "<query>"`
Query external services for information.

**Services:**
- `web`: General web search via openai-websearch-mcp
- `security`: Security reconnaissance via Shodan (requires confirmation)
- `llm`: Consult an LLM for expert advice

```bash
# Web search
python3 volition.py query web "latest Python 3.13 features"

# Security query (explicit confirmation required)
python3 volition.py query security "exposed MongoDB instances in AS12345" --confirm

# LLM consultation
python3 volition.py query llm "best practices for JWT token rotation" --tag coding
```

**Options:**
- `--provider <name>`: Override LLM provider for `llm` service
- `--tag <tag>`: Task tag for LLM routing (coding, reasoning, creative, general)
- `--confirm`: Pre-confirm security queries (use with caution)

### `capabilities`
List available capabilities and their status.

```bash
python3 volition.py capabilities
```

### `commit <add|list|revoke|fulfill>`
Manage persistent Bratman-style BDI commitments stored in SQLite WAL that filter and constrain downstream plans during Pre-flight Pass 5.

```bash
# Constrain edits to auth/ and forbid external network calls
python3 volition.py commit add "Only edit auth module" --allow-scope auth --no-network

# Inspect active commitments
python3 volition.py commit list

# Revoke or fulfill a commitment by ID
python3 volition.py commit revoke cmt-a1b2c3d4
python3 volition.py commit fulfill cmt-a1b2c3d4
```

### `self-model`
Inspect or refresh Volition's evidence-backed `iAm.md` self-model (and `iAm.json` mirror) derived strictly from `StateStore` telemetry and live capability probes.

```bash
python3 volition.py self-model --refresh --json
```

**Output:**
```json
{
  "code_editing": {"status": "available", "backend": "ast_symbol_locator", "languages": ["python", "typescript", "javascript", "rust", "go"]},
  "llm_consultation": {"status": "available", "providers": ["openai", "anthropic", "deepseek", "gemini", "grok", "mistral"]},
  "web_search": {"status": "available", "backend": "openai-websearch"},
  "security_queries": {"status": "restricted", "backend": "shodan", "rate_limit": "10/hour"}
}
```

## Confidence Gating

When the classifier is not confident enough to route (fused score below threshold, default 0.65), Volition asks instead of guessing:

```json
{
  "status": "clarification_required",
  "message": "Intent is ambiguous. Did you mean one of these?",
  "candidates": [
    {"handler": "code_edit", "confidence": 0.52, "embedding_score": 0.55, "keyword_score": 0.49},
    {"handler": "security", "confidence": 0.48, "embedding_score": 0.46, "keyword_score": 0.51}
  ],
  "action": "your original prompt text"
}
```

This is Constitution Rule 1: uncertainty is information, not a bug. Override with `--handler` if you know what you want.

## Multi-Step Plans

Compound actions ("review the auth module and fix any issues") are split into a DAG of steps with dependency ordering:

```json
{
  "plan_id": "plan-a1b2c3d4",
  "steps": [
    {"step_id": "step-1", "handler": "llm_call", "action": "Review the authentication module", "depends_on": []},
    {"step_id": "step-2", "handler": "code_edit", "action": "Apply fixes from step-1", "depends_on": ["step-1"]}
  ]
}
```

Steps execute in topological order. Output from earlier steps flows as input to later steps. Use `--dry-run` to inspect the plan before execution.

## Pre-flight Validation

Before any plan executes, six validation passes run:

| Pass | Detects |
|------|---------|
| 1. Capability check | Handler unavailable, missing API keys, disabled feature flags |
| 2. Input validation | Malformed inputs, missing fields, invalid step references |
| 3. Risk assessment | Unconfirmed security actions, high-risk steps without safeguards |
| 4. Dependency check | Circular dependencies, unreachable steps, broken references |
| 5. Commitment coherence | Steps violating active Bratman BDI commitments (`scope_allow`, `scope_deny`, `forbidden_handlers`, `--no-network`) |
| 6. Information flow | Sensitive data (`api_key_or_token`, `private_key_block`, `.env`/credentials, `sensitivity: secret`) flowing directly or via DAG dependencies to external sinks |

If any pass produces a CRITICAL flag, the plan is blocked and the flags are returned to the user. Volition does not auto-remediate CRITICAL flags (Constitution Rule 3).

## Recovery & Safe Continuation

- **Safe Continuation**: Every step receives a deterministic `effect_id` persisted in SQLite (`step_executions`) for idempotent replay, optional `expected_pre_hash` optimistic concurrency (`STALE_STATE_CONFLICT`), and deterministic postcondition/taint verification (`corrupted`, `stale`, `fabricated_success`, Python `ast.parse` syntax verification, non-empty search results).
- **EDGAR Bounded Recovery**: On `read`/`reversible` step failures (when `recovery_budget > 0`), `RecoveryController` preserves verified facts in `fact_ledger`, blocks duplicate failing invocations via `TabuList`, and chooses among guided continuation, dependency-scoped rollback, clean restart, or reflective restart. `irreversible` handlers (`security`) and `STALE_STATE_CONFLICT` errors ALWAYS hard-abort (Constitution Rule 6).

## Security Constraints (R.22-R.23)

### Shodan Queries

Shodan queries are **restricted operations** with mandatory safeguards:

1. **Explicit --confirm Flag Required (R.22.1)**: Every Shodan query requires `--confirm` to execute. Without it, the query returns a `confirmation_required` status with guidance:
   ```bash
   python3 volition.py query security "exposed MongoDB instances" --confirm
   ```

2. **Disable Flag (R.22.2)**: Disable Shodan via environment:
   ```bash
   VOLITION_DISABLE_SHODAN=true
   NOCP_FLAG_SHODAN_ENABLED=false
   ```

3. **Data Redaction (R.22.3)**: IP addresses in results are partially redacted (e.g., `192.168.xxx.xxx`).

4. **Audit Logging with Severity (R.22.4)**: All queries are logged to `~/.volition/shodan_audit.jsonl` with fields: `requester`, `query`, `target`, `result_count`, `severity`, and `timestamp`.

5. **Rate Limiting (R.23.1)**: Maximum 10 queries per hour. Exceeding this limit returns an error with the remaining cooldown time.

6. **Clear Error on Unconfirmed (R.23.2)**: Unconfirmed queries return explicit guidance.

## Configuration

### Required Environment Variables

Set in `.env.local`:

```bash
# Code Editing (AST symbol locator) — no API key required, local stdlib AST

# LLM Consultation (at least one required)
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
DEEPSEEK_API_KEY=sk-...

# Web Search
OPENAI_API_KEY=sk-...  # Shared with LLM

# Security Queries
SHODAN_API_KEY=...  # Optional, enables security queries
```

### Tuning Variables

```bash
VOLITION_CONFIDENCE_THRESHOLD=0.65   # Classification confidence gate
VOLITION_EMBEDDING_WEIGHT=0.7        # Weight for embedding signal in RRF
VOLITION_KEYWORD_WEIGHT=0.3          # Weight for keyword signal in RRF
VOLITION_LEARNING_RATE=0.2           # Feedback adjustment sensitivity
VOLITION_MINE_SKILLS=0               # Set to 1 to mine sibling */SKILL.md prototypes
```

## Backends

Volition uses these libraries internally (implementation details are **opaque**):

- **ast_symbol_locator**: local stdlib AST symbol location (no language server)
- **cross-llm**: Multi-provider LLM access
- **openai-websearch**: Web search with reasoning
- **shodan-client**: Security reconnaissance

You interact only through Volition's unified command interface. The underlying protocols (MCP, HTTP APIs) and the local AST symbol locator are hidden.

## Error Handling

Volition returns structured errors without exposing internal details:

```json
{"status": "error", "code": 2, "message": "Symbol not found: UserAuth.validate"}
```

Error codes:
- `1`: Invalid input
- `2`: Resource not found
- `3`: Backend unavailable
- `4`: Permission denied (e.g., unconfirmed security query)

## Synergies

Volition integrates with other Cognitive Construct skills:

- **→ Inland Empire**: Completed actions are logged as memories for future recall
- **← Rhetoric**: When `RHETORIC_PREFLIGHT` is enabled, high-risk steps trigger a Rhetoric deliberation before execution
- **← Encyclopedia**: Code edits can fetch documentation context

Synergies operate transparently — if a downstream skill is unavailable (e.g., `shared.synergies` import fails), Volition continues without error. No feature flag is required; synergies are always attempted when the corresponding module is available.

## Constitution

Seven inviolable rules govern Volition's behavior. See `constitution.md` for full text.

1. **Never execute** when the classifier is not confident — ask for clarification
2. **Never execute** a security action without `--confirm`
3. **Never execute** a plan that fails pre-flight validation
4. **Never hide** classification uncertainty from the user
5. **Never let** feedback adjustment override safety constraints
6. **Always abort** the entire plan on step failure
7. **Always log** before acting (audit entry written before execution begins)

## Files

- `~/.volition/audit.log`: General audit trail (JSONL, append-only)
- `~/.volition/shodan_audit.jsonl`: Shodan-specific audit log with severity metadata
- `~/.volition/rate_limits.json`: Rate limit state
- `~/.volition/iAm.md` & `iAm.json` (or `<COGNITIVE_CONSTRUCT_STATE_DIR>/iAm.*`): Evidence-backed capability self-model
- `~/.cognitive-construct/state.db`: Shared SQLite WAL store (`commitments`, `step_executions`, `fact_ledger`, `feedback_signals`, `events`)
