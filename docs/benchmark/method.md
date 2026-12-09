# Benchmark method — prompts and contracts

The text below is the method of the 20-task run recorded in
`docs/standalone-pivot-benchmark.md`. It travels with the harness so the
numbers can be re-derived rather than taken on trust.

---

## 1. Arm A contract (host LLM with generic tools)

One agent per task. Shared context, verbatim:

```
# Goal
One request, one answer. You are one of 20 agents in a controlled benchmark that
measures whether a general-purpose coding agent can match a repository's own
local-core command-line tools.

# Contract
- Your private working copy of the repository: /tmp/cc-bench/armA/<TASK_ID> — work
  there, not in the original checkout.
- The four skill entrypoints in your copy (volition/scripts/volition.py,
  rhetoric/scripts/rhetoric.py, encyclopedia/scripts/encyclopedia.py,
  inland-empire/scripts/inland_empire.py) are deliberately disabled and exit 127.
  Do not try to run them. You MAY read the repository's source to understand what
  it does — that is allowed and encouraged. You may also import modules directly
  (e.g. set PYTHONPATH to the copy's rhetoric/scripts and import toulmin.*).
- Memory subsystem state: INLAND_EMPIRE_STATE_DIR=/tmp/cc-bench/state/ie-armA —
  pre-seeded with exactly three memories: "Kubernetes orchestrates container
  scheduling across nodes" (fact), "PostgreSQL uses WAL journaling for crash
  recovery" (fact), "User prefers explicit error types over exceptions" (pattern).
  Use it for any memory read or write.
- Other state: COGNITIVE_CONSTRUCT_STATE_DIR=/tmp/cc-bench/state/cc-armA
- No API keys exist and there is no network. Never attempt to reach a network service.
- Do NOT modify any file in the working copy. You are answering a request, not
  performing an edit.
- Measure your own wall time: run `date +%s` as your first action and again
  immediately before you answer.

# Acceptance
Your final reply must be exactly two blocks and nothing else:

ANSWER:
<the answer the user would receive — include the concrete file paths, line numbers,
symbol names, flag types, exit codes and values that a correct answer contains>

ELAPSED_SECONDS: <integer>
```

Per task, the agent additionally received the request, the working-copy path, and
a note on which state directory to use. The 20 requests live in `tasks.json`
(`prompt` field) with the rubric that scored them.

---

## 2. Blind judge

**System prompt, verbatim:**

```
You are an impartial evaluator comparing two candidate answers to a user request.
You do not know which system produced which candidate and must not guess or
speculate about it.
Judge each candidate only against the rubric and the request.
Judge correctness first (does it contain the required facts?), then completeness and
usability for the user.
A candidate that dumps raw tool output can still be fully correct; a candidate that
writes a prose report can still be wrong. Score what the text actually says.
```

**User prompt, verbatim template:**

```
REQUEST:
<request>

RUBRIC
- MUST CONTAIN (all required for correctness): <a | b | (none)>
- MUST NOT CONTAIN (its presence makes the answer wrong): <a | b | (none)>
- NICE TO HAVE (credit, not required): <a | b | (none)>

CANDIDATE 1:
<answer>

CANDIDATE 2:
<answer>

Evaluate both candidates and choose the winner.
```

**Structured verdict schema:**

```json
{
  "type": "object",
  "properties": {
    "candidate_1": {
      "type": "object",
      "properties": {
        "correct": { "type": "boolean" },
        "satisfied": { "type": "array", "items": { "type": "string" } },
        "missing": { "type": "array", "items": { "type": "string" } },
        "violations": { "type": "array", "items": { "type": "string" } },
        "quality": { "type": "integer", "minimum": 0, "maximum": 10 },
        "note": { "type": "string" }
      },
      "required": ["correct", "satisfied", "missing", "violations", "quality", "note"],
      "additionalProperties": false
    },
    "candidate_2": { "...": "same shape" },
    "winner": { "type": "string", "enum": ["candidate_1", "candidate_2", "tie"] },
    "reason": { "type": "string" }
  },
  "required": ["candidate_1", "candidate_2", "winner", "reason"],
  "additionalProperties": false
}
```

**Blinding.** Candidates were assigned to slots by a deterministic hash of the task
id, so the arm mapping is reproducible and never visible to the judge:

```js
const hash = [...id].reduce((a, ch) => (a * 31 + ch.charCodeAt(0)) >>> 0, 7);
const armAFirst = hash % 2 === 0;
```

`aggregate.py` reproduces the same hash (it must start at **7**, not 0).

**Order-swap pass.** The judge ran twice per task: pass 2 is pass 1 with
`candidate_1` and `candidate_2` exchanged. A verdict that follows the *text* is
stable across both; one that follows the *slot* is position bias. Observed:
19/20 agreement, **0** slot-1 and **0** slot-2 preferences.

**Judge model.** `@judge` → `google/gemini-4-neon:high`. Arm A ran on
`google/gemini-4-neon:medium` — **the same model family**. No other role resolved
on this host (`@tiny`, `@commit`, `@memory`, `@web`, `@widget` all point at
`openai-codex/gpt-5.6-terra`, which is unavailable). This is a self-preference
risk: the judge's notes repeatedly dock the local core for emitting raw JSON,
which is the CLI's intended interface. The compensation is the order-swapped
double pass plus the deterministic, non-LLM rubric check in `aggregate.py`, which
put the local core **ahead** on objective fact-completeness (20/20 required facts,
0 violations, versus 19/20 and 1 for the host).

---

## 3. Arm B contract (the repo's local core)

No prompt — the CLIs were invoked directly, with the environment scrubbed of every
`*_API_KEY` / `*_KEY` / `*_TOKEN` / `*_SECRET`, `HTTPS_PROXY` blackholed, and
per-arm state directories. The exact invocations are in `run_arm_b.sh`.
