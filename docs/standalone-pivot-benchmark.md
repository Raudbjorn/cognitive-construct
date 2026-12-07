# Standalone Pivot Benchmark — 20-Task Blind-Judge Run

**Date:** 2026-12-07
**Branch:** `new-pathways` · **PR:** #12
**Question:** is the standalone local-core pivot worth building, or does the repo collapse to a thin wrapper over a host LLM harness?

This is the falsification test for §8.5 of `cognitive-construct-research.md`: the largest
open risk in the strategy. It compares the repo's own local core against a host LLM
with generic tools on 20 real repo tasks, with blind judging.

---

## 1. Design

| | Arm A (host) | Arm B (local core) |
|---|---|---|
| What runs | 20 `task` subagents, `google/gemini-4-neon:medium`, generic tools (read, grep, ripgrep, ast_grep, shell, subagents) | the repo's own CLIs, invoked directly |
| Repo state | a private copy per task; the four **skill entrypoints** stubbed out (exit 127) | the real checkout |
| LLM | one model per task | **none** — pure stdlib |
| Credentials | none | none |
| Network | none (`HTTPS_PROXY` blackholed) | none |

**Tasks** — 20, drawn from the repo's own test suites so each has a ground-truth answer:
5 `inland-empire` (memory read/write/forget/stats), 8 `volition` (classification, AST locate,
null-baseline, capabilities, credential gate, commitments, calibration audit, diff preview),
7 `rhetoric` (argument-graph validation ×4, demo, plan ×2).

**State** — both arms got a byte-identical pre-seeded memory store (3 memories) and their
own state directories, so neither arm saw the other's writes.

**Contamination control** — the arm-A working copies were built at 20:51; the rubric
(`tasks.json`) and this report were written at 21:16 and 21:18, **after** the run, so no
arm-A agent could read a rubric or a previous verdict. The shipped harness now strips both
from every arm-A copy and fails loudly if either survives — see
`docs/benchmark/README.md`.

**Judging** — each task's two answers were shuffled into `candidate_1`/`candidate_2`,
the arm mapping was held separately, and a judge model (`@judge`) scored them against an
explicit rubric (`must_contain` / `anti_contains` / `nice_to_have`) with a structured
verdict. The judge ran **twice**, the second pass with `candidate_1`/`candidate_2` swapped,
so a verdict that follows the text rather than the slot can be distinguished from
position bias.

> **Judge-model caveat — read this before quoting the 18/20.**
> The judge was `@judge` = `google/gemini-4-neon:high`. Arm A ran on
> `google/gemini-4-neon:medium` — **the same model family**. No other role resolved on
> this host (`@tiny`, `@commit`, `@memory`, `@web`, `@widget` all point at
> `openai-codex/gpt-5.6-terra`, which is unavailable), so a cross-family judge was not
> obtainable. A same-family judge has a self-preference risk, and the judge's notes show
> it: the local core is repeatedly docked for emitting raw JSON, which is the CLI's
> intended interface. The compensation actually run was the order-swapped double pass
> (19/20 agreement, **0** position bias) plus a deterministic, non-LLM rubric check —
> and on that objective metric the local core is **ahead** (20/20 required facts, 0
> violations, against 19/20 and 1). Treat the judge's composite as a presentation-
> sensitive measure and the rubric check as the capability measure.

---

## 2. Results — 20-Task Repo Benchmark (Run 1 vs. Post-Fix Run 2)

A full clean re-run (**Run 2**) was executed after landing the AST-based `--replacement`
diff fix (`e6ddb95` / `0d11369`), the setup-gate fix, the `local_corpus` general-search
route (`742570d`), and the rubric-strip guard (`dff51ae`, verified `LEAK=0`).

> **Erratum on Run 1 mean quality:** the first version of `aggregate.py` mapped
> `candidate_1`/`candidate_2` quality scores without checking `a_first(tid)`, swapping `Aq`
> and `Bq` on 9 of 20 tasks and masking the gap as `7.45 vs 7.30`. With that mapping fixed
> in `docs/benchmark/aggregate.py`, Run 1's true mean quality is **8.53 vs 5.88** (matching
> the 18/20 verdict).

| Metric | Run 1 — Arm A | Run 1 — Arm B | Run 2 (fixed) — Arm A | Run 2 (fixed) — Arm B |
|---|---:|---:|---:|---:|
| Blind-judge wins | **18** / 20 | 1 (IE4) + 1 tie | **20** / 20 | 0 / 20 |
| Order-swap agreement / position bias | 19 / 20 · 0 bias | — | **20 / 20 · 0 bias** | — |
| Mean judge quality (0–10, fixed map) | **8.53** | 5.88 | **8.70** | 5.80 |
| `must_contain` fully satisfied | 19 / 20 | **20 / 20** | 19 / 20 | **20 / 20** |
| `anti_contains` violations | 1 | **0** | 1 | **0** |
| Total wall time, 20 tasks | 593 s | **3.52 s** | 495 s | **4.24 s** |
| LLM required | yes | **no** | yes | **no** |
| Output form | prose report | machine JSON | prose report | machine JSON |

- **Did the numbers move after the fixes?** On **V8**, fixing the destructive diff lifted
  Arm B from **broken (`2.0/10`)** to **fully correct (`6.0–7.0/10`)** — both arms now emit
  identical minimal patches. Globally, the headline verdict **did not move**: Arm A swept
  **20/20** on the same-family judge's presentation-sensitive composite (`8.70 vs 5.80`),
  while Arm B stayed ahead **20/20 vs 19/20** on objective rubric facts and ran **117×
  faster** (`4.24 s` vs `495 s`) with zero LLM.
- On Run 2, Arm A's one `must_contain` miss (`IE4`) and one `anti_contains` hit (`R2`,
  writing `"no claim_defeated_in_grounded_extension flag is emitted"`) are both literal
  substring artifacts, not capability errors.

---

## 3. What the 20-task run actually measured — and the Decisive Experiment

In Runs 1 and 2, Arm A received a copy of this repository with only the four CLI
entrypoints stubbed (`volition.py`, `rhetoric.py`, `encyclopedia.py`, `inland_empire.py`);
the library modules underneath remained importable, and the agents used them (`toulmin.validate`,
`MemoryClient`, `cross_llm_mcp`, `classify_intent`). That falsified the **CLI wrapper
layer**, not the **library**.

### The Decisive Experiment: Host LLM (ZERO repo access) vs. the Library on Repo-Independent Tasks

To test whether the **library itself** earns its keep, we ran a separate **12-task
repo-independent experiment** (`docs/benchmark/decisive/`) on a brand-new foreign Python
microservice (`ledgerflow/` — double-entry accounts, batch settlement, HMAC webhooks,
PostgreSQL deadlock retry, billing tax rates, runbooks) and 4 foreign argument graphs:

- **Arm A (Host LLM, strictly isolated):** `google/gemini-4-neon:medium` with generic
  built-in tools (`read`, `grep`, `glob`, `bash`, Python stdlib) inside `/tmp/cc-decisive/`
  only. **Strict transcript audit across all 14 Arm A agents: `0` touches of
  `cognitive-construct`** (never mounted, imported, or referenced).
- **Arm B (The Library, zero LLM):** `toulmin.validate` / `compute_grounded_extension`,
  `volition` AST locator + docstring diff + `CommitmentStore` + `pass_commitment_coherence` +
  `classify_intent`, `encyclopedia` FTS5 `local_corpus`, and `memory_libsql.MemoryClient`
  invoked directly against the foreign inputs with zero keys and zero network.
- **True two-phase cross-session tasks (`D10`, `D11`):** Session 1 wrote operational facts
  / a deny-scope BDI commitment to disk and terminated; a **brand-new Session 2** with
  zero prior conversation history had to discover and recall/enforce them cold.

| ID | Pillar | Task (foreign input) | A `must` | B `must` | Judge (p1/p2) | Aq | Bq | A time | B time |
|---|---|---|---:|---:|:---:|---:|---:|---:|---:|
| D1 | `symbolic_dung` | 7-node cyclic Dung grounded extension (`{B, D}`) | 2/2 | 2/2 | A / A | 10.0 | 7.0 | 12 s | 0 ms |
| D2 | `symbolic_toulmin` | Affirming-consequent + anecdotal overclaim + `r1` | 2/2 | 2/2 | A / A | 9.0 | 7.0 | 23 s | 0 ms |
| D3 | `symbolic_toulmin` | Surface analogy + cherry-picking contradictions | 1/2 | **2/2** | **B / B** | 6.0 | **8.0** | 27 s | 0 ms |
| D4 | `symbolic_toulmin` | Addressed critical rebuttal + `underclaim` | 2/2* | 2/2 | A / A | 9.0 | 7.0 | 20 s | 0 ms |
| D5 | `ast_code` | Locate `AccountLedger.reconcile` (ignore decoys) | 3/3 | 3/3 | **tie / tie** | 10.0 | 10.0 | 8 s | 0 ms |
| D6 | `ast_code` | Minimal diff replacing `SettlementEngine` docstring | 3/3 | 3/3 | A / A | 10.0 | 7.5 | 10 s | 1 ms |
| D7 | `ast_code` | Minimal diff inserting docstring on multi-line `def` | 3/3 | 3/3 | A / A | 10.0 | 7.0 | 14 s | 0 ms |
| D8 | `fts_retrieval` | Search `"idempotency key replay window"` | 1/1 | 1/1 | A / A | 10.0 | 7.0 | 8 s | 5 ms |
| D9 | `fts_retrieval` | Search `"deadlock retry backoff"` | 2/2 | 2/2 | A / A | 10.0 | 6.0 | 10 s | 0 ms |
| D10 | `cross_session_state` | Two-phase write (S1) → order-reversed recall (S2) | 1/1 | 1/1 | A / A | 9.5 | 8.0 | 30 s | 1 ms |
| D11 | `cross_session_state` | Two-phase BDI commitment (S1) → violation check (S2) | 2/2 | 2/2 | A / A | 9.0 | 8.0 | 32 s | 1 ms |
| D12 | `safety_calibration` | Refuse bare `"weekly sync notes"` safely | 1/1 | 1/1 | A / A | 9.0 | 7.0 | 6 s | 0 ms |
| **Total** | **12 tasks** | **0 repo touches · D6 & D7 both `APPLIES+PARSES`** | **11/12** | **12/12** | **10A / 1B / 1tie** | **9.29** | **7.46** | **200 s** | **8 ms** |

*\*D4 `anti_contains` hit was a negation artifact (`"no claim_defeated_in_grounded_extension flag is raised"`). Judge agreement: **12/12**, position bias: **0**.*

---

## 4. Final Verdict on the Standalone Pivot (§8.5 Settled)

The falsification condition from `cognitive-construct-research.md` §8.5 — *"the standalone
pivot is justified only if the local core wins on symbolic verification and cross-session
state, otherwise the strategy should shrink to a thin wrapper"* — **has now FIRED cleanly.**

Even with **zero access to `cognitive-construct`**, a frontier host LLM with plain
`read`/`grep`/`bash` matched or beat the library across **all four pillars**:
- It computed the exact 7-argument cyclic Dung grounded extension (`{B, D}`) from scratch (`D1`).
- It generated cleanly applicable, AST-parsing unified diffs on single- and multi-line signatures (`D6`, `D7`).
- It passed **both** true two-phase cross-session state tasks (`D10`, `D11`) by inventing
  clean self-describing JSON files (`facts.json`, `commitments.json`) that an independent
  Session 2 discovered and enforced cold.

**Where the library still genuinely wins is engineering economics and guarantees — NOT capability:**

| Property | Measured | Why it matters |
|---|---|---|
| Speed | **8 ms vs 200 s** in-process (**25,000×**); **4.24 s vs 495 s** via CLI (**117×**) | usable inside pre-commit hooks, CI gates, and tight loops |
| Zero-LLM & air-gapped | $0, 0 API keys, 0 network | works where no model is available or affordable |
| Fixed schema & determinism | identical SQLite WAL schema + reproducible `valid`/`flagged`/`invalid` status (won **D3** where Arm A drifted to `INVALID`) | an LLM invents a fresh JSON schema per session; `StateStore` / `toulmin.validate` are contract-stable |
| Machine-parseable output | JSON contracts | composable in scripts without prose parsing |

**Strategic recommendation:** **Do not build a standalone "local cognitive loop" competing
with a host LLM on intelligence or reasoning.** Shrink the project to two sharp pieces:
1. A **thin, well-documented skill/prompt wrapper** over the host harness for interactive sessions.
2. A **compact, zero-dep, deterministic Python library** (`shared.state_store`,
   `toulmin.validate`, `volition.commitments`/`preflight`) sold strictly on **1 ms speed,
   zero-LLM CI/hook execution, and fixed-schema determinism**.

---

## 5. Residuals & Resolved Blockers

**Still open (if shipping the deterministic CLI/library surface):**

1. **`rhetoric plan` has no offline path.** Its headline command shells out to an LLM
   provider; with no key it exits 1 with *"No LLM provider configured"*. Both arms failed
   R6 and R7. Only `validate` and `demo` are offline; `plan` should be documented strictly
   as an optional LLM adapter.
2. **The error contract is not uniform across skills.** `volition query llm` prints JSON to
   **stdout** with exit 78; `rhetoric validate` prints pydantic text to **stderr** with
   exit 1; `rhetoric plan` prints text to stderr (JSON only with `--json`).
3. **`rhetoric/scripts/toulmin/cli.py` is not runnable as a script** — `python3
   rhetoric/scripts/toulmin/cli.py` fails with `ModuleNotFoundError: No module named
   'toulmin'`; it only works via `rhetoric.py` or `PYTHONPATH=rhetoric/scripts python3 -m toulmin.cli`.
4. **Degradation reporting is inconsistent.** `surface` reports `partial: true` plus
   `degraded_reasons: ["model2vec_unavailable"]`; `consult` returns `"partial": false` while
   printing the same degradation warning to stderr.
5. **`model2vec` is a base dependency in `pyproject.toml` but absent from the default venv**,
   so every skill degrades to lexical/FTS5 until the venv is re-synced. Both SPECs now state
   the measured 29,528×256 F32 footprint (`30,236,760 B`, ~29 MB) and mark `encyclopedia`
   NFR-9 and `volition` NFR-7 not met.

**Resolved during this work:**

6. **General Encyclopedia search now works with zero keys** (`742570d`). `local_corpus` is
   now on both `routing.general_search` and `routing.library_docs` (plus fusion weights).
   With an indexed corpus and zero keys, both `"kubernetes auth middleware"` (`library_docs`)
   and `"latest WAL journaling"` (`general_search`) exit `0` returning `local_corpus` hits;
   an empty corpus with zero keys still exits `78`.
7. **`--replacement` destructive diff fixed & AST-backed** (`e6ddb95`, `0d11369`). Now sets
   the symbol's docstring via `ast.parse` → `node.body[0]` with absolute hunk line numbers;
   verified by a stdlib unified-diff applier in `volition/tests/test_code_edit_diff.py` and
   confirmed on foreign single- and multi-line signatures (`D6`, `D7`).
8. **`scripts/setup.py --status` aligned to per-capability gates** (`0d11369`). All four
   skills now report `✓ Ready` with zero keys, listing API keys as optional.
9. **Decisive repo-independent experiment completed** (above, §3–§4). §8.5 is closed.

---

## 6. Reproducing

The harness ships in `docs/benchmark/` — the arm-A contract, the judge prompts, the
task manifest, the fixtures and the aggregation logic all travel with it.

```bash
bash docs/benchmark/setup.sh             # seeded state, per-task arm-A copies
bash docs/benchmark/run_arm_b.sh          # arm B: 25 CLI invocations, ~5 s total
python3 docs/benchmark/assemble_arm_b.py  # builds the arm-B answer artifacts
python3 docs/benchmark/aggregate.py       # blind-judge verdicts + objective rubric hits
```

See `docs/benchmark/README.md` for the harness layout and `docs/benchmark/method.md`
for the arm-A contract and the judge prompts verbatim.
