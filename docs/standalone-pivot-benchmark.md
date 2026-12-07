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

## 2. Results

| Metric | Arm A (host) | Arm B (local core) |
|---|---|---|
| Blind-judge wins | **18** / 20 | 1 (IE4) + 1 tie (R3) |
| Mean judge quality (0–10) | **7.45** | 7.30 |
| `must_contain` fully satisfied | 19 / 20 | **20 / 20** |
| `anti_contains` violations | 1 | **0** |
| Total wall time, 20 tasks | 593 s | **3.5 s** |
| LLM required | yes | **no** |
| Output form | prose report | machine-parseable JSON |

- **Judge agreement across the order-swapped passes: 19/20.** Position bias: **0** cases
  (no task favoured `candidate_1` or `candidate_2` in both passes).
- The one judge dissent (R3) was a tie; the one arm-B win (IE4) was a **rubric artifact** —
  arm A deleted the memory and confirmed it was gone, but never used the literal word
  "forget", which the `must_contain` list demanded.
- On the **objective, non-LLM** metric (string-level rubric satisfaction) the arms are
  **tied-to-B**: B satisfies 20/20 required facts with 0 violations, A 19/20 with 1.
  Arm A's wins come from **presentation** (prose vs. a raw JSON dump), not capability.

---

## 3. What this actually measured — read carefully

Arm A was given the repository. The setup stubbed only the four **CLI entrypoints**
(`volition.py`, `rhetoric.py`, `encyclopedia.py`, `inland_empire.py`); the library modules
underneath stayed importable, and the agents used them:

- R5 ran `PYTHONPATH=… python3 -m toulmin.cli demo`
- R7 ran `python3 -m toulmin.cli plan …`
- R1–R4 called `toulmin.validate.validate(...)`
- IE1/IE2/IE3/IE5 used `MemoryClient.search_entities` / `create_entities`
- V5 ran `python3 -m cross_llm_mcp call …`
- V1/V7 imported `classify_intent` / `self_model` and re-ran them

So the comparison is **"host LLM driving the repo's library" vs. "the repo's CLI wrapper"** —
not "host LLM with no repo" vs. "local core". Two consequences:

1. **What is falsified:** the *CLI/wrapper layer* adds nothing a host cannot do better.
   Every task the CLI answered, a host with the same library answered as well or better,
   ~170× slower but more readable. The value, if any, sits in the **library**, not the CLI.
2. **What is *not* falsified:** that the library is unnecessary. Arm A had the library.
   Testing that needs tasks that do not depend on the repo's internals, which the
   repo-derived task set by construction cannot provide.

---

## 4. Verdict on the standalone pivot

The falsification condition from the research artifact — *"if the host matches or beats the
local core on output quality, the repo's value collapses to a nicer CLI wrapper"* — **is met,
but only for the CLI layer.**

What survives for the standalone pivot is **not capability**. It is:

| Property | Measured | Why it matters |
|---|---|---|
| Determinism | identical output every run, no model in the loop | replayable audits, testable logic |
| Offline independence | 3.5 s for 20 tasks with no LLM and no keys | the product works where a harness does not |
| Speed | ~0.18 s/task vs ~29.6 s/task | 168× on this task set |
| Machine-parseable output | JSON contracts | composable; prose is not |

**Recommendation:** stop building the standalone pivot as a *CLI/runtime* and re-scope it as
a **library product** — a well-documented, deterministic, offline-capable Python library
plus a thin CLI — and sell determinism, offline independence and speed, not capability.

---

## 5. What is still blocking

**Blocking the pivot (fix before claiming it):**

1. **A general Encyclopedia search is still key-gated.** With the local corpus populated
   and zero keys, `encyclopedia.py search "kubernetes auth middleware"` exits **1** with
   `"No search providers configured. Set at least one of: EXA_API_KEY, PERPLEXITY_API_KEY"`.
   `SOURCE_ROUTING.general_search` is still `["exa","perplexity"]`, so the corpus is only
   consulted for a `repo:` hint (`code_context` / `repository`) or when
   `--sources local_corpus` is passed explicitly — both of those exit 0. "Encyclopedia works
   with zero keys" therefore holds only for code-shaped queries and explicit source
   selection. Either add `local_corpus` to the `general_search` route as a fallback, or
   state the limitation honestly in `SKILL.md` / `README.md` — **now stated**, so the
   remaining question is a product decision, not a documentation gap.
2. **`rhetoric plan` has no offline path.** Its headline command shells out to an LLM
   provider; with no key it exits 1 with *"No LLM provider configured"*. Both arms failed
   R6 and R7. `validate` and `demo` are offline; `plan` is not. A deterministic local
   decomposition heuristic, or an explicit re-scope of `plan` behind an adapter, is required
   before rhetoric can claim standalone operation.
3. **The error contract is not uniform across skills.** `volition query llm` prints JSON to
   **stdout** with exit 78; `rhetoric validate` prints pydantic text to **stderr** with
   exit 1; `rhetoric plan` prints text to stderr (JSON only with `--json`). One documented
   JSON contract per skill is needed for programmatic consumers.
4. **`rhetoric/scripts/toulmin/cli.py` is not runnable as a script** — `python3
   rhetoric/scripts/toulmin/cli.py` fails with `ModuleNotFoundError: No module named
   'toulmin'`; it only works as `python3 -m toulmin.cli` with `PYTHONPATH` set, or through
   `rhetoric.py`. The documented entrypoint must work.
5. **Degradation reporting is inconsistent.** `surface` reports `partial: true` plus
   `degraded_reasons: ["model2vec_unavailable"]`; `consult` returns `"partial": false` while
   printing the same degradation warning to stderr.
6. **`model2vec` is a base dependency but absent from the venv** (`ModuleNotFoundError:
   No module named 'model2vec'`), so every skill silently degrades to lexical ranking and
   FTS5 in a default checkout. Re-sync the environment — the package is declared, the
   install is not. The SPECs also still claimed a ~8MB model against the real
   `minishlab/potion-base-8M` F32 static model (29,528×256 = 30,236,760 B, ~29MB), which
   breaks the `encyclopedia` NFR-9 (≤25MB) and `volition` NFR-7 (≤16MB) resident-memory
   budgets. **Both SPECs now state the measured size and mark the NFRs not met.**

**Blocking the decision (still unmeasured):**

7. **Whether the library itself is needed.** The decisive experiment is a host LLM on
   tasks that do not depend on this repo's internals, judged blind against the library.
   That is the remaining falsification and it has not been run.

**Found and fixed during this benchmark:**

8. **`--replacement` produced a destructive diff.** The preview replaced the located
   symbol's *entire body* with the replacement text and numbered its hunk relative to that
   slice, yielding `@@ -1,799 +1 @@` — 800 deleted lines and one unquoted string. Applying
   it would have destroyed the class. `--replacement` now sets the symbol's **docstring**,
   and the diff is taken over the whole file so the header carries absolute line numbers
   with context. The docstring span now comes from the AST (`ast.parse` → the node's
   `body[0]`) rather than from line scanning. Covered by
   `volition/tests/test_code_edit_diff.py`, including a stdlib unified-diff applier that
   asserts the patch **applies** and the patched file still parses — the reason the bug
   survived was that nothing tested applyability.
9. **`scripts/setup.py --status` demanded keys for skills that work offline.** It carries a
   parallel gate (`min_required=1` plus `required_groups=["llm"]` / `["search"]`) that was
   never re-scoped, so with zero keys it reported Encyclopedia, Rhetoric and Volition as
   *"○ Setup needed"* even though all three now work keyless. The gate now derives from the
   same `SKILL_PROVIDER_VARS` registry the runtime uses, reports the API keys as
   **optional**, and the README Quick Start no longer leads with "configure API keys".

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
