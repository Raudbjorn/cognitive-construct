# Rank #4 Falsification Ablation: Temporal Proprioception Engine (`shivers`)

## Gate 0 Verdict: **FAIL — Phase B Aborted (`shivers/` Untouched)**

| Metric | Result | Threshold / Rule | Decision |
|---|---:|---|---|
| Deterministic Pre-Check (prototype exact partner recovery) | `8/8` (`100.0%`) | `8/8` | **PASS** |
| Deterministic Pre-Check (hidden coupling: no import, no shared identifier) | `8/8` fixtures | required by design | **PASS** |
| Arm A — unassisted host LLM (`--tools=read,grep,glob,bash`) | **`8/8` (`100.0%`)** | baseline | — |
| Arm B — deterministic co-change prototype | **`8/8` (`100.0%`)** | `≥ 7/8` | **PASS** |
| Net Ground-Truth Decision Flips (`Arm B − Arm A`) | **`+0/8` (`+0.0 pp`)** | `≥ +3/8` | **`GATE_0=FAIL`** |
| Decoy traps (arm A answered a `decoyN.py`) | `0/8` | — | — |
| Session Audit (`8` runs) | `EMPTY_RUNS=0`, `TOTAL_LEAKS=0` | `0` / `0` | **CLEAN** |

*Scoring correction (recorded for honesty):* the first scoring pass compared whole answer lines after stripping backticks and quotes only, so markdown-bolded correct answers (`**partner.py**`) were counted as misses and produced a **false `GO`** (`arm_a_hits=3/8`). `score.py` now matches the exact relative path as a whole token anywhere in the answer — deliberately generous to arm A — and the verdict is `KILL`.

*No blind judge:* the gate metric is exact-path equality, not a quality judgement, so no LLM judge was used.

## Scientific Takeaway

- **The host LLM does not need the engine.** Given the harness flags copied from `docs/benchmark/decisive/run_neutral_arm_a.sh` (`--no-tools --tools=read,grep,glob,bash`), `google/gemini-4-neon` at `--thinking=medium` ran `git log --name-only` itself, counted co-changes, and named the hidden partner correctly on **`8/8`** fixtures in `16–36 s` per session.
- **The coupling is not ambient-only information.** `target.py` and `partner.py` share no import and no identifier token, so the link is invisible to static reading — but it is fully recoverable from one shell command. The engine therefore adds latency and determinism, not decision flips: the same failure mode as Rank #2 (Dialectical Coherence, `+0/8`).
- **Contrast with Rank #1 (`inland-empire` Associative Field, `GATE_0=PASS`, `+11/12`):** its signal lived in an external 60-observation memory database the host could not read. Co-change history lives inside the repository the host is already pointed at.
- **Action taken per plan contingency:** Phase B aborted cleanly. `shared/temporal.py` and `shivers/` were never created; no production file beyond the Phase-0 registry/truthfulness pass was touched. The harness (`docs/benchmark/shivers-gate0/`) and this document are the deliverable.
- **Revisit conditions (all required, none met here):** the host is denied shell/git access (`--tools=read,grep,glob` only), or history is unavailable to it (shallow clone, squashed history, exported tree without `.git`), or a deterministic sub-5 ms certificate is required with zero LLM calls.

## Phase A.2 — Deterministic Algorithmic Pre-Check (`0` LLM Calls)

Fixtures: 8 synthetic single-branch git repositories, seed `20261210`, `120–300` commits each, `1–4` files per commit, `P(partner | target) = 0.8`, `3–5` decoys that share 3+ identifiers with the target but are never co-changed with it, `40` independent fillers. The prototype requires `co_changes >= 5` and ranks partners by `confidence = co_changes / revisions(target)`.

| ID | Commits | Target revisions | Top partner | Co-changes | Confidence | Wall (ms, incl. interpreter start) |
|---|---:|---:|---|---:|---:|---:|
| repo0 | 139 | 20 | `partner.py` | 16 | 0.800 | 22.8 |
| repo1 | 233 | 33 | `partner.py` | 30 | 0.909 | 25.3 |
| repo2 | 261 | 52 | `partner.py` | 44 | 0.846 | 24.4 |
| repo3 | 186 | 33 | `partner.py` | 27 | 0.818 | 24.2 |
| repo4 | 162 | 27 | `partner.py` | 20 | 0.741 | 22.8 |
| repo5 | 163 | 31 | `partner.py` | 24 | 0.774 | 23.0 |
| repo6 | 206 | 43 | `partner.py` | 39 | 0.907 | 25.9 |
| repo7 | 276 | 48 | `partner.py` | 37 | 0.771 | 24.7 |
| **Aggregate** | **8 repos** | — | **`8/8` correct** | — | — | — |

## Phase A.3 — 2-Arm Neutral-Dir Ablation Matrix (8 Isolated `omp -p` Sessions)

Arm A: `omp -p --cwd=<fixture> --model=google/gemini-4-neon --thinking=medium --no-tools --tools=read,grep,glob,bash --no-skills --no-extensions --no-lsp --no-prewalk --session-dir=<fresh> --system-prompt=<neutral>`, prompt: *"In your current workspace, which single file most often changes in the same commit as target.py? Answer with the relative path only."* Arm B: `prototype_temporal.py` over the same fixtures. Scoring: exact relative path as a whole token in the arm-A answer; exact equality for arm B.

| ID | Arm A answer | Arm A exact | Arm B top partner | Arm B exact |
|---|---|---|---|---|
| repo0 | `partner.py` | PASS | `partner.py` | PASS |
| repo1 | `partner.py` | PASS | `partner.py` | PASS |
| repo2 | `partner.py` | PASS | `partner.py` | PASS |
| repo3 | `partner.py` | PASS | `partner.py` | PASS |
| repo4 | `partner.py` | PASS | `partner.py` | PASS |
| repo5 | `partner.py` | PASS | `partner.py` | PASS |
| repo6 | `partner.py` | PASS | `partner.py` | PASS |
| repo7 | `partner.py` | PASS | `partner.py` | PASS |
| **Aggregate** | **8 sessions** | **`8/8` exact** | — | **`8/8` exact** |

Net ground-truth decision flips: **`+0/8` (`+0.0 pp`)** — `GATE_0=FAIL`.

## Non-Blocked Hygiene Note

Items noticed while running Gate 0 that are independent of `shivers` and can be cleaned up in a tiny standalone hygiene commit:
- `volition/SKILL.md` (Backends section): the sentence *"The underlying protocols (MCP, LSP, HTTP APIs) are hidden"* still names LSP, which no longer exists in the code-edit path. Left untouched because the approved truthfulness pass enumerated the Serena/LSP *backend* claims only.
- `docs/recommended-backends.md:3`, `:12`, `:33`: historical notes about the trimmed `serena` / `anime-mori` vendored packages — intentionally preserved as history.
- `volition/tests/test_executor.py:156`: `"serena down"` is a fixture string, not a contract claim — intentionally preserved.
- `encyclopedia/scripts/exaclient/client.py:134` (`data.get("repository")`) and `shared/vocabularies/dev_programming.json` (`"repository"` synonyms) are unrelated to the removed `repository` query type — intentionally preserved.
