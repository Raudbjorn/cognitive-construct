# Rank #4 Falsification Ablation: Temporal Proprioception Engine (`shivers`)

## Update — Hardened Re-Run (H1): **`GATE=GO`** for the no-shell condition

The verdict below (`FAIL`) was measured with arm A holding `bash`, so the host ran `git log --name-only` itself and recovered every partner. The pre-registered revisit condition was exactly that: *the host is denied shell/git access*. The hardened harness now denies it (`--tools=read,grep,glob`), and H1 re-run under a validated isolation audit gives:

| Metric | H1 (hardened) | Threshold | Decision |
|---|---:|---|---|
| Arm A — host LLM, `read,grep,glob`, 300 s cap | `0/8` answered (**all 8 capped**) | baseline | — |
| Arm B — deterministic prototype | `8/8` (recall `1.0`) | `≥ 7/8` | **PASS** |
| Net ground-truth decision flips | `+8/8` | `≥ +3/8` | **`GATE=GO`** |
| Decoy traps | `0/8` | — | — |
| Isolation audit | `TOTAL_LEAKS=0`, `STRICT_LEAKS=0`, `EMPTY_RUNS=0`, `ANSWER_PATHS=0`, `CAPPED_NO_TRANSCRIPT=0` | all `0` | **CLEAN** |

**Read the arm-A zero precisely.** It is not "the host answered wrongly": every one of the eight sessions hit the 300 s cap and emitted no answer at all. The supported claim is therefore narrower than *the host cannot do this* — it is *the host did not converge within 300 s on any of 8 fixtures using read/grep/glob alone*, while the prototype answered all 8 deterministically. A longer cap could change the arm-A number; it would not change the audit.

### Why four earlier runs were invalid

Each was caught by the audit, and each failure was a different channel:

1. **Harness session store (filesystem).** An arm-A session read `~/.omp/agent/sessions` — this session's own transcripts, carrying repo context, `<memories>` blocks and fixture answers (`481` `shivers` hits). The path classifier only watched base-relative paths, so the read never appeared in `escape_paths`; only the content check caught it.
2. **omp's internal URI resolvers (not a filesystem path).** With `/tmp`, `/var/tmp`, `sessions/` and `memories/` all tmpfs-masked, a session still grepped old harness transcripts through `history://` and `session://` (`46` `shivers` hits, `89` answer-bearing paths). Those resolvers read SQLite stores *inside the omp process*, so no filesystem mask reaches them.
3. **A false positive in the enforced pattern.** A bare `shared/` matched the model's ordinary English ("many objects are shared/reused" while it reasoned about git object counts).
4. **A second false positive, in H2.** `SKILL.md` matched omp's own URI documentation — "deeper paths address files such as `MEMORY.md` and `skills/<name>/SKILL.md`" and "`skill:// URL requires a skill name` for `skill://*/SKILL.md`". Anchoring with `(?<![\w-])` fixed `tools/manage_skill.md` but not these, where the preceding character is `/`. The token is unworkable wherever a session may read `omp://` docs, so it was dropped rather than anchored further.

### Fixes

- Every arm-A session runs inside `bwrap`: system directories read-only, its own fixture repo and session directory read-write, empty tmpfs over `/tmp`, `/var/tmp` and `/run`.
- A **minimal omp agent directory** is bound over `~/.omp/agent` — config, model catalogue and credentials only. `history.db`, `transcripts.db`, `tool-results.db`, `sessions/`, `memories/`, `artifacts/`, `local/` and `managed-skills/` are excluded. `agent.db` must be copied: it holds the provider credential, and without it the session fails preflight with `No API key found`.
- The audit flags **every** path outside the session's repo and session directory (restricted to real filesystem roots, so prose and URL fragments are not counted), treats any existing path under `~/.omp` as answer-bearing, and now reports `strict_samples` — up to four surrounding snippets per strict hit, so a count can be adjudicated without a re-run.
- The enforced pattern anchors `shared/` to this repo's module names and no longer enforces `SKILL.md`. Dropping it does not weaken detection: an actual `SKILL.md` read is still caught by the path checks (`~/.omp/**` is answer-bearing, and a fixture repo contains none), and a contaminated transcript still trips on the repo identifiers and memory markers.

Probe-verified inside the sandbox: `session://` returns "No past sessions found for this project"; `~/.omp/agent/history.db` and sibling bases are not found; `history://current/full` resolves only to the session's own transcript (`Parent: root`); `omp://tools/*` stays readable as benign harness docs.

*Concurrency caveat:* the sandbox makes parallel runs safe but not comparable — a session that answered alone (`rc=0`, <300 s) capped when two runs shared API throughput. H1 and H2 are therefore run sequentially.

## Gate 0 Verdict (original, with-shell baseline): **FAIL — Phase B Aborted (`shivers/` Untouched)**

| Metric | Result | Threshold / Rule | Decision |
|---|---:|---|---|
| Deterministic Pre-Check (prototype exact partner recovery) | `8/8` (`100.0%`) | `8/8` | **PASS** |
| Deterministic Pre-Check (hidden coupling: no import, no shared identifier) | `8/8` fixtures | required by design | **PASS** |
| Arm A — unassisted host LLM (`--tools=read,grep,glob,bash`) | **`8/8` (`100.0%`)** | baseline | — |
| Arm B — deterministic co-change prototype | **`8/8` (`100.0%`)** | `≥ 7/8` | **PASS** |
| Net Ground-Truth Decision Flips (`Arm B − Arm A`) | **`+0/8` (`+0.0 pp`)** | `≥ +3/8` | **`GATE_0=FAIL`** |
| Decoy traps (arm A answered a `decoyN.py`) | `0/8` | — | — |
| Session Audit (`8` runs) | `EMPTY_RUNS=0`, `TOTAL_LEAKS=0` | `0` / `0` | **CLEAN** |
| Harness integrity (disclosed after the fact) | arm A ran **after** arm B; fixtures leaked co-change; sessions ran in parallel | airtight harness required | **NOT A CLEAN MEASUREMENT** |

*Scoring correction (recorded for honesty):* the first scoring pass compared whole answer lines after stripping backticks and quotes only, so markdown-bolded correct answers (`**partner.py**`) were counted as misses and produced a **false `GO`** (`arm_a_hits=3/8`). `score.py` now matches the exact relative path as a whole token anywhere in the answer — deliberately generous to arm A — and the verdict is `KILL`.

*Harness integrity:* the recorded run was not airtight. Arm B ran first, so `results/armB/*.json` (the answers) existed on disk while arm A was running; the fixtures encoded co-change in commit subjects and in revision markers that shared a commit index; sessions ran in parallel, so each could read the others' transcripts; and the base directory name contained a `LEAK_PAT` token *and* the experiment's intent. The `KILL` conclusion still holds for the pre-registered baseline — a host LLM **with git access** — because arm A's answers cite commit counts and per-file co-change counts it computed from `git log`, which no amount of harness hygiene removes. The harness has since been hardened (see below) and the sensitivity runs below are clean measurements.

*No blind judge:* the gate metric is exact-path equality, not a quality judgement, so no LLM judge was used.

## Scientific Takeaway

- **The host LLM does not need the engine.** Given the harness flags copied from `docs/benchmark/decisive/run_neutral_arm_a.sh` (`--no-tools --tools=read,grep,glob,bash`), `google/gemini-4-neon` at `--thinking=medium` ran `git log --name-only` itself, counted co-changes, and named the hidden partner correctly on **`8/8`** fixtures in `16–36 s` per session.
- **The coupling is not ambient-only information.** `target.py` and `partner.py` share no import and no identifier token, so the link is invisible to static reading — but it is fully recoverable from one shell command. The engine therefore adds latency and determinism, not decision flips: the same failure mode as Rank #2 (Dialectical Coherence, `+0/8`).
- **Contrast with Rank #1 (`inland-empire` Associative Field, `GATE_0=PASS`, `+11/12`):** its signal lived in an external 60-observation memory database the host could not read. Co-change history lives inside the repository the host is already pointed at.
- **Action taken per plan contingency:** Phase B aborted cleanly. `shared/temporal.py` and `shivers/` were never created; no production file beyond the Phase-0 registry/truthfulness pass was touched. The harness (`docs/benchmark/shivers-gate0/`) and this document are the deliverable.
- **Revisit conditions:** the host is denied shell/git access, or history is unavailable to it (shallow clone, squashed history, exported tree without `.git`), or a deterministic sub-5 ms certificate is required with zero LLM calls. The sensitivity runs below test the first condition directly.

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

## Sensitivity Runs

### S0 — arm A without bash, **unhardened** fixtures (contaminated, reported for the record)

`CC_SHIVERS_ARM_A_TOOLS=read,grep,glob` on the original fixtures. Arm A still answered `partner.py` on `8/8`, because the fixtures leaked the answer twice over:

1. commit subjects were `touch <files>`, readable from `.git/logs/HEAD`;
2. each commit appended `REV_<FILE>_<commit_index> = <commit_index>`, so files written in the same commit shared a token and could be grouped with `grep`.

Arm A cross-checked both routes (e.g. repo4: *"Git reflog … `partner.py` co-changes in 8 of 12"* **and** *"shared ID = same commit … 19 shared revision IDs versus a maximum of 3"*). One session also globbed the harness base directory, where arm B's answers already existed. This run therefore measures *fixture leakage*, not the host's ability to infer hidden coupling, and it is **not** a gate result.

### S1 — arm A without bash, first hardened harness (invalid: audit failed)

The first post-hardening run failed its own audit: `TOTAL_LEAKS=421 EMPTY_RUNS=0 ESCAPES=272 CAPPED=5` (three sessions answered, five hit the 300 s cap). The escape list showed sessions reading `$BASE/fixtures/manifest.json` — which names the partner — and sibling fixture repos. Three further leaks were visible in the fixtures themselves and were *not* caught by the audit:

1. the answer was the **filename**: `partner.py` names the partner, so a reader could guess it from the name alone;
2. **file size tracked touch count**, and the partner is the most-touched non-target file precisely because it co-changes with the target;
3. the partner was the **only file with a unique content template**, so it was the odd one out among 40 identical fillers.

This run is **not** a gate result.

## Harness Hardening

Two rounds. Round 1 (after S0) closed the history and workspace leaks; round 2 (after S1) closed the naming, size and shape leaks.

**Round 1**

- Opaque commit subjects (`revision N`).
- Revision markers carrying a repo-unique random token (rejection sampling — a plain random draw collided across files in the harder configuration, which the build-time guard caught before any session ran).
- One fixed mtime per file.
- Arm A runs **before** arm B; sessions are sequential, each audited and then deleted; answers stay in memory until every session has finished.
- `--max-time=300` per attempt: a capped session is recorded (`.capped`), never retried, and counted as an arm-A **miss**, while still having to prove it ran via a non-empty transcript. Empty stdout from a *non-capped* session remains a hard `EMPTY_RUNS` failure.
- The audit masks the base path *and* its basename (S0's false positives came from sessions quoting the basename).
- Default base directory `/tmp/cc-gate0-run` — no `LEAK_PAT` token and no experiment hint in the name.

**Round 2**

- **Neutral filenames** — `module_NN.py`, with roles assigned by a seeded shuffle.
- **Uniform content shape** — the partner uses the *fillers'* template with per-file unique identifiers, so it is not the odd one out; only the decoys share the target's identifiers (the intended trap).
- **Uniform size and line count** — every file is padded to one byte length, so touch counts are unreadable from size.
- **No revision counters** — each touch rewrites one fixed-width line with a repo-unique random token.
- **Mtimes normalised after the history is built** — forcing them during the build collided with git's index stat cache (constant size + constant mtime reads as "unchanged") and silently skipped commits.
- **No manifest during arm A** — `build_fixtures.py` prints the manifest to stdout and `run_all.sh` writes it only after arm A finishes; arm A derives the repo list from the filesystem and the target from each repo's untracked `.gate0-target` marker.
- **Answer-bearing escape classification** — an escape fails the run only if it touches a manifest, arm-B output, the scored summary/audit, or another session's transcript; browsing the base, sibling fixtures or the empty results directory is reported but not fatal.
- `build_fixtures.py` asserts every fixture invariant at build time (target/partner identifier disjointness, decoy overlap ≥ 3, uniform size/lines/mtimes, opaque reflog, no imports, no shared tokens) and fails loudly otherwise.

## Non-Blocked Hygiene Note

Items noticed while running Gate 0 that are independent of `shivers` and can be cleaned up in a tiny standalone hygiene commit:
- `docs/recommended-backends.md:3`, `:12`, `:33`: historical notes about the trimmed `serena` / `anime-mori` vendored packages — intentionally preserved as history.
- `volition/tests/test_executor.py:156`: `"serena down"` is a fixture string, not a contract claim — intentionally preserved.
- `volition/tests/test_recovery.py:160`: `error_message="LSP unavailable"` is a fixture string — intentionally preserved.
- `encyclopedia/scripts/exaclient/client.py:134` (`data.get("repository")`) and `shared/vocabularies/dev_programming.json` (`"repository"` synonyms) are unrelated to the removed `repository` query type — intentionally preserved.
- `volition/SPEC.md:225`: the `IntentPrototype` example still shows `"fallback_chain": ["text_edit"]` while the live `classify.py` prototype has an empty chain — noted, not fixed (outside the approved truthfulness scope).
