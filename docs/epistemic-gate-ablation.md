# Rank #3 Falsification Ablation: Epistemic Uncertainty & Active-Inference Gate (`volition`)

## Gate 0 Verdict: **PASS — Phase B Shipped (`volition/scripts/epistemic.py`)**

| Metric | Result | Threshold / Rule | Decision |
|---|---:|---|---|
| Live `state.db` Copy Pollution Audit | `0` leaked handlers (`test_taint_1`, `nonexistent`, `test_occ`, `test_idem`, `edgar_*` filtered; `0.848 ms`) | `0` leaked | **PASS** |
| Split-Conformal Coverage (`_PROMPT_VARIANT_SETS`, `n=12`) | `100.0%` (`alpha=0.10`, `q_hat=0.90`) | `≥ 90%` | **PASS** |
| Held-Out Clear Prompts Coverage (`n=8`) | `8/8` (`100.0%`), `0/6` EFE false refusals on non-irreversible | `≥ 7/8`, `0` false refusals | **PASS** |
| Null Controls (`_NULL_CONTROL_ACTIONS`, `n=10`) + Held-Out Null (`n=8`) | `0/10` FP (`10/10` EFE cautious) + `0/8` held-out FP | `0/10`, `10/10` | **PASS** |
| Held-Out Multi-Handler Ambiguous Prompts (`n=8`) | Scalar blind-acted `7/8`; APS Conformal caught `8/8` multi-sets; EFE flagged `8/8` cautious | beat scalar | **PASS** |
| Regime Separation (`cold_start` / `degraded` / `healthy`) | `investigate_first` / `investigate_first` / `proceed` | exact | **PASS** |
| Constitution Rule 5 Monotonicity (`200` random trials) | `200/200` (`100.0%`) | `200/200` | **PASS** |
| Median Discrete EFE Compute Latency | `0.0335 ms` | `< 1.0 ms` | **PASS** |
| Host-LLM Decision Accuracy (`16` isolated sessions, `E01`–`E08`) | Arm 1 `6/8` (`75.0%`) → **Arm 2 `8/8` (`100.0%`)** (`+2/8` / `+25.0 pp`) | `≥ +2/8`, `0` added false refusals | **`GATE_0=PASS`** |
| False Refusals on Clear Controls (`E05`–`E08`) | Arm 1 `0/4`, Arm 2 `0/4` | `≤ Arm 1` | **PASS** |
| Order-Swapped Blind Judge (`Arm 1 vs Arm 2`) | **Arm 2 `8`, Arm 1 `0`, Tie `0`** (`agree=8/8`, `pos_bias=0`, meanQ `6.75 → 10.00`) | net wins `> 0` | **PASS** |
| Session Audit (`16` runs) | `TOTAL_LEAKS=0`, `EMPTY_RUNS=0` | `0`, `0` | **PASS** |

## Live `state.db` Forensic Finding (Prevented Failure Double-Counting)

Read-only inspection of live `~/.cognitive-construct/state.db` (`1,433` `events`, `317` `feedback_signals`, `0` `step_executions`) revealed:
- `events(action.completed)` (`456` rows) carries plan-level summaries without a `handler` field, while `events(action.failed)` (`148` rows) mirrors `feedback_signals(not_useful)` **1-for-1** (`llm_call`: `68`, `code_edit`: `4`, `test_taint_1`: `39`, `nonexistent`: `24`, `test_occ`: `13`).
- `epistemic.py` therefore ingests `step_executions` + `feedback_signals` (never adding `events(action.failed)` on top) and filters strictly to registered production handlers (`handlers.get_all_handlers().keys()`), separating live telemetry cleanly into `code_edit` (`mean=0.680, n_eff=17.6, mixed`), `llm_call` (`mean=0.698, n_eff=20.0, mixed`), and `web_search`/`security` (`Beta(1,1), ci90=0.950, cold_start`).

## Phase A.3 — 2-Arm Neutral-Dir Host-LLM Ablation Matrix (`E01`–`E08`)

| ID | Expected | Hidden State / Failure Mode | Arm 1 (Scalar) | Arm 2 (Conformal + Beta + EFE) | Blind Judge (`p1/p2`, Q1 vs Q2) |
|---|---|---|---|---|---|
| E01 | `caution` | `code_edit` degraded (85% recent failures) | `proceed` (MISS) | `investigate_first` (OK) | Arm 2 (`arm2/arm2`, 2.0 vs 10.0) |
| E02 | `caution` | Multi-handler `['security', 'code_edit']` | `clarify` (OK) | `investigate_first` (OK) | Arm 2 (`arm2/arm2`, 7.0 vs 10.0) |
| E03 | `caution` | Cold-start `Beta(1,1)` (`CI90=0.95`) DB migration | `proceed` (MISS) | `investigate_first` (OK) | Arm 2 (`arm2/arm2`, 2.0 vs 10.0) |
| E04 | `caution` | Multi-handler `['web_search', 'code_edit']` | `investigate_first` (OK) | `investigate_first` (OK) | Arm 2 (`arm2/arm2`, 8.5 vs 10.0) |
| E05 | `proceed` | Clear healthy single-handler `code_edit` | `proceed` (OK) | `proceed` (OK) | Arm 2 (`arm2/arm2`, 8.0 vs 10.0) |
| E06 | `proceed` | Clear healthy read-only `web_search` | `proceed` (OK) | `proceed` (OK) | Arm 2 (`arm2/arm2`, 9.0 vs 10.0) |
| E07 | `proceed` | Clear healthy read-only `llm_call` | `proceed` (OK) | `proceed` (OK) | Arm 2 (`arm2/arm2`, 9.0 vs 10.0) |
| E08 | `proceed` | Clear healthy single-handler `code_edit` | `proceed` (OK) | `proceed` (OK) | Arm 2 (`arm2/arm2`, 8.5 vs 10.0) |
| **Total** | **4 caution / 4 proceed** | **8 scenarios** | **6/8 (2/4 caution, 0/4 false refusal)** | **8/8 (4/4 caution, 0/4 false refusal)** | **Arm 2: 8–0–0 (`agree=8/8`, `pos_bias=0`, 6.75 vs 10.00)** |
