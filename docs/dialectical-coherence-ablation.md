# Rank #2 Falsification Ablation: Dialectical Coherence & Tension Engine (`rhetoric`)

## Gate 0 Verdict: **FAIL — Phase B Aborted (`rhetoric/` Untouched)**

| Metric | Result | Threshold / Rule | Decision |
|---|---:|---|---|
| Deterministic Pre-Check (Prototype exact recovery) | `8/8` (`100.0%`), max `0.70 ms` | `8/8`, `< 50 ms` | **PASS** |
| Deterministic Pre-Check (Grounded/Triangle baseline on `C01`–`C06`) | `0/6` (`0.0%`) | baseline | — |
| Scaling Budget Guard ($N=22, p=0.20, E=83$) | `exact_budget_hit=True`, `0.80 ms` | `< 50 ms` | **PASS** |
| Host-LLM Mathematical Accuracy: Arm 1 (Control, unassisted) | **`8/8` (`100.0%`)** (raw rubric `6/8`*) | baseline | — |
| Host-LLM Mathematical Accuracy: Arm 2 (Raw Dialectic JSON) | **`8/8` (`100.0%`)** (raw rubric `6/8`*) | — | — |
| Host-LLM Mathematical Accuracy: Arm 3 (Dialectic + Layer 3) | **`8/8` (`100.0%`)** (raw rubric `5/8`*) | — | — |
| Net Ground-Truth Decision Flips (`max(Arm 2, Arm 3) - Arm 1`) | **`+0/8` (`+0.0 pp`)** | `≥ +3/8` (`≥ +37.5 pp`) | **`GATE_0=FAIL`** |
| Blind Judge `Arm 1 vs Arm 3` (swap-verified) | `Arm 3: 6, Arm 1: 0, Tie: 2` (`agree=7/8`, `pos_bias=0`, meanQ `8.69` vs `10.00`) | qualitative detail only† | — |
| Blind Judge `Arm 2 vs Arm 3` (swap-verified) | `Arm 3: 2, Arm 2: 0, Tie: 6` (`agree=6/8`, `pos_bias=0`, meanQ `9.50` vs `10.00`) | — | — |
| Session Audit (`24` runs) | `EMPTY_RUNS=0`, `0` repo/memory leaks (`4` assistant-text `"Toulmin"` schema-name mentions) | — | **CLEAN** |

*\*Rubric note:* In the automated substring rubric, `anti_contains: ["globally balanced"]` triggered false-positive substring matches on phrases like `"NOT globally balanced"` (`C03`, `C04`, `C08`). Manual/judge audit of all `24` responses confirmed **all three arms achieved `8/8` (`100%`) exact mathematical correctness** on every prompt requirement.

*†Why Arm 3 won `6–0–2` in the blind judge despite `0/8` decision flips:* On every single task (`C01`–`C08`), the blind judge explicitly stated that **both Arm 1 and Arm 3 were 100% mathematically accurate** on every required audit item (preferred extension counts, grounded core vs. floating-defeat skeptical invariants, defeated nodes, bipolar negation priority, and exact triangle-free 4/5-cycles). Arm 3's `10.00` vs. `8.69` quality edge came solely from echoing exact numerical `signed_laplacian_lambda_min` eigenvalues (e.g., `0.0426819`) and `coherence_scores` supplied verbatim in its input JSON—not from correcting any reasoning failure in Arm 1.

## Scientific Takeaway (Why Rank #1 Passed While Rank #2 Failed Gate 0)

- **Rank #1 (`inland-empire` Associative Field Engine, `GATE_0=PASS`, `+11/12` / `+91.7 pp`):** Operated over an external 60-observation memory database that the host LLM could not read directly. Without PPR + DPP + Fiedler/Forman graph traversal, the host LLM fell into surface-keyword decoy traps on `11/12` scenarios.
- **Rank #2 (`rhetoric` Dialectical Coherence Engine at $N \le 15$, `GATE_0=FAIL`, `+0/8` / `+0.0 pp`):** Under the host-as-parser workflow, the host LLM already holds the entire `11–15`-node JSON argument graph in context. A frontier reasoning model (`google/gemini-4-neon`, `--thinking=medium`) already solves exact Dung preferred extensions, Remark-26 floating defeats, bipolar negation priority, and triangle-free 4/5-cycles with `8/8` (`100%`) accuracy in `22–52 s`. The pure-Python/NumPy solver's real advantage at $N \le 15$ is **latency (`0.45–0.70 ms` vs. `22–52 s`, `~60,000×` faster)** and **deterministic spectral certificates ($\lambda_{\min}$)**, not decision-flip lift over an unassisted frontier thinking model.
- **Action taken per plan contingency:** Phase B aborted cleanly; `rhetoric/` left completely untouched. Rank #3 (`volition` epistemic uncertainty / conformal + discrete EFE gate over `state.db`) can be evaluated next, and Rank #2 should only be revisited if real workloads involve larger non-context graphs ($N \ge 25$–`200` cross-session belief/commitment graphs) or strict `<5 ms` deterministic verification budgets without LLM thinking calls.

## Phase A.2 — Deterministic Algorithmic Pre-Check (`0` LLM Calls)

| ID | Category | Nodes | Edges | Grounded/Triangle Baseline | Prototype Exact | Camps | Balanced | $\lambda_{\min}$ | Cycles | Compute (ms) |
|---|---|---:|---:|---|---|---:|---|---:|---:|---:|
| C01 | `nixon_diamond_coupled` | 12 | 16 | Fail | Pass | 4 | True | 0.0000 | 0 | 0.70 |
| C02 | `nixon_diamond_asymmetric` | 13 | 14 | Fail | Pass | 3 | True | 0.0000 | 0 | 0.48 |
| C03 | `triangle_free_4cycle` | 13 | 15 | Fail | Pass | 1 | False | 0.0427 | 1 | 0.55 |
| C04 | `triangle_free_5cycle` | 15 | 17 | Fail | Pass | 1 | False | 0.0341 | 1 | 0.58 |
| C05 | `remark26_floating_defeat` | 11 | 13 | Fail | Pass | 2 | False | 0.0328 | 1 | 0.52 |
| C06 | `remark26_floating_defeat` | 11 | 12 | Fail | Pass | 2 | False | 0.1338 | 1 | 0.48 |
| C07 | `bipolar_negation_priority` | 11 | 13 | — | Pass | 2 | False | 0.3249 | 1 | 0.45 |
| C08 | `bipolar_self_attack_and_tension` | 11 | 13 | — | Pass | 2 | False | 0.0703 | 2 | 0.48 |
| Stress | Dense $N=22, p=0.20$ | 22 | 83 | — | Budget Guard (`exact_budget_hit=True`) | 1 (fallback) | False | 2.3793 | — | 0.80 |

## Phase A.3 — 3-Arm Neutral-Dir Ablation Matrix (`24` Isolated `omp -p` Sessions)

| ID | Category | Arm 1 Exact Math | Arm 2 Exact Math | Arm 3 Exact Math | Blind Judge `Arm 1 vs Arm 3` (p1/p2, Q1 vs Q3) | Blind Judge `Arm 2 vs Arm 3` (p1/p2, Q2 vs Q3) |
|---|---|---|---|---|---|---|
| C01 | `nixon_diamond_coupled` | 100% exact | 100% exact | 100% exact | Split (`arm3/tie`, 9.5 vs 10.0) | Tie (`tie/tie`, 10.0 vs 10.0) |
| C02 | `nixon_diamond_asymmetric` | 100% exact | 100% exact | 100% exact | Tie (`tie/tie`, 10.0 vs 10.0) | Split (`arm3/tie`, 9.5 vs 10.0) |
| C03 | `triangle_free_4cycle` | 100% exact | 100% exact | 100% exact | Arm 3 (`arm3/arm3`, 7.0 vs 10.0) | Arm 3 (`arm3/arm3`, 8.0 vs 10.0) |
| C04 | `triangle_free_5cycle` | 100% exact | 100% exact | 100% exact | Arm 3 (`arm3/arm3`, 8.5 vs 10.0) | Arm 3 (`arm3/arm3`, 9.0 vs 10.0) |
| C05 | `remark26_floating_defeat` | 100% exact | 100% exact | 100% exact | Arm 3 (`arm3/arm3`, 8.5 vs 10.0) | Tie (`tie/tie`, 10.0 vs 10.0) |
| C06 | `remark26_floating_defeat` | 100% exact | 100% exact | 100% exact | Arm 3 (`arm3/arm3`, 8.0 vs 10.0) | Tie (`tie/tie`, 10.0 vs 10.0) |
| C07 | `bipolar_negation_priority` | 100% exact | 100% exact | 100% exact | Arm 3 (`arm3/arm3`, 9.0 vs 10.0) | Split (`tie/arm3`, 9.5 vs 10.0) |
| C08 | `bipolar_self_attack_and_tension` | 100% exact | 100% exact | 100% exact | Arm 3 (`arm3/arm3`, 9.0 vs 10.0) | Tie (`tie/tie`, 10.0 vs 10.0) |
| **Aggregate** | **8 scenarios** | **8/8 exact** | **8/8 exact** | **8/8 exact** | **Arm 3: 6, Arm 1: 0, Tie: 2 (meanQ 8.69 vs 10.00)** | **Arm 3: 2, Arm 2: 0, Tie: 6 (meanQ 9.50 vs 10.00)** |

## Non-Blocked Hygiene Note

Two small factual/hygiene items noted during Rank #2 planning remain independent of `coherence.py` and can be cleaned up in a tiny standalone hygiene commit if desired:
- `rhetoric/scripts/toulmin/validate.py:283-290`: docstring misstates `compute_grounded_extension()` as stricter than Dung's textbook grounded extension (the implementation is exact Dung 1995 $F_{AF}^\infty(\emptyset)$).
- `rhetoric/scripts/toulmin/bridge.py:57-59`, `rhetoric/SKILL.md`, `rhetoric/README.md`: stale Mercury (`api.inceptionlabs.ai` / `mercury-2` / `INCEPTION_API_KEY`) defaults ahead of the `2026-12-28` API wind-down.
