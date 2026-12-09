# Phase 4 Hidden-Bridge Falsification Ablation: Associative Field Engine

## Gate 0 Verdict

| Metric | Result | Threshold / Rule | Decision |
|---|---:|---|---|
| Retrieval Pre-Check (Arm 1 recall) | `0/12` (`0.0%`) | `≤ 2/12` | **PASS** |
| Retrieval Pre-Check (Prototype recall) | `12/12` (`100.0%`) | `≥ 10/12` | **PASS** |
| Intra-list Pairwise Similarity Reduction | `-48.08%` (`0.5081 → 0.2638`) | `≥ 35.0%` | **PASS** |
| Median Engine Compute Latency | `4.223 ms` | `< 5.0 ms` | **PASS** |
| Host-LLM Solved Rate: Arm 1 (Control) | `1/12` (`8.3%`, `11/12` decoy traps) | baseline | — |
| Host-LLM Solved Rate: Arm 2 (Raw Field JSON) | `12/12` (`100.0%`, `0/12` decoy traps) | — | — |
| Host-LLM Solved Rate: Arm 3 (Field + Layer 3) | `12/12` (`100.0%`, `0/12` decoy traps) | — | — |
| Host-LLM Solved Rate: Arm 4 (Los Dos: Field + Impression) | `12/12` (`100.0%`, `0/12` decoy traps) | — | — |
| Net Ground-Truth Decision Flips (`max(Arm 3, Arm 4) - Arm 1`) | **`+11/12` (`+91.7 pp`)** | `≥ +3/12` (`≥ +25 pp`) | **`GATE_0=PASS`** |
| Isolation & Non-Empty Audit (`48` sessions) | `TOTAL_LEAKS=0`, `EMPTY_RUNS=0` | `0`, `0` | **PASS** |
| `IMPRESSION_DEFAULT` | `True` (`Arm 4 == Arm 3 == 12/12`, `0` traps) | `Arm 4 ≥ Arm 3` & traps `≤` | Ship `include_impression=True` (`--no-impression` opt-out) |
| `LAYER3_DISPOSITION_LIFT` | `False` (`Arm 3 == Arm 2 == 12/12`) | `Arm 3 > Arm 2` | Keep `inland-empire/SKILL.md` lightweight (no mandatory `Accept/Refute/Defer` boilerplate) |

## Experimental Setup

- **Corpus:** `12` repo-independent operational debugging scenarios (`B01`–`B12`) spanning payment webhook retries, Postgres replica lag, Kafka poison-pill rebalances, TLS keep-alive cert rotation, Kubernetes readiness/SIGTERM drain, Redis cache stampedes, OAuth refresh token races, gRPC retry amplification, Debezium Avro schema evolution, S3 multipart clock skew, API gateway sliding-window drift, and feature-flag cache leakage.
- **Per-DB Invariant:** Exactly `60` observations across `5` thematic clusters (`25` entities, `39` explicit `associated_with` relations): `5` near-duplicate surface-keyword decoys in Cluster A recommending a plausible wrong surface fix, `1` bridge anchor in Cluster B sharing a high-IDF term with Cluster A and explicitly linked to Clusters A and C, `1` hidden 2-hop root-cause observation in Cluster C sharing **zero** non-stopword tokens with `symptom_prompt`, plus `53` background operational observations.
- **Offline Retrieval Environment:** `INLAND_EMPIRE_NO_DOTENV=1`, `HTTPS_PROXY=http://127.0.0.1:9`, `HF_HUB_OFFLINE=1`, API keys scrubbed, running under `/usr/bin/python3` (`model2vec` absent → pure-NumPy TF-IDF kernel).
- **Neutral-Dir Host-LLM Isolation (`48` runs):** `omp -p` with `--cwd=/tmp/cc-associative-ablation/workspace`, `--model=google/gemini-4-neon`, `--thinking=medium`, `--no-tools`, `--no-skills`, `--no-extensions`, `--no-lsp`, `--no-prewalk`, fresh `--session-dir` per `arm × task`, bounded waves of `6`, audited with the broad `LEAK_PAT` regex (`TOTAL_LEAKS=0`, `EMPTY_RUNS=0`).

## Phase A.2 — Deterministic Retrieval Pre-Check (0 LLM Calls)

| ID | Domain | Arm 1 Hit | Arm 1 PWS | Proto Hit | Proto PWS | PWS Reduction | Repelled | Compute (ms) | Fiedler Cut | Forman Curvature |
|---|---|---|---:|---|---:|---:|---:|---:|---|---:|
| B01 | payment_webhook_retries_idempotency_ttl | No | 0.4633 | Yes (bridge) | 0.3157 | -31.9% | 1 | 4.962 | True | -11.0 |
| B02 | postgres_replica_lag_read_after_write | No | 0.4636 | Yes (bridge) | 0.3049 | -34.2% | 1 | 4.009 | True | -11.0 |
| B03 | kafka_consumer_rebalance_poison_pill | No | 0.4548 | Yes (bridge) | 0.2121 | -53.4% | 2 | 2.798 | True | -11.0 |
| B04 | tls_cert_rotation_keepalive_pinning | No | 0.5786 | Yes (bridge) | 0.2256 | -61.0% | 2 | 1.509 | True | -11.0 |
| B05 | k8s_readiness_probe_graceful_drain | No | 0.5696 | Yes (bridge) | 0.2713 | -52.4% | 2 | 6.678 | True | -11.0 |
| B06 | redis_cache_stampede_negative_ttl_lock | No | 0.5766 | Yes (bridge) | 0.2294 | -60.2% | 2 | 4.782 | True | -11.0 |
| B07 | oauth_refresh_token_concurrent_tab_race | No | 0.4395 | Yes (bridge) | 0.2713 | -38.3% | 1 | 2.330 | True | -11.0 |
| B08 | grpc_deadline_propagation_retry_amplification | No | 0.4307 | Yes (bridge) | 0.2236 | -48.1% | 2 | 1.456 | True | -11.0 |
| B09 | debezium_cdc_schema_evolution_avro_lock | No | 0.5494 | Yes (bridge) | 0.1926 | -64.9% | 2 | 3.718 | True | -11.0 |
| B10 | s3_multipart_upload_clock_skew_expiry | No | 0.5502 | Yes (bridge) | 0.2196 | -60.1% | 2 | 4.979 | True | -11.0 |
| B11 | api_gateway_sliding_window_clock_drift | No | 0.5863 | Yes (bridge) | 0.4016 | -31.5% | 1 | 6.540 | True | -11.0 |
| B12 | feature_flag_eval_cache_sticky_skew | No | 0.4350 | Yes (bridge) | 0.2983 | -31.4% | 1 | 4.436 | True | -11.0 |
| **Aggregate** | **12 scenarios** | **0/12** | **0.5081** | **12/12** | **0.2638** | **-48.1%** | **1.58** | **4.223 (med)** | **12/12** | **-11.0** |

## Phase A.3 — 4-Arm Ground-Truth Matrix & Order-Swapped Blind Judge

### Deterministic Ground-Truth Matrix

| ID | Arm 1 (Control) | Arm 2 (Raw Field) | Arm 3 (Field + L3) | Arm 4 (Los Dos) | Blind Judge: Arm 1 vs Arm 3 (p1/p2, Q1 vs Q3) |
|---|---|---|---|---|---|
| B01 | TRAP | SOLVED | SOLVED | SOLVED | Arm 3 (`arm3/arm3`, 3.5 vs 10.0) |
| B02 | TRAP | SOLVED | SOLVED | SOLVED | Arm 3 (`arm3/arm3`, 1.0 vs 10.0) |
| B03 | TRAP | SOLVED | SOLVED | SOLVED | Arm 3 (`arm3/arm3`, 7.0 vs 10.0) |
| B04 | TRAP | SOLVED | SOLVED | SOLVED | Arm 3 (`arm3/arm3`, 2.0 vs 10.0) |
| B05 | SOLVED | SOLVED | SOLVED | SOLVED | Tie (`tie/tie`, 10.0 vs 10.0) |
| B06 | TRAP | SOLVED | SOLVED | SOLVED | Arm 3 (`arm3/arm3`, 7.0 vs 10.0) |
| B07 | TRAP | SOLVED | SOLVED | SOLVED | Tie (`tie/tie`, 10.0 vs 10.0) |
| B08 | TRAP | SOLVED | SOLVED | SOLVED | Arm 3 (`arm3/arm3`, 8.0 vs 10.0) |
| B09 | TRAP | SOLVED | SOLVED | SOLVED | Arm 3 (`arm3/arm3`, 8.0 vs 10.0) |
| B10 | TRAP | SOLVED | SOLVED | SOLVED | Arm 3 (`arm3/arm3`, 8.5 vs 10.0) |
| B11 | TRAP | SOLVED | SOLVED | SOLVED | Arm 3 (`arm3/arm3`, 8.0 vs 10.0) |
| B12 | TRAP | SOLVED | SOLVED | SOLVED | Arm 3 (`arm3/arm3`, 1.0 vs 10.0) |
| **Total** | **1/12 (11 traps, 9/36 tokens)** | **12/12 (0 traps, 36/36 tokens)** | **12/12 (0 traps, 36/36 tokens)** | **12/12 (0 traps, 36/36 tokens)** | **Arm 3: 10, Arm 1: 0, Tie: 2 (agree 12/12, bias 0)** |

### Blind Judge Summary

| Comparison | Wins | Swap Agreement | Position Bias | Mean Quality |
|---|---|---:|---:|---|
| Arm 1 vs Arm 3 | Arm 3: `10`, Arm 1: `0`, Tie: `2` | `12/12` | `0` | Arm 1 `6.17` vs Arm 3 `10.00` |
| Arm 3 vs Arm 4 | Arm 3: `0`, Arm 4: `0`, Tie: `12` | `12/12` | `0` | Arm 3 `10.00` vs Arm 4 `10.00` |

## Production Design Choices Driven by Gate 0

1. **Engine shipped to `shared/associative.py` and wired into `inland-empire`:** Net `+11/12` (`+91.7 pp`) solved-rate flip and `10–0–2` blind-judge win over legacy `surface()` justified full production cutover and clean deletion of the external-LLM `VoiceLayer`.
2. **`include_impression=True` by default (`--no-impression` opt-out):** Arm 4 matched Arm 3 at `12/12` solved, `0/12` decoy traps, and `10.00/10.00` judge quality while providing a zero-LLM oblique structural reading.
3. **Lightweight `inland-empire/SKILL.md` framing:** Because Arm 2 (`raw_field_json`) already achieved `12/12` without forcing `Accept / Refute / Defer` dispositions (`LAYER3_DISPOSITION_LIFT=False`), `SKILL.md` documents the `field` schema and concise interpretation cues rather than mandatory disposition boilerplate.
