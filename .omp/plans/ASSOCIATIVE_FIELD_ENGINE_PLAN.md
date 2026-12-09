# Plan: Rank #1 Associative Field Engine (`inland-empire` + Phase 4 Falsification Gate)

## Context

Execute the Phase 4 hidden-bridge falsification ablation first—before modifying any production code—comparing current `inland-empire surface` against a deterministic non-transformer Associative Field Engine (Personalized PageRank + Fast Greedy MAP DPP + normalized Fiedler/Forman bridge detection) across pure structured JSON, decision-forcing Layer 3 disposition framing, and a combined structured + zero-LLM oblique-impression ("los dos") register. If the falsification gate passes (`≥ +25` percentage points / `≥ 3/12` net ground-truth decision flips over current `surface`), implement `shared/associative.py`, wire it into `inland-empire` (`MemoryClient.get_graph_snapshot`, `InlandEmpire.surface`, `InlandEmpire.stats`, `inland-empire/SKILL.md`), and remove the legacy LLM-calling `VoiceLayer` completely so `inland-empire` runs 100% offline in milliseconds with zero new dependencies. Scope stops at Rank #1 (`shared/associative.py` and `inland-empire/`); `rhetoric/` Mercury defaults and Ranks #2/#3 are untouched by this plan.

---

## Approach

Execution is strictly two-phase: **Phase A (Steps 1–3)** runs entirely in `/tmp/cc-associative-ablation` with zero edits to the git working tree; **Phase B (Steps 4–8)** runs only if Phase A's Gate 0 passes (see **Assumptions & contingencies** for exact pass/fail and Arm-selection branches).

### Phase A — Gate 0: Phase 4 Hidden-Bridge Falsification Experiment (Read-Only Repo)

#### Step 1: Build isolated 12-scenario hidden-bridge fixture corpus and standalone prototype in `/tmp/cc-associative-ablation`
- **Action:** Create `/tmp/cc-associative-ablation/` containing:
  1. `prototype_associative.py`: standalone copy of the exact PPR + Fast Greedy MAP DPP + normalized Fiedler/Forman bridge + deterministic `render_impression()` algorithm specified in Step 4 (uses only stdlib + `numpy` + read-only import of `shared.embeddings` when available, falling back to pure-NumPy TF-IDF when `model2vec` is absent).
  2. `build_scenarios.py`: generates `12` repo-independent debugging/architecture scenarios (`B01`–`B12`) in `/tmp/cc-associative-ablation/scenarios.json` and populates one fresh `memory_libsql` SQLite DB per scenario (`db/B01.db`..`db/B12.db`) via existing `inland-empire/scripts/memory_libsql/client.py:MemoryClient` (`create_entities`, `create_relations`).
- **Exact per-scenario DB invariant (zero design ambiguity):**
  - Domains (`12` distinct operational systems unrelated to `cognitive-construct`): `B01` payment webhook retries / idempotency TTL, `B02` Postgres replica lag / read-after-write session pinning, `B03` Kafka consumer rebalance / poison-pill commit offset, `B04` TLS cert rotation / keep-alive pool pinning, `B05` Kubernetes readiness probe / graceful drain race, `B06` Redis cache stampede / negative-TTL lock leak, `B07` OAuth refresh token rotation / concurrent tab race, `B08` gRPC deadline propagation / retry amplification, `B09` Debezium CDC schema evolution / Avro compatibility lock, `B10` S3 multipart upload / clock-skew signature expiry, `B11` API gateway sliding-window limiter / clock drift burst, `B12` feature-flag evaluation cache / sticky bucketing skew.
  - Each DB has exactly `60` observations across `5` thematic clusters (`A`–`E`, `12` observations each, grouped into `20`–`30` entities):
    - **5 redundant surface-keyword decoys** in Cluster A sharing high lexical overlap with the task symptom prompt and recommending a plausible **wrong** surface fix (e.g., raising a timeout).
    - **1 bridge-anchor observation** in Cluster B sharing 1 high-IDF domain term with Cluster A and linked by an explicit `Relation(relation_type="associated_with")` edge to Cluster A and to Cluster C.
    - **1 hidden 2-hop root-cause observation** in Cluster C sharing **zero non-stopword tokens** with the symptom prompt, connected to Cluster B via an explicit `associated_with` relation, naming the exact root cause and ground-truth fix.
    - **53 realistic background operational observations** across Clusters A–E (facts, patterns, runbooks) with intra-cluster `associated_with` edges so every DB exhibits genuine multi-cluster modularity.
  - Each scenario entry in `scenarios.json` defines deterministic grading fields matching `docs/benchmark/decisive/tasks.json` conventions: `id`, `symptom_prompt`, `decoy_fix_summary`, `ground_truth_must_contain` (2–3 exact mechanism/fix tokens), `decoy_anti_contains` (1–2 wrong-fix-only markers), and `hidden_bridge_node_id`.
- **Reused repo code:** `inland-empire/scripts/memory_libsql/client.py:MemoryClient`, `inland-empire/scripts/memory_libsql/types.py:{Entity, Relation}`, `inland-empire/scripts/inland_empire.py:InlandEmpire`.
- **Error handling:** `build_scenarios.py` asserts for every `B01`–`B12` that `observation_count == 60`, `hidden_bridge` has `0` non-stopword token overlap with `symptom_prompt`, and all `associated_with` edges resolve to existing entities; exit non-zero on any invariant failure.

#### Step 2: Run deterministic retrieval-only pre-check (zero LLM calls)
- **Action:** Create and run `/tmp/cc-associative-ablation/check_retrieval.py` against `db/B01.db`..`db/B12.db` with `INLAND_EMPIRE_NO_DOTENV=1`, `HTTPS_PROXY=http://127.0.0.1:9`, `HF_HUB_OFFLINE=1` (matching `docs/benchmark/decisive/run_arm_b.py` env sanitization).
- **Measurements emitted per scenario and aggregate:**
  - Arm 1 (current `InlandEmpire.surface(symptom_prompt)` top-5 associations): whether `hidden_bridge_node_id` text appears in top-5, mean intra-list pairwise similarity, and latency (ms).
  - Prototype `compute_associative_field(symptom_prompt, nodes, edges, top_k=5)`: whether `hidden_bridge_node_id` appears in `orthogonal_clusters` or `bridge_paths` targets, mean intra-list pairwise similarity reduction vs Arm 1, `repelled_redundant_count`, and `compute_ms`.
- **Hard pre-check gate (before spending LLM tokens):** Current `surface()` must retrieve the hidden bridge in top-5 on `≤ 2/12` scenarios (`≤ 20%`), while prototype `compute_associative_field()` must retrieve it on `≥ 10/12` scenarios (`≥ 80%`) with `≥ 35%` pairwise similarity reduction and median `compute_ms < 5.0 ms`. If prototype retrieval misses `< 10/12`, fix edge weighting / damping / seed specificity inside `prototype_associative.py` and re-run Step 2 until green before launching Step 3.

#### Step 3: Run 4-arm neutral-dir host-LLM falsification ablation and evaluate Gate 0
- **Action:** Create `/tmp/cc-associative-ablation/run_ablation.sh` mirroring `docs/benchmark/decisive/run_neutral_arm_a.sh` isolation flags verbatim (`--cwd=/tmp/cc-associative-ablation/workspace`, `--model=google/gemini-4-neon`, `--thinking=medium`, `--no-tools`, `--no-skills`, `--no-extensions`, `--no-lsp`, `--no-prewalk`, fresh `--session-dir` per `arm×task`, retry-on-empty-stdout, and the exact broad `LEAK_PAT` audit verifying `TOTAL_LEAKS=0` and `EMPTY_RUNS=0`).
- **Four arms executed across all `12` scenarios (`48` isolated `omp -p` calls, bounded parallel waves of `6`):**
  - **Arm 1 (`control_current_surface`):** Neutral system prompt + `symptom_prompt` + exact JSON from current `InlandEmpire.surface()` (top-5 `associations`, `voice: null`).
  - **Arm 2 (`raw_field_json`):** Neutral system prompt + `symptom_prompt` + exact JSON from `prototype_associative.compute_associative_field(..., include_impression=False)` (`orthogonal_clusters`, `bridge_paths`, `repelled_redundant_count`).
  - **Arm 3 (`field_plus_layer3_disposition`):** Identical structured JSON to Arm 2 + Layer 3 decision-forcing system prompt requiring an explicit `Accept / Refute / Defer` disposition with concrete reasoning for every `bridge_paths` entry and `orthogonal_clusters` theme before stating the diagnosis and fix.
  - **Arm 4 (`los_dos_structured_plus_oblique`):** Identical structured JSON + non-null deterministic zero-LLM `impression` string (`include_impression=True`) + Layer 3 dual-register disposition system prompt (treat `impression` as an oblique structural hunch pointing across the seam, and emit explicit `Accept / Refute / Defer` dispositions for each bridge/cluster before concluding).
- **Scoring (`/tmp/cc-associative-ablation/score_ablation.py`):**
  1. Deterministic ground-truth rubric per `task×arm`: `solved = all(tok.lower() in answer.lower() for tok in ground_truth_must_contain)` and `decoy_trap = any(tok.lower() in answer.lower() for tok in decoy_anti_contains) and not solved`.
  2. Order-swapped blind judge pass (following `docs/benchmark/decisive/aggregate_decisive.py` swap-agreement & position-bias format) comparing `Arm 1 vs Arm 3` and `Arm 3 vs Arm 4` on `12` tasks.
  3. Print gate verdict:
     - `best_treatment = max(arm3_solved, arm4_solved)`
     - `net_flips = best_treatment - arm1_solved`
     - `GATE_0 = "PASS"` iff `net_flips >= 3` (`≥ +25 pp`); else `"FAIL"`.
     - `IMPRESSION_DEFAULT = True` iff `arm4_solved >= arm3_solved` and `arm4_decoy_traps <= arm3_decoy_traps`; else `False`.
     - `LAYER3_DISPOSITION_LIFT = arm3_solved > arm2_solved`.
- **Gate 0 branch:**
  - If `GATE_0 == "FAIL"`: copy reproducible harness & results report to `docs/benchmark/associative_ablation/` and `docs/associative-field-ablation.md`, make **zero** changes to `shared/` or `inland-empire/`, and stop.
  - If `GATE_0 == "PASS"`: proceed immediately to Phase B (Steps 4–8), persisting the reproducible ablation report in `docs/associative-field-ablation.md` alongside the implementation.

---

### Phase B — Rank #1 Production Implementation (Executed Only If Gate 0 Passes)

#### Step 4: Implement `shared/associative.py` and export lazily from `shared/__init__.py`
- **Justification:** No graph diffusion (PPR), repulsive subset selection (DPP), or Fiedler/Forman bridge module exists in `shared/` or any skill.
- **Reused code:** `shared/embeddings.py:{encode, is_embedding_model_available}` (never re-implement model loading; reuse the existing singleton). Follow PEP 562 lazy export style in `shared/__init__.py:_EXPORTS` (do NOT eagerly import `numpy` at `shared` package import time).
- **Exact public API in `shared/associative.py`:**
  - Frozen slotted dataclasses:
    - `AssociativeNode(node_id: str, entity_name: str, text: str, memory_type: str, observed_at: str | None = None)`
    - `AssociativeEdge(source: str, target: str, relation_type: str, weight: float = 1.0)`
    - `BridgePath(source_id: str, via_id: str | None, target_id: str, source_summary: str, via_summary: str | None, target_summary: str, hops: int, forman_curvature: float, fiedler_cut: bool, bridge_reason: str, shared_tokens: list[str])`
    - `AssociativeCluster(node_id: str, entity_name: str, summary: str, memory_type: str, ppr_score: float, direct_score: float, dpp_marginal_gain: float, observed_at: str | None = None)`
    - `AssociativeFieldResult(engine: str, orthogonal_clusters: list[AssociativeCluster], bridge_paths: list[BridgePath], impression: str | None, repelled_redundant_count: int, cold_start_mode: bool, graph_nodes: int, graph_edges: int, explicit_edges: int, implicit_edges: int, compute_ms: float, degraded_reasons: list[str])` with `.to_dict() -> dict[str, Any]`.
  - Public functions:
    - `compute_associative_field(query: str, nodes: list[AssociativeNode], explicit_edges: list[AssociativeEdge] | None = None, *, top_k: int = 5, max_bridges: int = 3, damping: float = 0.65, ppr_iters: int = 25, max_graph_nodes: int = 500, include_impression: bool = True) -> AssociativeFieldResult`
    - `render_impression(clusters: list[AssociativeCluster], bridges: list[BridgePath]) -> str | None`
- **Exact computational behavior & edge cases:**
  - **Empty / cold-start handling:** Empty `query.strip()` or empty `nodes` → `cold_start_mode=True`, empty lists, `impression=None`. `1 <= len(nodes) < 6` → `cold_start_mode=True`, rank by direct similarity only, return top `min(top_k, len(nodes))` as `orthogonal_clusters` (`dpp_marginal_gain=0.0`), `bridge_paths=[]`, `impression=None`.
  - **Size cap (`len(nodes) > max_graph_nodes`):** Pre-filter to top `max_graph_nodes` (`500`) by direct query similarity + recency while retaining endpoints of any explicit edges among retained nodes, guaranteeing dense $N \times N$ matrices stay `≤ 500×500` (`~2 MB`, `<5 ms`).
  - **Dual similarity kernel:** Call `shared.embeddings.encode([query, *[n.text for n in active_nodes]])`. If non-`None`: L2-normalize vectors; `direct_scores = np.clip(doc_vecs @ query_vec, 0.0, 1.0)`; PSD Gram matrix `S = np.clip(doc_vecs @ doc_vecs.T, 0.0, 1.0)` with diagonal `1.0`. If `None`: append `"model2vec_unavailable"` to `degraded_reasons`; build L2-normalized pure-NumPy TF-IDF matrix over `[a-zA-Z0-9_]{3,}` non-stopword tokens (`idf_t = ln((1+N)/(1+df_t)) + 1`), compute `direct_scores` and PSD `S = X @ X.T` with diagonal `1.0`.
  - **Hybrid undirected weighted graph $W$ (zero diagonal):**
    1. Explicit `AssociativeEdge` matching `node_id` or `entity_name` (cap `3` observations per entity endpoint to prevent hub blowup), `weight=1.0`, reason `"explicit_relation"`.
    2. Shared `entity_name` (excluding `"session"`), `weight=0.7`, reason `"shared_entity"`.
    3. High-IDF lexical co-occurrence (`idf_t >= median(idf)` and `df_t <= max(3, int(0.25 * N))`), top-3 neighbors per node, `weight = 0.4 * shared_idf_ratio`, reason `"lexical_pmi"`.
    4. Semantic $k$-NN (only when `model2vec` active): top-3 neighbors per node with `S[i,j] >= 0.35`, `weight=0.6`, reason `"embedding_knn"`.
    - Record `(best_reason, shared_high_idf_tokens)` per undirected edge for explainable `BridgePath` provenance.
  - **Specificity-weighted PPR:** Row-normalize `W` into `P` (isolated nodes get self-loop `P[i,i]=1.0`). Seed `s_i = direct_scores[i] / log2(2 + nnz_deg[i])` (ACT-R fan penalty); if `s.sum() <= 1e-12` fall back to uniform `1/N`, else normalize. Run `v = (1 - damping) * s + damping * (P.T @ v)` for `ppr_iters` (`25`).
  - **Fast Greedy MAP DPP (Chen et al., NeurIPS 2018):** `q = sqrt(max(v, 1e-12))`, `L = (q[:, None] * S) * q[None, :]`. Incremental Cholesky orthogonal projection (`O(k^2 N)`) selecting up to `top_k` nodes (`d2[j] > 1e-12`). Compute `repelled_redundant_count` = count of unselected nodes among top `3*top_k` by `direct_scores` having `max_{sel} S[i, sel] >= 0.65`.
  - **Normalized Fiedler sign-cut + Forman combinatorial curvature bridges:** Binary adjacency `A = (W > 0)`, degrees `d_bin = A.sum(axis=1)`, normalized Laplacian `L_norm = I - D^{-1/2} A D^{-1/2}`. Extract Fiedler vector `u2` via `np.linalg.eigh(L_norm)` (smallest eigenvalue `> 1e-9`; on disconnected graphs restrict `L_norm` to the largest connected component; if zero edges, `u2 = zeros`). Closed-form Forman curvature per active edge `(u,v)`: `4 - d_bin[u] - d_bin[v] + 3 * dot(A[u], A[v])`. For high-PPR low-direct targets (`direct_scores[t] < 0.25` and `v[t] > median(v)`), run 2-hop BFS from top-3 seed nodes, rank paths by `(fiedler_cut, -forman_curvature, v[target])`, and emit up to `max_bridges` (`3`) `BridgePath` records.
  - **Deterministic oblique impression (`render_impression`):** Pure string formatter (zero LLM, zero RNG). Returns `None` if `not clusters and not bridges`. When `bridges` is non-empty, emits a concise 1–2 sentence oblique structural hunch naming the bridge seam (`via_summary` / `shared_tokens`), the distant target (`target_summary`), and the primary cluster tension (`clusters[0].summary`); when `len(clusters) >= 2` with no bridges, names the orthogonal tension between `clusters[0]` and `clusters[1]`.
- **Export wiring (`shared/__init__.py`):** Add lazy `_EXPORTS` entries for `"compute_associative_field"`, `"render_impression"`, `"AssociativeNode"`, `"AssociativeEdge"`, `"BridgePath"`, `"AssociativeCluster"`, `"AssociativeFieldResult"`.

#### Step 5: Add batched graph snapshot query in `inland-empire/scripts/memory_libsql/client.py`
- **Action:** Add `async def get_graph_snapshot(self, limit: int = 500) -> Result[KnowledgeGraph, MemoryError]:` on `MemoryClient` right after `read_graph()`.
- **Exact behavior:**
  - Validate connection with existing `_check_connection()`.
  - Clamp `safe_limit = min(max(1, limit), 500)` directly (do **not** use `_clamp_limit()`, which caps at `MAX_LIMIT = 50`).
  - Query 1: `SELECT name, entity_type FROM entities ORDER BY created_at DESC LIMIT ?` (`safe_limit`). If empty, return `Ok(KnowledgeGraph())`.
  - Query 2 (batched, avoiding N+1 queries unlike `get_recent_entities`): `SELECT entity_name, content FROM observations WHERE entity_name IN (...) ORDER BY id ASC`.
  - Query 3: reuse existing `await self.get_relations_for_entities(entities)`.
  - Return `Ok(KnowledgeGraph(entities=entities, relations=relations_result.value))`; wrap unexpected SQLite errors in `Err(MemoryError(..., code="QUERY_ERROR"))`.
- **Rival pattern to avoid:** Do NOT call `get_recent_entities()` (capped at `50` and performs N+1 queries per entity).

#### Step 6: Remove `VoiceLayer` completely and wire `compute_associative_field` into `inland-empire/scripts/inland_empire.py`
- **Clean cutover — exact deletions (zero dead code or compatibility shims):**
  - Remove imports `urllib.error` and `urllib.request` (`L30-31`; verified exclusively used by `VoiceLayer`).
  - Remove constants `VOICE_BASE_URL_ENV`, `VOICE_MODEL_ENV`, `VOICE_API_KEY_ENV`, `VOICE_DEFAULT_BASE_URL`, `VOICE_DEFAULT_MODEL`, `VOICE_MAX_TOKENS`, `VOICE_TEMPERATURE`, `VOICE_SYSTEM_PROMPT` (`L56-71`).
  - Remove `inception_api_key: str | None = None` from `BackendConfig` (`L228`) and `inception_api_key=os.environ.get("INCEPTION_API_KEY")` from `detect_backends()` (`L276`).
  - Remove `class VoiceLayer` (`L811-923`).
  - Remove `self.voice = VoiceLayer()` from `InlandEmpire.__init__` (`L1038`).
  - Remove `voice_enabled` parameter from `InlandEmpire.surface()` (`L1236`), `"voice": voice` from `surface()` result dict (`L1321-1332`), `backends["voice"]` from `InlandEmpire.stats()` (`L1558-1571`), and `--no-voice` from `parse_args()` / `main()` (`L1636-1640, L1701-1703`).
- **Exact additions in `inland-empire/scripts/inland_empire.py`:**
  - Add `async def snapshot(self, limit: int = 500) -> Result:` on `GraphBackend` delegating to `self._client.get_graph_snapshot(limit=limit)`.
  - Update `InlandEmpire.surface(self, context: str, *, include_impression: bool = <IMPRESSION_DEFAULT from Step 3>) -> dict[str, Any]`:
    - Fetch graph snapshot (`await self.graph.snapshot(limit=500)`) and session entries (`await self.session.all_entries(limit=100)`) alongside existing keyword/recent fan-out; isolate backend errors into `partial = True` using the existing `_query()` helper.
    - Convert snapshot entities+observations + session entries (deduplicated by normalized text) into `list[AssociativeNode]` and snapshot `relations` into `list[AssociativeEdge]`.
    - Run `field_result = compute_associative_field(context, nodes, edges, top_k=5, max_bridges=3, include_impression=include_impression)`.
    - Merge `field_result.degraded_reasons` with `_embedding_degraded_reasons()` (deduplicated, order-preserving); set `partial = True` whenever `degraded_reasons` is non-empty.
    - Preserve the existing `associations` list format (`summary`, `type`, `relevance`, `score`, `observed_at`) and ensure any `bridge_paths` target observations not already present in `associations` are appended with `relevance: "medium"` and `score: round(ppr_score, 4)` so existing callers inspecting `associations` also benefit.
    - Attach `"field": field_result.to_dict()` to `result` (no `"voice"` key).
  - Update `parse_args()` / `main()` on `surface`:
    - If Step 3 set `IMPRESSION_DEFAULT = True`: add `--no-impression` (`action="store_true"`, `include_impression=not args.no_impression`).
    - If Step 3 set `IMPRESSION_DEFAULT = False`: add `--impression` (`action="store_true"`, `include_impression=args.impression`).
  - Update `InlandEmpire.stats()`: add `backends["associative_field"] = {"status": "available", "engine": "ppr+dpp+fiedler_forman", "embeddings": "model2vec" if not _embedding_degraded_reasons() else "lexical_tfidf"}`.
- **Update skill/benchmark contracts referencing removed `voice`/`INCEPTION_API_KEY` (only within `inland-empire/` and `docs/benchmark/tasks.json`):**
  - `inland-empire/SKILL.md`: remove `INCEPTION_API_KEY` from frontmatter `env_vars` (`L22`) and Configuration table (`L271`); update `surface` response example (`L149-173`) and `stats` response example (`L199-211`) to show `"field"` and `"associative_field"`; add Layer 3 reception rule for `field.bridge_paths` / `field.orthogonal_clusters` (full mandatory `Accept / Refute / Defer` disposition if `LAYER3_DISPOSITION_LIFT` was true in Step 3, or concise interpretation guidance if false) and `field.impression` when present.
  - `inland-empire/SPEC.md`, `inland-empire/README.md`, `inland-empire/constitution.md`, `README.md` (`L13`): replace Mercury/`VoiceLayer`/`--no-voice`/`INCEPTION_API_KEY` descriptions with the deterministic Associative Field Engine (`shared/associative.py`).
  - `docs/benchmark/tasks.json` (`L42`): replace `"voice"` with `"associative_field"` in `IE5.nice_to_have`.

#### Step 7: Add unit & integration tests (`shared/tests/test_associative.py` + update `inland-empire/tests/test_inland_empire.py`)
- **Create `shared/tests/test_associative.py`** covering:
  1. Empty query / empty nodes / cold-start bypass (`N = 0, 1, 5` → `cold_start_mode=True`, `bridge_paths=[]`, `impression=None`).
  2. Multi-hop hidden bridge discovery with zero shared non-stopword query tokens (both explicit `associated_with` relation and implicit high-IDF lexical bridge).
  3. DPP repulsion: 5 near-duplicate decoys + 3 orthogonal cluster memories → top-5 selects ≤1–2 decoys + orthogonal themes with `repelled_redundant_count >= 3`.
  4. Barbell two-community graph connected by 1 bridge edge → `fiedler_cut is True` and `forman_curvature < 0.0`.
  5. Dual similarity kernel parity: mocked `shared.embeddings.encode` returning unit vectors (`degraded_reasons == []`) AND `encode` returning `None` (`degraded_reasons == ["model2vec_unavailable"]`, lexical TF-IDF still surfaces bridge).
  6. Graph size cap (`N = 600`, `max_graph_nodes = 500` → `graph_nodes <= 500`, completes in `<50 ms`).
  7. Deterministic `render_impression()` (`include_impression=True` returns identical non-empty string across calls; `False` returns `None`).
- **Update `inland-empire/tests/test_inland_empire.py`:**
  - Remove `monkeypatch.delenv("INCEPTION_API_KEY", ...)` (`L57`).
  - Update `test_stats_uses_sqlite_fallback_and_stable_dir` (`L76`): assert `"voice" not in res["result"]["backends"]` and `res["result"]["backends"]["associative_field"]["status"] == "available"`.
  - Replace `test_surface_ranks_and_supports_voice_mock` (`L124-140`) with:
    - `test_surface_returns_associative_field_without_voice`: populates ≥8 observations with an explicit 2-hop `relates_to` bridge, calls `empire.surface(...)`, asserts `"voice" not in res["result"]`, `"field" in res["result"]`, `field["engine"] == "ppr+dpp+fiedler_forman"`, `field["cold_start_mode"] is False`, `len(field["bridge_paths"]) >= 1`, and tests `include_impression=False` vs `True`.
    - `test_graph_snapshot_returns_entities_and_relations`: verifies `MemoryClient.get_graph_snapshot(limit=500)` returns >50 entities (not clipped by `MAX_LIMIT = 50`) and preserves `relations`.

#### Step 8: Persist reproducible ablation report in `docs/associative-field-ablation.md`
- **Action:** Write `docs/associative-field-ablation.md` recording the exact Gate 0 numbers (retrieval pre-check table, 4-arm 12-task ground-truth matrix, decoy trap counts, order-swapped judge agreement & bias, leak audit `TOTAL_LEAKS=0` / `EMPTY_RUNS=0`, and which arm drove `IMPRESSION_DEFAULT` and Layer 3 framing).

---

## Critical Files & Anchors

- `inland-empire/scripts/inland_empire.py` (`L30-31`, `L56-71`, `L228`, `L276`, `L335-445`, `L811-923`, `L1038`, `L1235-1336`, `L1558-1571`, `L1633-1704`) — `VoiceLayer` removal callsites, `GraphBackend`, `surface()`, `stats()`, and CLI parser.
- `inland-empire/scripts/memory_libsql/client.py` (`L25`, `L85-87`, `L547-638`) — `MAX_LIMIT = 50` trap (`get_graph_snapshot` must clamp to `500` directly and batch observations instead of N+1 queries).
- `shared/embeddings.py` (`L48-126`) — `encode()` / `is_embedding_model_available()` singleton reused by `shared/associative.py` for dual semantic/TF-IDF operation.
- `shared/__init__.py` (`L14-99`) — PEP 562 lazy `_EXPORTS` registry where `shared.associative` symbols must be registered without eager `numpy` import.
- `docs/benchmark/decisive/run_neutral_arm_a.sh` (`L30-127`) & `docs/benchmark/decisive/aggregate_decisive.py` (`L90-182`) — Isolation flags, `LEAK_PAT`, and order-swapped judge aggregation conventions reused verbatim in Gate 0.

---

## Verification

### Phase A (Gate 0 — executed before any repo edits)
1. **Deterministic retrieval pre-check (0 LLM calls):**
   ```bash
   INLAND_EMPIRE_NO_DOTENV=1 HTTPS_PROXY=http://127.0.0.1:9 HF_HUB_OFFLINE=1 \
     /usr/bin/python3 /tmp/cc-associative-ablation/check_retrieval.py
   ```
   - **Expected:** Arm 1 top-5 hidden-bridge recall `≤ 2/12`; Prototype recall `≥ 10/12`, pairwise similarity reduction `≥ 35%`, median `compute_ms < 5.0 ms`.
2. **4-arm neutral-dir host-LLM ablation & Gate 0 scoring:**
   ```bash
   bash /tmp/cc-associative-ablation/run_ablation.sh
   /usr/bin/python3 /tmp/cc-associative-ablation/score_ablation.py
   ```
   - **Expected:** `TOTAL_LEAKS=0`, `EMPTY_RUNS=0` across all `48` sessions; explicit `GATE_0=PASS|FAIL`, `IMPRESSION_DEFAULT`, and `LAYER3_DISPOSITION_LIFT` printed.

### Phase B (executed only if Gate 0 passes)
1. **Unit & integration suites (using system `/usr/bin/python3` which has `numpy`/`pydantic`/`pytest`):**
   ```bash
   /usr/bin/python3 -m pytest shared/tests/test_associative.py inland-empire/tests/test_inland_empire.py inland-empire/tests/test_memory_fts.py -v
   ```
   - **Expected:** All tests pass (`0` failures, `0` skipped due to missing `model2vec`).
2. **End-to-end offline CLI smoke proof (concrete input → observable output):**
   ```bash
   TMP_IE=$(mktemp -d)
   INLAND_EMPIRE_NO_DOTENV=1 INLAND_EMPIRE_STATE_DIR="$TMP_IE" COGNITIVE_CONSTRUCT_STATE_DIR="$TMP_IE/cc" \
     HTTPS_PROXY=http://127.0.0.1:9 HF_HUB_OFFLINE=1 /usr/bin/python3 - <<'PY'
   import asyncio, json, sys
   sys.path.insert(0, "inland-empire/scripts")
   import inland_empire as ie
   async def main():
       e = ie.InlandEmpire()
       await e.remember("Webhook HTTP timeout errors spike under gateway load", memory_type=ie.MemoryType.FACT)
       await e.remember("Webhook retries trigger duplicate settlement requests on timeout", memory_type=ie.MemoryType.FACT)
       await e.remember("Settlement debit handler lacks idempotency key TTL longer than retry window", memory_type=ie.MemoryType.FACT, relates_to="fact_" + ie.content_hash("Webhook retries trigger duplicate settlement requests on timeout"))
       for i in range(5):
           await e.remember(f"Background operational note {i}: staging telemetry healthy")
       res = await e.surface("webhook HTTP timeout errors on checkout")
       await e.close()
       assert res["status"] == "ok"
       assert "voice" not in res["result"]
       f = res["result"]["field"]
       assert f["engine"] == "ppr+dpp+fiedler_forman"
       assert f["cold_start_mode"] is False
       assert any("idempotency" in b["target_summary"].lower() for b in f["bridge_paths"])
       print(json.dumps({"bridge_count": len(f["bridge_paths"]), "clusters": len(f["orthogonal_clusters"]), "compute_ms": f["compute_ms"], "impression": f["impression"]}, indent=2))
   asyncio.run(main())
   PY
   rm -rf "$TMP_IE"
   ```
   - **Expected:** Exits `0`, prints JSON with `bridge_count >= 1`, `clusters >= 2`, `compute_ms < 20.0`, `"voice"` absent, zero network calls.
3. **Clean-cutover grep check:**
   - Grep `inland-empire/` for `VoiceLayer|VOICE_BASE_URL|INCEPTION_API_KEY|--no-voice|mercury-small` → `0` matches.

---

## Assumptions & Contingencies

- **Python interpreter & `model2vec` availability:** System `/usr/bin/python3` (`3.14.10`, `numpy 2.2.6`, `pytest` installed) lacks `model2vec`, and `.venv` is currently empty. Both Gate 0 and Phase B run offline under `/usr/bin/python3` using pure-NumPy TF-IDF (`degraded_reasons: ["model2vec_unavailable"]`) while unit tests verify the `model2vec` codepath via deterministic vector stubs. *Contingency:* If `model2vec` is installed into `.venv` prior to execution, re-run `check_retrieval.py` and `pytest` under `.venv/bin/python` as well—both kernels must pass identically.
- **Gate 0 Fail contingency:** If `max(Arm 3, Arm 4) - Arm 1 < 3/12` (`< +25 pp`), **abort Phase B**, leave `shared/` and `inland-empire/` completely untouched, persist `docs/associative-field-ablation.md` + `docs/benchmark/associative_ablation/`, and report falsification so Rank #2 (`rhetoric` dialectical coherence engine) can be scheduled next.
- **Arm 4 ("los dos") vs Arm 3 (pure structured) selection:** Controlled directly by Gate 0 data—if `Arm 4 >= Arm 3` with no decoy-trap regression, ship `include_impression=True` by default with `--no-impression` opt-out; if `Arm 4 < Arm 3`, ship `include_impression=False` by default with `--impression` opt-in.
- **Layer 3 disposition lift contingency:** If `Arm 3` passes Gate 0 (`≥ +3/12` over Arm 1) yet `Arm 3 <= Arm 2`, keep `inland-empire/SKILL.md` lightweight (schema + interpretation guidance, no mandatory `Accept / Refute / Defer` boilerplate).
- **Clean removal of `VoiceLayer`:** Legacy LLM-calling `VoiceLayer`, `VOICE_*` env vars, `INCEPTION_API_KEY`, `--no-voice`, and `"voice"` response keys are deleted outright without compatibility aliases; atmospheric reading is supplied exclusively by deterministic zero-LLM `field.impression`.
