"""Deterministic non-transformer Associative Field Engine.

Computes multi-hop structural associations over a memory graph without external
LLM calls:
- Dual similarity kernel: ``shared.embeddings.encode()`` when available,
  pure-NumPy TF-IDF fallback when ``model2vec`` is unavailable
- Hybrid undirected weighted graph (explicit relations, shared entity, high-IDF
  lexical co-occurrence, semantic k-NN when embeddings are active)
- Specificity-weighted Personalized PageRank (ACT-R fan penalty)
- Fast Greedy MAP Determinantal Point Process (Chen et al., NeurIPS 2018) over
  a structurally coupled PSD kernel to repel redundant near-duplicates
- Normalized Laplacian Fiedler sign-cut + Forman combinatorial curvature bridge
  discovery across thematic cluster seams
- Deterministic zero-LLM ``render_impression()`` formatter
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

ENGINE_NAME = "ppr+dpp+fiedler_forman"

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]{3,}")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "from",
        "have",
        "has",
        "had",
        "are",
        "was",
        "were",
        "been",
        "being",
        "not",
        "but",
        "can",
        "could",
        "should",
        "would",
        "will",
        "may",
        "might",
        "must",
        "about",
        "above",
        "after",
        "again",
        "against",
        "all",
        "also",
        "any",
        "because",
        "before",
        "below",
        "between",
        "both",
        "during",
        "each",
        "few",
        "further",
        "here",
        "how",
        "into",
        "its",
        "just",
        "more",
        "most",
        "off",
        "once",
        "only",
        "other",
        "our",
        "out",
        "over",
        "own",
        "same",
        "some",
        "such",
        "than",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "those",
        "through",
        "too",
        "under",
        "until",
        "very",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "why",
        "you",
        "your",
        "use",
        "using",
        "used",
        "via",
        "per",
        "new",
        "one",
        "two",
        "see",
        "set",
        "get",
        "run",
        "runs",
        "still",
        "does",
        "did",
        "now",
        "nowadays",
    }
)

_REASON_PRIORITY: dict[str, int] = {
    "explicit_relation": 4,
    "shared_entity": 3,
    "embedding_knn": 2,
    "lexical_pmi": 1,
}


@dataclass(frozen=True, slots=True)
class AssociativeNode:
    """A memory observation node in the associative graph."""

    node_id: str
    entity_name: str
    text: str
    memory_type: str
    observed_at: str | None = None


@dataclass(frozen=True, slots=True)
class AssociativeEdge:
    """An explicit relation edge between node_ids or entity_names."""

    source: str
    target: str
    relation_type: str
    weight: float = 1.0


@dataclass(frozen=True, slots=True)
class BridgePath:
    """An explainable multi-hop associative bridge crossing cluster seams."""

    source_id: str
    via_id: str | None
    target_id: str
    source_summary: str
    via_summary: str | None
    target_summary: str
    hops: int
    forman_curvature: float
    fiedler_cut: bool
    bridge_reason: str
    shared_tokens: list[str]


@dataclass(frozen=True, slots=True)
class AssociativeCluster:
    """An orthogonal memory cluster representative selected by MAP DPP."""

    node_id: str
    entity_name: str
    summary: str
    memory_type: str
    ppr_score: float
    direct_score: float
    dpp_marginal_gain: float
    observed_at: str | None = None


@dataclass(frozen=True, slots=True)
class AssociativeFieldResult:
    """Full output of compute_associative_field."""

    engine: str
    orthogonal_clusters: list[AssociativeCluster]
    bridge_paths: list[BridgePath]
    impression: str | None
    repelled_redundant_count: int
    cold_start_mode: bool
    graph_nodes: int
    graph_edges: int
    explicit_edges: int
    implicit_edges: int
    compute_ms: float
    degraded_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine": self.engine,
            "orthogonal_clusters": [asdict(c) for c in self.orthogonal_clusters],
            "bridge_paths": [asdict(b) for b in self.bridge_paths],
            "impression": self.impression,
            "repelled_redundant_count": self.repelled_redundant_count,
            "cold_start_mode": self.cold_start_mode,
            "graph_nodes": self.graph_nodes,
            "graph_edges": self.graph_edges,
            "explicit_edges": self.explicit_edges,
            "implicit_edges": self.implicit_edges,
            "compute_ms": self.compute_ms,
            "degraded_reasons": list(self.degraded_reasons),
        }


def _tokenize(text: str) -> list[str]:
    """Extract lowercase non-stopword alphanumeric tokens of length >= 3."""
    return [t for t in _TOKEN_RE.findall((text or "").lower()) if t not in _STOPWORDS]


def _try_encode_embeddings(texts: list[str]) -> np.ndarray | None:
    """Reuse shared.embeddings.encode() cleanly (respecting test patches on module attr)."""
    try:
        import shared.embeddings as _emb

        return _emb.encode(texts)
    except Exception:
        return None


def _build_tfidf(
    query_tokens: list[str],
    doc_tokens: list[list[str]],
) -> tuple[np.ndarray, np.ndarray, dict[str, float], list[set[str]]]:
    """Build L2-normalized pure-NumPy TF-IDF representations and IDF map."""
    n = len(doc_tokens)
    df: dict[str, int] = defaultdict(int)
    doc_token_sets: list[set[str]] = []
    for toks in doc_tokens:
        tset = set(toks)
        doc_token_sets.append(tset)
        for tok in tset:
            df[tok] += 1

    if not df:
        return (
            np.zeros(n, dtype=np.float64),
            np.eye(n, dtype=np.float64),
            {},
            doc_token_sets,
        )

    tok_to_idx = {tok: idx for idx, tok in enumerate(df)}
    idf_map: dict[str, float] = {
        tok: math.log((1.0 + n) / (1.0 + count)) + 1.0 for tok, count in df.items()
    }

    v = len(tok_to_idx)
    x = np.zeros((n, v), dtype=np.float64)
    for i, toks in enumerate(doc_tokens):
        if not toks:
            continue
        for tok, cnt in Counter(toks).items():
            x[i, tok_to_idx[tok]] = (1.0 + math.log(cnt)) * idf_map[tok]

    norms = np.linalg.norm(x, axis=1, keepdims=True)
    nonzero = norms[:, 0] > 1e-12
    x[nonzero] /= norms[nonzero]

    q_vec = np.zeros(v, dtype=np.float64)
    if query_tokens:
        for tok, cnt in Counter(query_tokens).items():
            j = tok_to_idx.get(tok)
            if j is not None:
                q_vec[j] = (1.0 + math.log(cnt)) * idf_map[tok]
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 1e-12:
            q_vec /= q_norm

    direct_scores = np.clip(x @ q_vec, 0.0, 1.0)
    sim = np.clip(x @ x.T, 0.0, 1.0)
    np.fill_diagonal(sim, 1.0)
    return direct_scores, sim, idf_map, doc_token_sets


def _prefilter_nodes(
    query_tokens: set[str],
    nodes: list[AssociativeNode],
    explicit_edges: list[AssociativeEdge],
    max_graph_nodes: int,
) -> list[AssociativeNode]:
    """Cap node count to max_graph_nodes by direct overlap + recency, keeping explicit endpoints."""
    if len(nodes) <= max_graph_nodes:
        return list(nodes)

    scored: list[tuple[float, int]] = []
    n = len(nodes)
    for idx, node in enumerate(nodes):
        ntoks = set(_tokenize(node.text))
        overlap = len(query_tokens & ntoks) / max(len(query_tokens), 1) if query_tokens else 0.0
        recency = 0.05 * (1.0 - idx / max(n, 1))
        scored.append((overlap + recency, idx))
    scored.sort(key=lambda pair: pair[0], reverse=True)

    keep_indices: set[int] = {idx for _, idx in scored[:max_graph_nodes]}

    id_to_idx = {node.node_id: idx for idx, node in enumerate(nodes)}
    ent_to_indices: dict[str, list[int]] = defaultdict(list)
    for idx, node in enumerate(nodes):
        ent_to_indices[node.entity_name].append(idx)

    needed: list[int] = []
    for edge in explicit_edges:
        src_list = (
            [id_to_idx[edge.source]]
            if edge.source in id_to_idx
            else ent_to_indices.get(edge.source, [])[:3]
        )
        dst_list = (
            [id_to_idx[edge.target]]
            if edge.target in id_to_idx
            else ent_to_indices.get(edge.target, [])[:3]
        )
        if any(i in keep_indices for i in src_list) or any(j in keep_indices for j in dst_list):
            for idx in src_list + dst_list:
                if idx not in keep_indices:
                    needed.append(idx)

    if needed:
        protected = set(needed)
        for edge in explicit_edges:
            for key in (edge.source, edge.target):
                if key in id_to_idx:
                    protected.add(id_to_idx[key])
                for idx in ent_to_indices.get(key, [])[:3]:
                    protected.add(idx)

        evictable = [
            idx for _, idx in reversed(scored) if idx in keep_indices and idx not in protected
        ]
        for add_idx in dict.fromkeys(needed):
            if not evictable:
                break
            keep_indices.remove(evictable.pop(0))
            keep_indices.add(add_idx)

    return [nodes[idx] for idx in sorted(keep_indices)]


def _fast_greedy_map_dpp(
    sim: np.ndarray,
    quality: np.ndarray,
    top_k: int,
) -> list[tuple[int, float]]:
    """Fast Greedy MAP inference for DPP (Chen et al., NeurIPS 2018)."""
    n = sim.shape[0]
    k = min(top_k, n)
    if k <= 0:
        return []

    l_mat = (quality[:, None] * sim) * quality[None, :]
    d2 = np.diag(l_mat).copy()
    cis = np.zeros((k, n), dtype=np.float64)
    selected: list[tuple[int, float]] = []
    chosen_mask = np.zeros(n, dtype=bool)

    for step in range(k):
        masked_d2 = np.where(chosen_mask, -1.0, d2)
        j = int(np.argmax(masked_d2))
        gain = float(masked_d2[j])
        if gain <= 1e-12:
            break
        selected.append((j, gain))
        chosen_mask[j] = True
        if step + 1 >= k:
            break
        sqrt_dj = math.sqrt(gain)
        if step == 0:
            ei = l_mat[j, :] / sqrt_dj
        else:
            ei = (l_mat[j, :] - cis[:step, j] @ cis[:step, :]) / sqrt_dj
        cis[step, :] = ei
        d2 = np.maximum(d2 - ei * ei, 0.0)

    return selected


def _compute_fiedler_vector(
    adj_bin: np.ndarray,
    nbr_lists: list[list[int]],
) -> np.ndarray:
    """Compute Fiedler vector of normalized Laplacian on largest connected component."""
    n = adj_bin.shape[0]
    if n < 2 or not any(nbr_lists):
        return np.zeros(n, dtype=np.float64)

    visited = [False] * n
    largest_comp: list[int] = []
    for start in range(n):
        if visited[start] or not nbr_lists[start]:
            continue
        comp: list[int] = []
        q: deque[int] = deque([start])
        visited[start] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for vi in nbr_lists[u]:
                if not visited[vi]:
                    visited[vi] = True
                    q.append(vi)
        if len(comp) > len(largest_comp):
            largest_comp = comp

    if len(largest_comp) < 2:
        return np.zeros(n, dtype=np.float64)

    idx = np.array(largest_comp, dtype=np.int64)
    sub_a = adj_bin[np.ix_(idx, idx)].astype(np.float64)
    deg = sub_a.sum(axis=1)
    inv_sqrt_d = np.where(deg > 0.0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    l_norm = np.eye(len(largest_comp), dtype=np.float64) - (
        inv_sqrt_d[:, None] * sub_a * inv_sqrt_d[None, :]
    )
    l_norm = 0.5 * (l_norm + l_norm.T)

    try:
        evals, evecs = np.linalg.eigh(l_norm)
    except (np.linalg.LinAlgError, ValueError):
        return np.zeros(n, dtype=np.float64)
    fiedler_col = None
    for col, ev in enumerate(evals):
        if float(ev) > 1e-9:
            fiedler_col = col
            break
    if fiedler_col is None:
        return np.zeros(n, dtype=np.float64)

    u2 = np.zeros(n, dtype=np.float64)
    u2[idx] = evecs[:, fiedler_col]
    return u2


def render_impression(
    clusters: list[AssociativeCluster],
    bridges: list[BridgePath],
) -> str | None:
    """Deterministic zero-LLM oblique structural impression (pure formatter)."""
    if not clusters and not bridges:
        return None

    def _clip(text: str, limit: int = 110) -> str:
        clean = " ".join((text or "").split())
        if len(clean) <= limit:
            return clean
        return clean[: limit - 1].rstrip() + "…"

    if bridges:
        top = bridges[0]
        seam = (
            f"via [{', '.join(top.shared_tokens[:3])}]"
            if top.shared_tokens
            else f"via {top.bridge_reason.replace('_', ' ')}"
        )
        via_clause = f" through '{_clip(top.via_summary, 75)}'" if top.via_summary else ""
        tension = (
            f" Surface tension sits near '{_clip(clusters[0].summary, 80)}', yet the seam pulls elsewhere."
            if clusters
            else ""
        )
        return (
            f"Something beneath the surface connects {seam}{via_clause} toward: "
            f"'{_clip(top.target_summary, 115)}'.{tension}"
        )

    if len(clusters) >= 2:
        return (
            f"Two separate threads refuse to collapse into one: "
            f"'{_clip(clusters[0].summary, 85)}' sits across from "
            f"'{_clip(clusters[1].summary, 85)}'."
        )

    return f"A single thread holds the floor: '{_clip(clusters[0].summary, 110)}'."


def compute_associative_field(
    query: str,
    nodes: list[AssociativeNode],
    explicit_edges: list[AssociativeEdge] | None = None,
    *,
    top_k: int = 5,
    max_bridges: int = 3,
    damping: float = 0.75,
    ppr_iters: int = 25,
    max_graph_nodes: int = 500,
    include_impression: bool = True,
) -> AssociativeFieldResult:
    """Compute PPR + MAP DPP + Fiedler/Forman associative field for a query."""
    t0 = time.perf_counter()
    edges_in = explicit_edges or []
    degraded_reasons: list[str] = []

    if not query or not query.strip() or not nodes:
        return AssociativeFieldResult(
            engine=ENGINE_NAME,
            orthogonal_clusters=[],
            bridge_paths=[],
            impression=None,
            repelled_redundant_count=0,
            cold_start_mode=True,
            graph_nodes=len(nodes),
            graph_edges=0,
            explicit_edges=0,
            implicit_edges=0,
            compute_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            degraded_reasons=degraded_reasons,
        )

    query_tokens = _tokenize(query)
    active_nodes = _prefilter_nodes(set(query_tokens), nodes, edges_in, max_graph_nodes)
    n = len(active_nodes)

    doc_tokens = [_tokenize(node.text) for node in active_nodes]
    tfidf_direct, tfidf_sim, idf_map, doc_token_sets = _build_tfidf(query_tokens, doc_tokens)

    # Dual similarity kernel: model2vec when available, else pure-NumPy TF-IDF
    vecs = _try_encode_embeddings([query, *[node.text for node in active_nodes]])
    use_embeddings = vecs is not None and len(vecs) == n + 1
    if use_embeddings:
        arr = np.asarray(vecs, dtype=np.float64)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        nz = norms[:, 0] > 1e-12
        arr[nz] /= norms[nz]
        q_vec = arr[0]
        doc_vecs = arr[1:]
        direct_scores = np.clip(doc_vecs @ q_vec, 0.0, 1.0)
        sim = np.clip(doc_vecs @ doc_vecs.T, 0.0, 1.0)
        np.fill_diagonal(sim, 1.0)
    else:
        degraded_reasons.append("model2vec_unavailable")
        direct_scores = tfidf_direct
        sim = tfidf_sim

    # Cold-start bypass (< 6 nodes)
    if n < 6:
        order = np.argsort(-direct_scores)[: min(top_k, n)]
        clusters = [
            AssociativeCluster(
                node_id=active_nodes[int(i)].node_id,
                entity_name=active_nodes[int(i)].entity_name,
                summary=active_nodes[int(i)].text,
                memory_type=active_nodes[int(i)].memory_type,
                ppr_score=round(float(direct_scores[int(i)]), 6),
                direct_score=round(float(direct_scores[int(i)]), 6),
                dpp_marginal_gain=0.0,
                observed_at=active_nodes[int(i)].observed_at,
            )
            for i in order
        ]
        return AssociativeFieldResult(
            engine=ENGINE_NAME,
            orthogonal_clusters=clusters,
            bridge_paths=[],
            impression=None,
            repelled_redundant_count=0,
            cold_start_mode=True,
            graph_nodes=n,
            graph_edges=0,
            explicit_edges=0,
            implicit_edges=0,
            compute_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            degraded_reasons=degraded_reasons,
        )

    # --- Build hybrid undirected weighted graph W ---
    w_mat = np.zeros((n, n), dtype=np.float64)
    edge_reason: dict[tuple[int, int], str] = {}
    explicit_pairs: set[tuple[int, int]] = set()
    implicit_pairs: set[tuple[int, int]] = set()

    def _add_edge(
        u: int,
        v: int,
        weight: float,
        reason: str,
        *,
        is_explicit: bool = False,
    ) -> None:
        if u == v or weight <= 0.0:
            return
        a, b = (u, v) if u < v else (v, u)
        if weight > w_mat[a, b]:
            w_mat[a, b] = weight
            w_mat[b, a] = weight
        prev = edge_reason.get((a, b))
        if prev is None or _REASON_PRIORITY[reason] > _REASON_PRIORITY[prev]:
            edge_reason[(a, b)] = reason
        if is_explicit:
            explicit_pairs.add((a, b))
        else:
            implicit_pairs.add((a, b))

    id_to_idx: dict[str, int] = {node.node_id: idx for idx, node in enumerate(active_nodes)}
    ent_to_indices: dict[str, list[int]] = defaultdict(list)
    for idx, node in enumerate(active_nodes):
        ent_to_indices[node.entity_name].append(idx)

    # 1. Explicit AssociativeEdge (cap 3 observations per entity endpoint)
    for edge in edges_in:
        src_list = (
            [id_to_idx[edge.source]]
            if edge.source in id_to_idx
            else ent_to_indices.get(edge.source, [])[:3]
        )
        dst_list = (
            [id_to_idx[edge.target]]
            if edge.target in id_to_idx
            else ent_to_indices.get(edge.target, [])[:3]
        )
        w_val = max(float(edge.weight), 0.0)
        for u in src_list:
            for v in dst_list:
                if u != v:
                    _add_edge(u, v, w_val, "explicit_relation", is_explicit=True)

    # 2. Shared entity_name (excluding "session")
    for ent_name, indices in ent_to_indices.items():
        if ent_name == "session" or len(indices) < 2:
            continue
        capped = indices[:8]
        for idx_pos in range(len(capped)):
            for jdx_pos in range(idx_pos + 1, len(capped)):
                u, v = capped[idx_pos], capped[jdx_pos]
                _add_edge(u, v, 0.7, "shared_entity", is_explicit=False)

    # 3. High-IDF lexical co-occurrence (top-3 neighbors per node)
    if idf_map:
        max_df = max(2, int(0.10 * n))
        df_counts: dict[str, int] = defaultdict(int)
        for tset in doc_token_sets:
            for tok in tset:
                df_counts[tok] += 1
        shared_idf_vals = [
            idf_map[tok] for tok, cnt in df_counts.items() if 2 <= cnt <= max_df
        ]
        min_idf = float(np.percentile(shared_idf_vals, 75)) if shared_idf_vals else float("inf")
        high_idf_terms = {
            tok
            for tok, idf_v in idf_map.items()
            if idf_v >= min_idf and 2 <= df_counts[tok] <= max_df
        }
        inverted: dict[str, list[int]] = defaultdict(list)
        node_high_tokens: list[set[str]] = []
        node_all_idf_sum: list[float] = []
        for idx, tset in enumerate(doc_token_sets):
            hi = tset & high_idf_terms
            node_high_tokens.append(hi)
            node_all_idf_sum.append(sum(idf_map[t] for t in tset))
            for tok in hi:
                inverted[tok].append(idx)

        for i in range(n):
            if not node_high_tokens[i]:
                continue
            candidates: set[int] = set()
            for tok in node_high_tokens[i]:
                candidates.update(inverted[tok])
            candidates.discard(i)
            scored_nbrs: list[tuple[float, int]] = []
            for j in candidates:
                shared_hi = node_high_tokens[i] & node_high_tokens[j]
                if not shared_hi:
                    continue
                shared_sum = sum(idf_map[t] for t in shared_hi)
                denom = max(min(node_all_idf_sum[i], node_all_idf_sum[j]), 1e-9)
                ratio = min(shared_sum / denom, 1.0)
                if ratio >= 0.15:
                    scored_nbrs.append((ratio, j))
            scored_nbrs.sort(key=lambda item: item[0], reverse=True)
            for ratio, j in scored_nbrs[:3]:
                _add_edge(i, j, 0.4 * ratio, "lexical_pmi", is_explicit=False)

    # 4. Semantic k-NN (only when model2vec active)
    if use_embeddings:
        for i in range(n):
            row = sim[i].copy()
            row[i] = -1.0
            top_nbrs = np.argsort(-row)[:3]
            for j_raw in top_nbrs:
                j = int(j_raw)
                if float(row[j]) >= 0.35:
                    _add_edge(i, j, 0.6, "embedding_knn", is_explicit=False)

    # --- Specificity-weighted PPR ---
    adj_bin = (w_mat > 0.0).astype(np.float64)
    nnz_deg = adj_bin.sum(axis=1)
    row_sums = w_mat.sum(axis=1)
    p_mat = np.zeros_like(w_mat)
    has_edges = row_sums > 1e-12
    p_mat[has_edges] = w_mat[has_edges] / row_sums[has_edges, None]
    for i in range(n):
        if not has_edges[i]:
            p_mat[i, i] = 1.0

    fan_penalty = np.log2(2.0 + nnz_deg)
    seed = direct_scores / fan_penalty
    seed_sum = float(seed.sum())
    if seed_sum <= 1e-12:
        seed = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        seed = seed / seed_sum

    v_ppr = seed.copy()
    p_t = p_mat.T
    for _ in range(ppr_iters):
        v_ppr = (1.0 - damping) * seed + damping * (p_t @ v_ppr)

    # --- Fast Greedy MAP DPP (structurally coupled PSD kernel) ---
    nbr_feat = np.eye(n, dtype=np.float64) + p_mat
    nbr_norms = np.linalg.norm(nbr_feat, axis=1, keepdims=True)
    nbr_nz = nbr_norms[:, 0] > 1e-12
    nbr_feat[nbr_nz] /= nbr_norms[nbr_nz]
    g_sim = np.clip(nbr_feat @ nbr_feat.T, 0.0, 1.0)
    np.fill_diagonal(g_sim, 1.0)
    k_dpp = 0.65 * sim + 0.35 * g_sim
    np.fill_diagonal(k_dpp, 1.0)

    max_ppr = float(np.max(v_ppr)) if n > 0 else 0.0
    if max_ppr > 1e-12:
        rel_ppr = np.maximum(v_ppr, 0.0) / max_ppr
        quality = np.where(v_ppr > 1e-9, np.power(rel_ppr, 0.15), 0.0)
    else:
        quality = np.full(n, 1.0 / math.sqrt(max(n, 1)), dtype=np.float64)

    selected = _fast_greedy_map_dpp(k_dpp, quality, top_k=top_k)
    selected_indices = [idx for idx, _ in selected]
    selected_set = set(selected_indices)

    clusters = [
        AssociativeCluster(
            node_id=active_nodes[idx].node_id,
            entity_name=active_nodes[idx].entity_name,
            summary=active_nodes[idx].text,
            memory_type=active_nodes[idx].memory_type,
            ppr_score=round(float(v_ppr[idx]), 6),
            direct_score=round(float(direct_scores[idx]), 6),
            dpp_marginal_gain=round(float(gain), 6),
            observed_at=active_nodes[idx].observed_at,
        )
        for idx, gain in selected
    ]

    repelled_count = 0
    redundancy_threshold = 0.65 if use_embeddings else 0.45
    if selected_indices:
        top_direct = np.argsort(-direct_scores)[: min(3 * top_k, n)]
        for i_raw in top_direct:
            i = int(i_raw)
            if i in selected_set:
                continue
            max_sim = float(
                max(
                    np.max(sim[i, selected_indices]),
                    np.max(k_dpp[i, selected_indices]),
                )
            )
            if max_sim >= redundancy_threshold:
                repelled_count += 1

    # Pre-build adjacency lists once from edge dict keys
    nbr_lists: list[list[int]] = [[] for _ in range(n)]
    for a, b in edge_reason:
        nbr_lists[a].append(b)
        nbr_lists[b].append(a)

    # --- Normalized Fiedler sign-cut + Forman curvature bridges ---
    u2 = _compute_fiedler_vector(adj_bin, nbr_lists)
    d_bin = adj_bin.sum(axis=1)
    triangles = adj_bin @ adj_bin
    forman_mat = 4.0 - d_bin[:, None] - d_bin[None, :] + 3.0 * triangles

    def _edge_reason_of(u: int, v: int) -> str:
        return edge_reason.get((u, v) if u < v else (v, u), "explicit_relation")

    def _shared_tokens_of(u: int, v: int) -> list[str]:
        shared = doc_token_sets[u] & doc_token_sets[v]
        if not shared:
            return []
        return sorted(shared, key=lambda t: idf_map.get(t, 0.0), reverse=True)[:5]

    bridge_targets = {
        i
        for i in range(n)
        if float(direct_scores[i]) < 0.25 and float(v_ppr[i]) > 1e-6
    }

    seed_k = max(top_k, 8)
    seed_order = [int(i) for i in np.argsort(-seed) if float(direct_scores[int(i)]) >= 0.25][:seed_k]
    if not seed_order:
        seed_order = [int(i) for i in np.argsort(-seed) if float(direct_scores[int(i)]) > 0.0][:3]
    if not seed_order:
        seed_order = [int(i) for i in np.argsort(-seed)[:3]]

    best_per_target: dict[
        int, tuple[tuple[int, int, float, float], int, int | None, int, float, bool]
    ] = {}
    u2_list = u2.tolist()
    ppr_list = v_ppr.tolist()
    for src in seed_order:
        u2_src = u2_list[src]
        for nbr_i in nbr_lists[src]:
            u2_nbr = u2_list[nbr_i]
            fc_1 = float(forman_mat[src, nbr_i])
            fcut_1 = (u2_src * u2_nbr) < 0.0
            e1_exp = 1 if _edge_reason_of(src, nbr_i) == "explicit_relation" else 0
            if nbr_i in bridge_targets and nbr_i != src:
                rank_key = (e1_exp, 1 if fcut_1 else 0, -fc_1, ppr_list[nbr_i])
                prev = best_per_target.get(nbr_i)
                if prev is None or rank_key > prev[0]:
                    best_per_target[nbr_i] = (rank_key, src, None, nbr_i, fc_1, fcut_1)

            for tgt_i in nbr_lists[nbr_i]:
                if tgt_i == src or tgt_i == nbr_i or tgt_i not in bridge_targets:
                    continue
                fc_2 = float(forman_mat[nbr_i, tgt_i])
                fc = fc_1 if fc_1 <= fc_2 else fc_2
                u2_tgt = u2_list[tgt_i]
                fcut = fcut_1 or ((u2_nbr * u2_tgt) < 0.0) or ((u2_src * u2_tgt) < 0.0)
                e2_exp = 1 if _edge_reason_of(nbr_i, tgt_i) == "explicit_relation" else 0
                path_exp = 1 if (e1_exp and e2_exp) else 0
                rank_key = (path_exp, 1 if fcut else 0, -fc, ppr_list[tgt_i])
                prev = best_per_target.get(tgt_i)
                if prev is None or rank_key > prev[0]:
                    best_per_target[tgt_i] = (rank_key, src, nbr_i, tgt_i, fc, fcut)
    ranked_raw = sorted(best_per_target.values(), key=lambda item: item[0], reverse=True)[:max_bridges]
    bridges: list[BridgePath] = []
    for _, src, via, tgt, fc, fcut in ranked_raw:
        if via is None:
            reason = _edge_reason_of(src, tgt)
            toks = _shared_tokens_of(src, tgt)
            bridges.append(
                BridgePath(
                    source_id=active_nodes[src].node_id,
                    via_id=None,
                    target_id=active_nodes[tgt].node_id,
                    source_summary=active_nodes[src].text,
                    via_summary=None,
                    target_summary=active_nodes[tgt].text,
                    hops=1,
                    forman_curvature=round(fc, 4),
                    fiedler_cut=fcut,
                    bridge_reason=reason,
                    shared_tokens=toks,
                )
            )
        else:
            r1 = _edge_reason_of(src, via)
            r2 = _edge_reason_of(via, tgt)
            reason = r1 if _REASON_PRIORITY[r1] >= _REASON_PRIORITY[r2] else r2
            toks = list(dict.fromkeys([*_shared_tokens_of(src, via), *_shared_tokens_of(via, tgt)]))[:5]
            bridges.append(
                BridgePath(
                    source_id=active_nodes[src].node_id,
                    via_id=active_nodes[via].node_id,
                    target_id=active_nodes[tgt].node_id,
                    source_summary=active_nodes[src].text,
                    via_summary=active_nodes[via].text,
                    target_summary=active_nodes[tgt].text,
                    hops=2,
                    forman_curvature=round(fc, 4),
                    fiedler_cut=fcut,
                    bridge_reason=reason,
                    shared_tokens=toks,
                )
            )

    impression = render_impression(clusters, bridges) if include_impression else None

    all_edge_pairs = explicit_pairs | implicit_pairs
    implicit_only = implicit_pairs - explicit_pairs

    return AssociativeFieldResult(
        engine=ENGINE_NAME,
        orthogonal_clusters=clusters,
        bridge_paths=bridges,
        impression=impression,
        repelled_redundant_count=repelled_count,
        cold_start_mode=False,
        graph_nodes=n,
        graph_edges=len(all_edge_pairs),
        explicit_edges=len(explicit_pairs),
        implicit_edges=len(implicit_only),
        compute_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        degraded_reasons=degraded_reasons,
    )
