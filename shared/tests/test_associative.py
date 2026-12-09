"""Unit tests for shared.associative (Associative Field Engine)."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np

from shared import (
    AssociativeCluster,
    AssociativeEdge,
    AssociativeFieldResult,
    AssociativeNode,
    BridgePath,
    compute_associative_field,
    render_impression,
)


def _node(nid: str, text: str, entity: str | None = None, mtype: str = "fact") -> AssociativeNode:
    return AssociativeNode(
        node_id=nid,
        entity_name=entity or nid,
        text=text,
        memory_type=mtype,
    )


class TestColdStartAndEmpty:
    def test_empty_query_and_empty_nodes(self) -> None:
        r_empty_nodes = compute_associative_field("webhook timeout", [])
        assert isinstance(r_empty_nodes, AssociativeFieldResult)
        assert r_empty_nodes.cold_start_mode is True
        assert r_empty_nodes.orthogonal_clusters == []
        assert r_empty_nodes.bridge_paths == []
        assert r_empty_nodes.impression is None

        nodes = [_node("n1", "Webhook timeout incident in checkout")]
        r_empty_query = compute_associative_field("   ", nodes)
        assert r_empty_query.cold_start_mode is True
        assert r_empty_query.orthogonal_clusters == []
        assert r_empty_query.bridge_paths == []
        assert r_empty_query.impression is None

    def test_cold_start_bypass_for_small_graphs(self) -> None:
        for count in (1, 5):
            nodes = [
                _node(f"n{i}", f"Checkout webhook timeout note {i} with retry policy")
                for i in range(count)
            ]
            res = compute_associative_field("checkout webhook timeout", nodes, top_k=5)
            assert res.cold_start_mode is True
            assert len(res.orthogonal_clusters) == count
            assert all(c.dpp_marginal_gain == 0.0 for c in res.orthogonal_clusters)
            assert res.bridge_paths == []
            assert res.impression is None


class TestMultiHopBridgeDiscovery:
    def test_explicit_two_hop_bridge_zero_shared_query_tokens(self) -> None:
        query = "checkout webhook timeout gateway retries"
        nodes = [
            _node("a1", "Checkout webhook timeout spikes during gateway retries", "e_a1"),
            _node("a2", "Checkout webhook timeout observed under edge load", "e_a2"),
            _node("a3", "Gateway retries climb when checkout webhook latency rises", "e_a3"),
            _node("b1", "Settlement clearing batch replays envelopes for ten minutes", "e_b1"),
            _node(
                "c1",
                "Debit worker purges dedup_ledger idempotency records after 120 seconds",
                "e_c1",
            ),
            _node("d1", "Kubernetes DNS autopath remains disabled on worker nodes", "e_d1"),
            _node("d2", "Container registry garbage collection removes untagged manifests", "e_d2"),
            _node("d3", "Nightly backups upload encrypted etcd snapshots to object storage", "e_d3"),
        ]
        edges = [
            AssociativeEdge("e_a1", "e_a2", "associated_with"),
            AssociativeEdge("e_a1", "e_a3", "associated_with"),
            AssociativeEdge("e_a2", "e_a3", "associated_with"),
            AssociativeEdge("e_a1", "e_b1", "associated_with"),
            AssociativeEdge("e_b1", "e_c1", "associated_with"),
            AssociativeEdge("e_d1", "e_d2", "associated_with"),
            AssociativeEdge("e_d2", "e_d3", "associated_with"),
        ]

        res = compute_associative_field(query, nodes, edges, top_k=5, max_bridges=3)
        assert res.cold_start_mode is False
        assert any(bp.target_id == "c1" and bp.hops == 2 for bp in res.bridge_paths)
        assert all(isinstance(bp, BridgePath) for bp in res.bridge_paths)

    def test_implicit_high_idf_lexical_bridge(self) -> None:
        query = "checkout webhook timeout"
        nodes = [
            _node("a1", "Checkout webhook timeout correlates with zebra_clearing_queue"),
            _node("a2", "Checkout webhook timeout edge proxy log sampling"),
            _node("b1", "The zebra_clearing_queue feeds quartz_dedup_ledger consumers"),
            _node("c1", "The quartz_dedup_ledger purges idempotency keys prematurely"),
            _node("d1", "Prometheus retention holds metrics for thirty days"),
            _node("d2", "Grafana dashboards provision from versioned manifests"),
            _node("d3", "Alertmanager routes severity warnings to chat channels"),
            _node("d4", "Bastion hosts enforce hardware security authentication"),
        ]

        res = compute_associative_field(query, nodes, explicit_edges=[], top_k=5, max_bridges=3)
        assert res.cold_start_mode is False
        assert res.implicit_edges >= 2
        assert any(bp.target_id == "c1" for bp in res.bridge_paths)


class TestDPPRepulsionAndSpectralGeometry:
    def test_dpp_repels_redundant_decoys_and_selects_orthogonal_themes(self) -> None:
        query = "checkout webhook timeout gateway retries"
        nodes = [
            _node("dec1", "Checkout webhook timeout gateway retries need higher proxy timeout 12000", "d1"),
            _node("dec2", "Checkout webhook timeout gateway retries fix proxy timeout 12000", "d2"),
            _node("dec3", "Checkout webhook timeout gateway retries raise proxy timeout 12000", "d3"),
            _node("dec4", "Checkout webhook timeout gateway retries set proxy timeout 12000", "d4"),
            _node("dec5", "Checkout webhook timeout gateway retries bump proxy timeout 12000", "d5"),
            _node("orth1", "Settlement clearing queue replays envelopes for six hundred seconds", "o1"),
            _node("orth2", "Postgres replica lag triggers stale profile reads on standby pool", "o2"),
            _node("orth3", "TLS keepalive socket pool pins expired certificates across rotation", "o3"),
            _node("orth4", "Kafka poison pill triggers infinite deserialization retries", "o4"),
        ]
        # Connect decoys tightly together, and connect dec1 to the orthogonal clusters
        edges = [
            AssociativeEdge("d1", "d2", "associated_with"),
            AssociativeEdge("d1", "d3", "associated_with"),
            AssociativeEdge("d1", "d4", "associated_with"),
            AssociativeEdge("d1", "d5", "associated_with"),
            AssociativeEdge("d2", "d3", "associated_with"),
            AssociativeEdge("d3", "d4", "associated_with"),
            AssociativeEdge("d4", "d5", "associated_with"),
            AssociativeEdge("d1", "o1", "associated_with"),
            AssociativeEdge("d1", "o2", "associated_with"),
            AssociativeEdge("d1", "o3", "associated_with"),
            AssociativeEdge("o1", "o4", "associated_with"),
        ]

        res = compute_associative_field(query, nodes, edges, top_k=5)
        selected_ids = [c.node_id for c in res.orthogonal_clusters]
        decoy_selected = [nid for nid in selected_ids if nid.startswith("dec")]
        orth_selected = [nid for nid in selected_ids if nid.startswith("orth")]

        assert len(decoy_selected) <= 2
        assert len(orth_selected) >= 3
        assert res.repelled_redundant_count >= 3
        assert all(isinstance(c, AssociativeCluster) for c in res.orthogonal_clusters)

    def test_barbell_graph_fiedler_cut_and_negative_forman_curvature(self) -> None:
        # Two 5-cliques connected by a single bridge edge (a0 <-> b0)
        nodes = [
            _node(f"a{i}", f"Alpha payment gateway cluster node {i} timeout alert")
            for i in range(5)
        ] + [
            _node(f"b{i}", f"Beta ledger storage subsystem unit {i} journal archive")
            for i in range(5)
        ]
        edges: list[AssociativeEdge] = []
        for i in range(5):
            for j in range(i + 1, 5):
                edges.append(AssociativeEdge(f"a{i}", f"a{j}", "associated_with"))
                edges.append(AssociativeEdge(f"b{i}", f"b{j}", "associated_with"))
        edges.append(AssociativeEdge("a0", "b0", "associated_with"))

        res = compute_associative_field("alpha payment gateway timeout", nodes, edges, top_k=5, max_bridges=3)
        bridge_to_beta = [bp for bp in res.bridge_paths if bp.target_id.startswith("b")]
        assert bridge_to_beta, f"Expected bridge into beta community, got {res.bridge_paths}"
        top_b = bridge_to_beta[0]
        assert top_b.fiedler_cut is True
        assert top_b.forman_curvature < 0.0


class TestDualKernelParityAndScale:
    def test_dual_similarity_kernel_embeddings_vs_tfidf(self) -> None:
        query = "webhook timeout retries"
        nodes = [
            _node("a1", "Webhook timeout retries spike on edge proxy"),
            _node("a2", "Edge proxy logs webhook timeout errors"),
            _node("b1", "Clearing worker replays settlement envelopes"),
            _node("c1", "Debit ledger purges idempotency keys early"),
            _node("d1", "Container registry cleans untagged layers"),
            _node("d2", "Kubernetes etcd backup writes snapshots"),
            _node("d3", "CI pipeline runs ruff lint checks"),
        ]
        edges = [
            AssociativeEdge("a1", "a2", "associated_with"),
            AssociativeEdge("a1", "b1", "associated_with"),
            AssociativeEdge("b1", "c1", "associated_with"),
            AssociativeEdge("d1", "d2", "associated_with"),
            AssociativeEdge("d2", "d3", "associated_with"),
        ]

        # Deterministic unit vectors: query aligns with a1/a2; c1 is orthogonal in embedding space
        fake_vecs = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],  # query
                [0.98, 0.19, 0.0, 0.0],  # a1
                [0.95, 0.31, 0.0, 0.0],  # a2
                [0.10, 0.99, 0.0, 0.0],  # b1
                [0.0, 0.0, 1.0, 0.0],  # c1 (0 direct similarity to query)
                [0.0, 0.0, 0.0, 1.0],  # d1
                [0.0, 0.0, 0.0, 1.0],  # d2
                [0.0, 0.0, 0.0, 1.0],  # d3
            ],
            dtype=np.float64,
        )

        with patch("shared.embeddings.encode", return_value=fake_vecs):
            res_emb = compute_associative_field(query, nodes, edges)
        assert res_emb.degraded_reasons == []
        assert any(bp.target_id == "c1" for bp in res_emb.bridge_paths)

        with patch("shared.embeddings.encode", return_value=None):
            res_lex = compute_associative_field(query, nodes, edges)
        assert res_lex.degraded_reasons == ["model2vec_unavailable"]
        assert any(bp.target_id == "c1" for bp in res_lex.bridge_paths)

    def test_graph_size_cap_and_latency(self) -> None:
        nodes = [
            _node(f"n{i}", f"Operational telemetry event {i} cluster_group_{i % 20} metric_{i % 50}")
            for i in range(600)
        ]
        edges = [AssociativeEdge(f"n{i}", f"n{i + 1}", "associated_with") for i in range(0, 598, 3)]

        with patch("shared.embeddings.encode", return_value=None):
            res = compute_associative_field(
                "operational telemetry cluster_group_0 metric_0",
                nodes,
                edges,
                max_graph_nodes=500,
            )
        assert res.graph_nodes <= 500
        # 500-node Laplacian eigendecomposition runs ~90 ms on a typical CPU;
        # 500 ms catches O(N^3) regressions without flaking on slower/loaded hosts.
        assert res.compute_ms < 500.0
    def test_deterministic_render_impression(self) -> None:
        query = "webhook timeout retries"
        nodes = [
            _node("a1", "Webhook timeout retries hit gateway"),
            _node("a2", "Webhook timeout errors spike at edge"),
            _node("b1", "Clearing batch replays envelopes"),
            _node("c1", "Debit worker purges dedup_ledger idempotency keys"),
            _node("d1", "Unrelated DNS healthcheck note"),
            _node("d2", "Unrelated backup archive schedule"),
        ]
        edges = [
            AssociativeEdge("a1", "a2", "associated_with"),
            AssociativeEdge("a1", "b1", "associated_with"),
            AssociativeEdge("b1", "c1", "associated_with"),
        ]

        r1 = compute_associative_field(query, nodes, edges, include_impression=True)
        r2 = compute_associative_field(query, nodes, edges, include_impression=True)
        r_off = compute_associative_field(query, nodes, edges, include_impression=False)

        assert isinstance(r1.impression, str) and len(r1.impression) > 10
        assert r1.impression == r2.impression
        assert r_off.impression is None
        assert render_impression([], []) is None

    def test_fiedler_eigh_linalg_error_degrades_gracefully(self) -> None:
        nodes = [
            _node("a1", "Webhook timeout retries hit gateway"),
            _node("a2", "Webhook timeout errors spike at edge"),
            _node("b1", "Clearing batch replays envelopes"),
            _node("c1", "Debit worker purges dedup_ledger idempotency keys"),
            _node("d1", "Unrelated DNS healthcheck note"),
            _node("d2", "Unrelated backup archive schedule"),
        ]
        edges = [
            AssociativeEdge("a1", "a2", "associated_with"),
            AssociativeEdge("a1", "b1", "associated_with"),
            AssociativeEdge("b1", "c1", "associated_with"),
        ]
        with patch("numpy.linalg.eigh", side_effect=np.linalg.LinAlgError("no convergence")):
            res = compute_associative_field("webhook timeout retries", nodes, edges)
        assert res.cold_start_mode is False
        assert len(res.orthogonal_clusters) >= 1
        assert all(bp.fiedler_cut is False for bp in res.bridge_paths)
