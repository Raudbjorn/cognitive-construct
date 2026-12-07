"""Tests for shared.state_store and Phase 2 shared substrate fixes."""

from __future__ import annotations

import sys
from pathlib import Path
from uuid import uuid4

import pytest

from shared.events import EventType, create_event
from shared.fusion import RRFConfig, RRFEngine, RankedItem
from shared.membrane import get_membrane
from shared.state_store import StateStore, publish_event


class TestStateStore:
    def test_source_health_roundtrip(self, tmp_path: Path) -> None:
        db = tmp_path / "state.db"
        store1 = StateStore(db)
        store1.save_source_health(
            "exa",
            consecutive_failures=3,
            last_failure_at=1000.0,
            last_success_at=900.0,
            circuit_opened_at=1000.0,
            total_queries=5,
            total_failures=3,
            latency_sum=400.0,
            latency_count=2,
        )

        # Fresh instance simulates a new CLI process
        store2 = StateStore(db)
        rows = store2.load_all_source_health()
        assert "exa" in rows
        assert rows["exa"]["consecutive_failures"] == 3
        assert rows["exa"]["circuit_opened_at"] == 1000.0
        assert rows["exa"]["total_queries"] == 5

    def test_profiler_samples_window_pruning(self, tmp_path: Path) -> None:
        db = tmp_path / "state.db"
        store = StateStore(db)
        for i in range(10):
            store.record_profiler_sample(
                "exa",
                "library_docs",
                result_count=i,
                latency_ms=100.0 + i,
                window_size=5,
            )

        store2 = StateStore(db)
        samples = store2.load_profiler_samples(window_size=5)
        items = samples[("exa", "library_docs")]
        assert len(items) == 5
        assert [s["result_count"] for s in items] == [5, 6, 7, 8, 9]

    def test_feedback_signals_roundtrip(self, tmp_path: Path) -> None:
        db = tmp_path / "state.db"
        store = StateStore(db)
        store.record_feedback_signal(
            {
                "event_id": str(uuid4()),
                "signal_type": "useful",
                "source": "code_edit",
                "weight": 1.0,
                "context": {"plan_id": "plan-1"},
                "timestamp": "2026-12-06T00:00:00+00:00",
            }
        )

        store2 = StateStore(db)
        loaded = store2.load_feedback_signals()
        assert len(loaded) == 1
        assert loaded[0]["source"] == "code_edit"
        assert loaded[0]["signal_type"] == "useful"

    def test_events_blackboard_and_membrane(self, tmp_path: Path) -> None:
        db = tmp_path / "state.db"
        store = StateStore(db)
        membrane = get_membrane("encyclopedia")

        allowed = create_event(
            event_type=EventType.ENCYCLOPEDIA_SOURCE_DEGRADED,
            source_skill="encyclopedia",
            payload={"source": "exa"},
        )
        assert publish_event(allowed, membrane=membrane, store=store) is True

        disallowed = create_event(
            event_type=EventType.ACTION_COMPLETED,
            source_skill="encyclopedia",
            payload={},
        )
        assert publish_event(disallowed, membrane=membrane, store=store) is False

        events = store.query_events(source_skill="encyclopedia")
        assert len(events) == 1
        assert events[0]["event_type"] == EventType.ENCYCLOPEDIA_SOURCE_DEGRADED.value


class TestSharedFixes:
    def test_rrf_does_not_double_count_same_source_duplicates(self) -> None:
        engine = RRFEngine(RRFConfig(k=60, normalize_scores=False))
        items = [
            RankedItem(item={"url": "https://a.com"}, rank=0, source="exa"),
            RankedItem(item={"url": "https://a.com"}, rank=1, source="exa"),
        ]
        fused = engine.fuse([(1.0, items)], key_fn=lambda x: x["url"])
        assert len(fused) == 1
        assert fused[0].source_count == 1
        assert fused[0].score == pytest.approx(1.0 / 61.0)

    def test_health_registry_persists_across_instances(self, tmp_path: Path) -> None:
        enc_scripts = str(Path(__file__).resolve().parents[2] / "encyclopedia" / "scripts")
        if enc_scripts not in sys.path:
            sys.path.insert(0, enc_scripts)
        from source_health import HealthRegistry, HealthState

        db = tmp_path / "health.db"
        r1 = HealthRegistry(failure_threshold=3, cooldown=60.0, db_path=db)
        r1.record_failure("exa")
        r1.record_failure("exa")
        r1.record_failure("exa")
        assert not r1.is_available("exa")

        # Separate instance simulating next CLI call
        r2 = HealthRegistry(failure_threshold=3, cooldown=60.0, db_path=db)
        assert not r2.is_available("exa")
        assert r2.get_status("exa").status == HealthState.CIRCUIT_OPEN.value
