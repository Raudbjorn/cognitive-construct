"""Unit and integration tests for Inland Empire (v2.2.0)."""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

_scripts_dir = Path(__file__).resolve().parent.parent / "scripts"
_repo_root = _scripts_dir.parent.parent
if str(_scripts_dir) not in sys.path:
    sys.path.insert(0, str(_scripts_dir))
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

import inland_empire as ie


class TestClassificationAndParsing:
    def test_classify_context(self) -> None:
        assert ie.classify_memory("Currently debugging the webhook timeout") == ie.MemoryType.CONTEXT
        assert ie.classify_memory("Blocked on CI migration") == ie.MemoryType.CONTEXT

    def test_classify_pattern(self) -> None:
        assert ie.classify_memory("User prefers explicit error types") == ie.MemoryType.PATTERN
        assert ie.classify_memory("Flaky test keeps happening on Mondays") == ie.MemoryType.PATTERN

    def test_classify_fact_default(self) -> None:
        assert ie.classify_memory("Auth service runs on port 8080") == ie.MemoryType.FACT

    def test_parse_duration(self) -> None:
        assert ie.parse_duration("7d") == timedelta(days=7)
        assert ie.parse_duration("24h") == timedelta(hours=24)
        assert ie.parse_duration("30m") == timedelta(minutes=30)
        assert ie.parse_duration("60s") == timedelta(seconds=60)
        assert ie.parse_duration("invalid") is None

    def test_extract_surface_keywords_filters_stopwords(self) -> None:
        kws = ie._extract_surface_keywords("refactoring the payment module for retries")
        assert "the" not in kws
        assert "for" not in kws
        assert "refactoring" in kws
        assert "payment" in kws


@pytest.fixture
def empire(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("INLAND_EMPIRE_STATE_DIR", str(tmp_path))
    monkeypatch.delenv("LIBSQL_URL", raising=False)
    monkeypatch.delenv("LIBSQL_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("MEM0_API_KEY", raising=False)
    monkeypatch.delenv("INCEPTION_API_KEY", raising=False)
    monkeypatch.setenv("COGNITIVE_CONSTRUCT_STATE_DIR", str(tmp_path / "cc_state"))

    inst = ie.InlandEmpire()
    yield inst
    asyncio.run(inst.close())


class TestInlandEmpireEndToEnd:
    @pytest.mark.asyncio
    async def test_stats_uses_sqlite_fallback_and_stable_dir(
        self, empire: ie.InlandEmpire
    ) -> None:
        res = await empire.stats()
        assert res["status"] == "ok"
        assert res["result"]["version"] == ie.VERSION
        assert res["result"]["backends"]["graph"]["status"] == "available"
        assert res["result"]["backends"]["session"]["status"] == "available"
        assert res["result"]["backends"]["semantic"]["status"] == "disabled"
        assert res["result"]["backends"]["voice"]["status"] == "disabled"

    @pytest.mark.asyncio
    async def test_remember_and_consult_all_types(
        self, empire: ie.InlandEmpire
    ) -> None:
        r1 = await empire.remember("Auth service runs on port 8080")
        assert r1["status"] == "ok"
        assert r1["result"]["inferred_type"] == "fact"

        r2 = await empire.remember("Auth login prefers JWT tokens over cookies")
        assert r2["status"] == "ok"
        assert r2["result"]["inferred_type"] == "pattern"
        # Auto-linking should associate with the first auth fact in graph
        assert len(r2["result"].get("linked", [])) >= 1

        r3 = await empire.remember("Currently debugging auth token refresh")
        assert r3["status"] == "ok"
        assert r3["result"]["inferred_type"] == "context"

        consulted = await empire.consult("auth", depth=ie.SearchDepth.DEEP)
        assert consulted["status"] == "ok"
        expected_degraded = ie._embedding_degraded_reasons()
        assert consulted["result"]["degraded_reasons"] == expected_degraded
        assert consulted["result"]["partial"] is bool(expected_degraded)
        summaries = [item["summary"] for item in consulted["result"]["results"]]
        assert len(summaries) == 3
        # Results carry scores and are sorted descending
        scores = [item["score"] for item in consulted["result"]["results"]]
        assert scores == sorted(scores, reverse=True)

        # Verify consult flips partial/degraded_reasons accurately when embeddings are available
        with patch("shared.embeddings.is_embedding_model_available", return_value=True):
            healthy = await empire.consult("auth", depth=ie.SearchDepth.DEEP)
        assert healthy["result"]["partial"] is False
        assert healthy["result"]["degraded_reasons"] == []

        with patch("shared.embeddings.is_embedding_model_available", return_value=False):
            degraded = await empire.consult("auth", depth=ie.SearchDepth.DEEP)
        assert degraded["result"]["partial"] is True
        assert degraded["result"]["degraded_reasons"] == ["model2vec_unavailable"]
    @pytest.mark.asyncio
    async def test_remember_rejects_empty_input(self, empire: ie.InlandEmpire) -> None:
        res = await empire.remember("   ")
        assert res["status"] == "error"
        assert res["error"]["code"] == "EMPTY_INPUT"

    @pytest.mark.asyncio
    async def test_surface_ranks_and_supports_voice_mock(
        self, empire: ie.InlandEmpire
    ) -> None:
        await empire.remember("Payment webhook timeouts happen when retry backoff is missing")
        await empire.remember("User prefers explicit typed errors over bare exceptions")

        with patch.object(
            empire.voice, "generate", new_callable=AsyncMock, return_value="Silent boundaries bleed first."
        ):
            res = await empire.surface("refactoring payment webhook retries", voice_enabled=True)

        assert res["status"] == "ok"
        assocs = res["result"]["associations"]
        assert len(assocs) >= 1
        assert "payment webhook" in assocs[0]["summary"].lower()
        assert assocs[0]["relevance"] in ("high", "medium", "low")
        assert res["result"]["voice"] == "Silent boundaries bleed first."

    @pytest.mark.asyncio
    async def test_forget_dry_run_and_before_filter(
        self, empire: ie.InlandEmpire, tmp_path: Path
    ) -> None:
        await empire.remember("Auth service runs on port 8080")
        # Write an old context entry directly to test --before
        old_ts = (datetime.now(timezone.utc) - timedelta(days=10)).isoformat()
        new_ts = datetime.now(timezone.utc).isoformat()
        session_file = tmp_path / ie.SESSION_FILE
        session_file.write_text(
            json.dumps({"type": "context", "content": "old auth note", "timestamp": old_ts}) + "\n"
            + json.dumps({"type": "context", "content": "fresh auth note", "timestamp": new_ts}) + "\n",
            encoding="utf-8",
        )

        preview = await empire.forget(
            memory_type=ie.MemoryType.CONTEXT, before="7d", dry_run=True
        )
        assert preview["status"] == "ok"
        assert preview["result"]["dry_run"] is True
        assert preview["result"]["count"] == 1
        assert preview["result"]["would_delete"][0]["summary"] == "old auth note"

        deleted = await empire.forget(memory_type=ie.MemoryType.CONTEXT, before="7d")
        assert deleted["status"] == "ok"
        assert deleted["result"]["deleted"] == 1

        remaining = await empire.consult("auth", memory_type=ie.MemoryType.CONTEXT)
        assert len(remaining["result"]["results"]) == 1
        assert remaining["result"]["results"][0]["summary"] == "fresh auth note"

    @pytest.mark.asyncio
    async def test_forget_multiword_query_is_selective(
        self, empire: ie.InlandEmpire
    ) -> None:
        await empire.remember("Alice production password is xyz", memory_type=ie.MemoryType.FACT)
        await empire.remember("Bob production password is abc", memory_type=ie.MemoryType.FACT)
        await empire.remember("Alice prefers dark mode", memory_type=ie.MemoryType.FACT)

        deleted = await empire.forget("Alice password", memory_type=ie.MemoryType.FACT)
        assert deleted["status"] == "ok"
        assert deleted["result"]["deleted"] == 1

        bob = await empire.consult("Bob production password", memory_type=ie.MemoryType.FACT)
        assert any("Bob production password" in r["summary"] for r in bob["result"]["results"])
        alice_theme = await empire.consult("dark mode", memory_type=ie.MemoryType.FACT)
        assert any("Alice prefers dark mode" in r["summary"] for r in alice_theme["result"]["results"])

    @pytest.mark.asyncio
    async def test_fts_search_deduplicates_entities_before_limit(
        self, tmp_path: Path
    ) -> None:
        from memory_libsql.client import MemoryClient
        from memory_libsql.types import Entity

        client = MemoryClient(url=f"file:{tmp_path / 'dedup.db'}")
        assert (await client.initialize()).is_ok()
        await client.create_entities([
            Entity(name="alpha_ent", entity_type="fact", observations=["alpha one", "alpha two", "alpha three"]),
            Entity(name="beta_ent", entity_type="fact", observations=["alpha beta"]),
            Entity(name="gamma_ent", entity_type="fact", observations=["alpha gamma"]),
        ])
        res = await client.search_entities("alpha gamma", limit=3)
        await client.close()
        assert res.is_ok()
        names = {e.name for e in res.value}
        assert names == {"alpha_ent", "beta_ent", "gamma_ent"}
