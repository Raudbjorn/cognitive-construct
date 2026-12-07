"""Tests for the SQLite FTS5 observation index in the libsql memory client."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

_scripts_dir = Path(__file__).resolve().parent.parent / "scripts"
if str(_scripts_dir) not in sys.path:
    sys.path.insert(0, str(_scripts_dir))

from memory_libsql.client import MemoryClient, _sanitize_fts_query  # noqa: E402
from memory_libsql.types import Entity  # noqa: E402


def _client(tmp_path: Path) -> MemoryClient:
    return MemoryClient(url=f"file:{tmp_path / 'mem.db'}")


def _search(client: MemoryClient, query: str) -> list[str]:
    result = asyncio.run(client.search_entities(query))
    assert result.is_ok(), result.error.message if result.is_err() else ""
    return [e.name for e in result.value]


def _seed(client: MemoryClient) -> None:
    result = asyncio.run(client.create_entities([
        Entity(
            name="Kubernetes",
            entity_type="technology",
            observations=["Container orchestration platform"],
        ),
        Entity(
            name="Postgres",
            entity_type="database",
            observations=["Relational database with WAL journaling"],
        ),
    ]))
    assert result.is_ok()


class TestObservationFts:
    def test_full_text_match_on_observation_content(self, tmp_path: Path) -> None:
        client = _client(tmp_path)
        assert asyncio.run(client.initialize()).is_ok()
        _seed(client)
        # Token order reversed: LIKE's "%a%b%" pattern cannot match it, so a
        # hit proves the FTS5 index did the matching.
        assert "Postgres" in _search(client, "journaling WAL")
        assert "Kubernetes" in _search(client, "platform orchestration")

    def test_name_match_still_works(self, tmp_path: Path) -> None:
        client = _client(tmp_path)
        assert asyncio.run(client.initialize()).is_ok()
        _seed(client)
        assert "Kubernetes" in _search(client, "kubernetes")

    def test_no_match_returns_empty(self, tmp_path: Path) -> None:
        client = _client(tmp_path)
        assert asyncio.run(client.initialize()).is_ok()
        _seed(client)
        assert _search(client, "nonexistentterm") == []

    def test_deleting_an_entity_removes_it_from_the_index(self, tmp_path: Path) -> None:
        client = _client(tmp_path)
        assert asyncio.run(client.initialize()).is_ok()
        _seed(client)
        assert asyncio.run(client.delete_entity("Postgres")).is_ok()
        assert "Postgres" not in _search(client, "WAL journaling")

    def test_rows_predating_the_index_are_backfilled(self, tmp_path: Path) -> None:
        """A database that predates the FTS table gets its rows indexed on init."""
        client = _client(tmp_path)
        assert asyncio.run(client.initialize()).is_ok()
        _seed(client)
        # Simulate a database created before the index existed.
        for stmt in (
            "DROP TRIGGER IF EXISTS observations_ai",
            "DROP TRIGGER IF EXISTS observations_ad",
            "DROP TRIGGER IF EXISTS observations_au",
            "DROP TABLE IF EXISTS observations_fts",
        ):
            client._conn.execute(stmt)
        client._conn.commit()

        assert asyncio.run(client.initialize()).is_ok()
        assert "Postgres" in _search(client, "journaling WAL")

    def test_query_sanitizing_neutralizes_fts_syntax(self) -> None:
        assert _sanitize_fts_query('alpha" OR "x') == '"alpha" OR "OR" OR "x"'
        assert _sanitize_fts_query("!!!") == ""
        assert _sanitize_fts_query("") == ""

    def test_punctuation_query_does_not_raise(self, tmp_path: Path) -> None:
        client = _client(tmp_path)
        assert asyncio.run(client.initialize()).is_ok()
        _seed(client)
        assert _search(client, 'alpha" OR "x') is not None
