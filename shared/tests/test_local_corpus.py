"""Tests for the SQLite FTS5 local corpus in shared.state_store."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from shared.state_store import StateStore  # noqa: E402


class TestLocalCorpus:
    def _store(self, tmp_path: Path) -> StateStore:
        return StateStore(tmp_path / "state.db")

    def test_upsert_and_search(self, tmp_path: Path) -> None:
        store = self._store(tmp_path)
        store.upsert_local_document("/root", "a.py", "python", "A", "journal mode WAL", "sha1")
        store.upsert_local_document("/root", "b.py", "python", "B", "sqlite fts5 index", "sha2")

        hits = store.search_local_documents("journal")
        assert [h["path"] for h in hits] == ["a.py"]
        assert hits[0]["root"] == "/root"
        assert hits[0]["kind"] == "python"

    def test_reindexing_replaces_stale_index_rows(self, tmp_path: Path) -> None:
        """Re-indexing changed content must not leave the old token searchable."""
        store = self._store(tmp_path)
        store.upsert_local_document("/root", "a.py", "python", "A", "hello world", "sha1")
        assert len(store.search_local_documents("hello")) == 1

        store.upsert_local_document("/root", "a.py", "python", "A", "goodbye world", "sha2")
        assert len(store.search_local_documents("hello")) == 0
        assert len(store.search_local_documents("goodbye")) == 1

    def test_roots_listing_and_deletion(self, tmp_path: Path) -> None:
        store = self._store(tmp_path)
        store.upsert_local_document("/one", "a.py", "python", "A", "alpha", "sha1")
        store.upsert_local_document("/one", "b.py", "python", "B", "beta", "sha2")
        store.upsert_local_document("/two", "c.py", "python", "C", "gamma", "sha3")

        roots = {r["root"]: r for r in store.list_local_roots()}
        assert set(roots) == {"/one", "/two"}
        assert roots["/one"]["documents"] == 2
        assert roots["/one"]["last_indexed_at"]

        assert store.delete_local_root("/one") == 2
        assert {r["root"] for r in store.list_local_roots()} == {"/two"}
        assert len(store.search_local_documents("alpha")) == 0

    def test_search_can_be_scoped_to_a_root(self, tmp_path: Path) -> None:
        store = self._store(tmp_path)
        store.upsert_local_document("/one", "a.py", "python", "A", "shared token", "sha1")
        store.upsert_local_document("/two", "b.py", "python", "B", "shared token", "sha2")

        assert store.search_local_documents("shared", root="/one") != []
        assert store.search_local_documents("shared", root="/missing") == []

    def test_query_sanitizing_rejects_fts_syntax(self, tmp_path: Path) -> None:
        """Punctuation and FTS operators in a query must not reach the parser."""
        store = self._store(tmp_path)
        store.upsert_local_document("/root", "a.py", "python", "A", "alpha content", "sha1")

        # Every token is quoted, so an operator is a literal term and a stray
        # quote cannot close the phrase and inject syntax.
        assert store._sanitize_fts_query('alpha" OR "x') == '"alpha" OR "OR" OR "x"'
        assert store._sanitize_fts_query("NEAR(a b)") == '"NEAR" OR "a" OR "b"'
        assert store._sanitize_fts_query("!!!") == ""

        # A sanitized query still searches, and never raises.
        assert store.search_local_documents('alpha" OR "x') != []
        assert store.search_local_documents("NEAR(a b)") != []

    def test_empty_query_returns_nothing(self, tmp_path: Path) -> None:
        store = self._store(tmp_path)
        store.upsert_local_document("/root", "a.py", "python", "A", "alpha content", "sha1")
        assert store.search_local_documents("   ") == []
        assert store.search_local_documents("!!!") == []
