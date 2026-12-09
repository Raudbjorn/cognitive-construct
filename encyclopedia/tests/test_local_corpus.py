"""Tests for Encyclopedia SQLite FTS5 local_corpus indexing, pruning, Unicode, and case-sensitive dedup."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_ENC_SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
_REPO_ROOT = _ENC_SCRIPTS.parent.parent
for _p in (str(_REPO_ROOT), str(_ENC_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load_encyclopedia():
    spec = importlib.util.spec_from_file_location("_test_enc_mod", _ENC_SCRIPTS / "encyclopedia.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_test_enc_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


_enc = _load_encyclopedia()


class TestLocalCorpusHardening:
    def test_absolute_paths_do_not_collide_across_roots(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from shared.state_store import StateStore

        StateStore.reset()
        monkeypatch.setenv("COGNITIVE_CONSTRUCT_STATE_DIR", str(tmp_path / "state"))

        repo_a = tmp_path / "repo_a"
        repo_b = tmp_path / "repo_b"
        repo_a.mkdir()
        repo_b.mkdir()
        (repo_a / "README.md").write_text("Alpha telemetry protocol documentation", encoding="utf-8")
        (repo_b / "README.md").write_text("Beta billing architecture documentation", encoding="utf-8")

        # Index via relative paths from tmp_path so collision would occur if not resolved
        monkeypatch.chdir(tmp_path)
        _enc.index_local_directory(Path("repo_a"))
        _enc.index_local_directory(Path("repo_b"))

        store = StateStore.get_instance()
        hits_a = store.search_local_documents("Alpha telemetry", root=str(repo_a.resolve()))
        hits_b = store.search_local_documents("Beta billing", root=str(repo_b.resolve()))
        assert len(hits_a) == 1
        assert len(hits_b) == 1
        assert hits_a[0]["path"] == str((repo_a / "README.md").resolve())
        assert hits_b[0]["path"] == str((repo_b / "README.md").resolve())
        StateStore.reset()

    def test_normal_reindex_prunes_deleted_files(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from shared.state_store import StateStore

        StateStore.reset()
        monkeypatch.setenv("COGNITIVE_CONSTRUCT_STATE_DIR", str(tmp_path / "state"))

        repo = tmp_path / "repo"
        repo.mkdir()
        keep = repo / "keep.py"
        gone = repo / "gone.py"
        keep.write_text("def survivor():\n    return 'alive'\n", encoding="utf-8")
        gone.write_text("def phantom_token_xyz():\n    return 'deleted'\n", encoding="utf-8")

        _enc.index_local_directory(repo)
        store = StateStore.get_instance()
        assert len(store.search_local_documents("phantom_token_xyz")) == 1

        gone.unlink()
        summary = _enc.index_local_directory(repo, force=False)
        assert summary["pruned"] == 1
        assert store.search_local_documents("phantom_token_xyz") == []
        assert len(store.search_local_documents("survivor")) == 1
        StateStore.reset()

    def test_unicode_fts_query_returns_non_latin_matches(self, tmp_path: Path) -> None:
        from shared.state_store import StateStore

        store = StateStore(tmp_path / "state.db")
        store.upsert_local_document(
            root=str(tmp_path),
            path=str(tmp_path / "ru.md"),
            kind="md",
            title="ru.md",
            content="Настройка сервера и конфигурации базы данных",
            sha256="abc",
        )
        hits = store.search_local_documents("Настройка")
        assert len(hits) == 1
        assert hits[0]["title"] == "ru.md"

    @pytest.mark.asyncio
    async def test_rrf_dedup_preserves_case_sensitive_local_paths(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from shared.state_store import StateStore

        StateStore.reset()
        monkeypatch.setenv("COGNITIVE_CONSTRUCT_STATE_DIR", str(tmp_path / "state"))
        monkeypatch.setattr(_enc, "_get_semantic_cache", lambda: None)
        repo = tmp_path / "case_repo"
        repo.mkdir()
        (repo / "Foo.py").write_text("def upper_case_marker():\n    return 'case_shared_token'\n", encoding="utf-8")
        (repo / "foo.py").write_text("def lower_case_marker():\n    return 'case_shared_token'\n", encoding="utf-8")
        _enc.index_local_directory(repo)

        res = await _enc.execute_search(
            "case_shared_token",
            sources=["local_corpus"],
            limit=5,
        )
        urls = {r["url"] for r in res["results"]}
        assert str((repo / "Foo.py").resolve()) in urls
        assert str((repo / "foo.py").resolve()) in urls
        StateStore.reset()

    @pytest.mark.asyncio
    async def test_repo_hint_scopes_local_corpus_to_matching_root(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from shared.state_store import StateStore

        StateStore.reset()
        monkeypatch.setenv("COGNITIVE_CONSTRUCT_STATE_DIR", str(tmp_path / "state"))
        monkeypatch.setattr(_enc, "_get_semantic_cache", lambda: None)
        repo_a = tmp_path / "owner" / "alpha"
        repo_b = tmp_path / "owner" / "beta"
        repo_a.mkdir(parents=True)
        repo_b.mkdir(parents=True)
        (repo_a / "a.py").write_text("def a_fn():\n    return 'florp_unique_token'\n", encoding="utf-8")
        (repo_b / "b.py").write_text("def b_fn():\n    return 'florp_unique_token'\n", encoding="utf-8")
        _enc.index_local_directory(repo_a)
        _enc.index_local_directory(repo_b)

        res_a = await _enc.execute_search(
            "repo:owner/alpha florp_unique_token",
            sources=["local_corpus"],
            limit=5,
        )
        urls_a = [r["url"] for r in res_a["results"]]
        assert urls_a == [str((repo_a / "a.py").resolve())]

        res_b = await _enc.execute_search(
            "repo:owner/beta florp_unique_token",
            sources=["local_corpus"],
            limit=5,
        )
        urls_b = [r["url"] for r in res_b["results"]]
        assert urls_b == [str((repo_b / "b.py").resolve())]
        # Single-component repo:name hint must also scope cleanly without leaking other repos
        res_single = await _enc.execute_search(
            "repo:alpha florp_unique_token",
            sources=["local_corpus"],
            limit=5,
        )
        assert [r["url"] for r in res_single["results"]] == [str((repo_a / "a.py").resolve())]

        # Direct helper strips optional repo: prefix
        assert _enc._resolve_local_corpus_roots("repo:owner/alpha") == [str(repo_a.resolve())]

        # Semantic cache must NOT cross-contaminate different repo scopes on identical cleaned query
        seen_cache_types: list[str] = []

        class _StubCache:
            def __init__(self) -> None:
                self._store: dict[tuple[str, str], list[dict]] = {}

            def check(self, q: str, qt: str):
                seen_cache_types.append(qt)
                return self._store.get((q, qt))

            def store(self, q: str, qt: str, results: list[dict], sources: list[str]) -> None:
                self._store[(q, qt)] = results

        stub_cache = _StubCache()
        monkeypatch.setattr(_enc, "_get_semantic_cache", lambda: stub_cache)
        cached_a = await _enc.execute_search("repo:owner/alpha florp_unique_token", sources=["local_corpus"], limit=5)
        cached_b = await _enc.execute_search("repo:owner/beta florp_unique_token", sources=["local_corpus"], limit=5)
        assert [r["url"] for r in cached_a["results"]] == [str((repo_a / "a.py").resolve())]
        assert [r["url"] for r in cached_b["results"]] == [str((repo_b / "b.py").resolve())]
        assert seen_cache_types[0] != seen_cache_types[1]
        stored_types = {qt for _, qt in stub_cache._store}
        assert len(stored_types) == 2
        assert any("owner/alpha" in qt for qt in stored_types)
        assert any("owner/beta" in qt for qt in stored_types)

        # URL ports (http://repo:8080) and incomplete hints (repo:owner/) must NOT match
        assert _enc.extract_repo_hint("http://repo:8080 endpoint")[0] is None
        assert _enc.extract_repo_hint("repo:owner/ florp")[0] is None

        # Unindexed repository hints return [] and must NOT trip the local_corpus circuit breaker
        for _ in range(4):
            res_missing = await _enc.execute_search(
                "repo:owner/nonexistent florp_unique_token",
                sources=["local_corpus"],
                limit=5,
            )
            assert res_missing.get("results", []) == []
        res_after = await _enc.execute_search(
            "repo:owner/alpha florp_unique_token",
            sources=["local_corpus"],
            limit=5,
        )
        assert [r["url"] for r in res_after["results"]] == [str((repo_a / "a.py").resolve())]
        StateStore.reset()
