"""Regression tests for PR #12 review findings across Volition modules."""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

_VOLITION_SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
_REPO_ROOT = _VOLITION_SCRIPTS.parent.parent
for _p in (str(_REPO_ROOT), str(_VOLITION_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, _VOLITION_SCRIPTS / filename)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_handlers = _load("_pr12_handlers", "handlers.py")
_planner = _load("_pr12_planner", "planner.py")
_commitments = _load("_pr12_commitments", "commitments.py")
_preflight = _load("_pr12_preflight", "preflight.py")
_classify = _load("_pr12_classify", "classify.py")
_executor = _load("_pr12_executor", "executor.py")
_recovery = _load("_pr12_recovery", "recovery.py")
_volition = _load("_pr12_volition", "volition.py")

# Share the same handler registry across dynamically loaded modules
_commitments.get_handler = _handlers.get_handler
_executor.get_handler = _handlers.get_handler
_recovery.get_handler = _handlers.get_handler


def _make_plan(*steps, plan_id: str = "pr12-plan") -> Any:
    return _planner.ActionPlan(
        plan_id=plan_id,
        original_action="test action",
        steps=list(steps),
    )


class TestCommitmentsAndPreflight:
    def test_no_network_commitment_blocks_llm_call(self) -> None:
        _handlers.register_defaults()
        cmt = _commitments.Commitment(
            id="cmt-airgap",
            goal="Offline only",
            allow_external_network=False,
        )
        violations = _commitments.check_step_against_commitments(
            "llm_call", "summarize notes", {}, [cmt]
        )
        assert len(violations) == 1
        assert "llm_call" in violations[0]["reason"]

    def test_information_flow_propagates_in_topological_order(self) -> None:
        # Consumer step appears BEFORE producer step in plan.steps list order
        consumer = _planner.PlanStep(
            step_id="step_2",
            handler="web_search",
            action="search docs for $step_1.output",
            inputs={"query": "$step_1.output"},
            depends_on=["step_1"],
        )
        producer = _planner.PlanStep(
            step_id="step_1",
            handler="code_edit",
            action="read .env.local credentials",
            inputs={"file": ".env.local"},
            depends_on=[],
        )
        plan = _make_plan(consumer, producer)
        res = _preflight.pass_information_flow(plan)
        assert res.status == "flagged"
        assert any(
            f.type == "sensitive_data_egress" and f.step_id == "step_2"
            for f in res.flags
        )

    def test_mined_skill_prototypes_without_registered_dispatch_do_not_win(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _handlers.clear_registry()
        _handlers.register_defaults()
        monkeypatch.setenv("VOLITION_MINE_SKILLS", "1")
        cls = _classify.classify_intent("search docs with encyclopedia", use_feedback=False)
        assert not cls.selected.startswith("skill:")


class TestAstDocstringAndSymbolExtraction:
    def test_extract_symbol_resolves_bare_lowercase_identifier(self, tmp_path: Path) -> None:
        (tmp_path / "app.py").write_text("def main():\n    return 0\n", encoding="utf-8")
        assert _volition._extract_symbol_from_action("refactor main", str(tmp_path)) == "main"

    def test_locate_symbol_skips_dangling_python_symlink(self, tmp_path: Path) -> None:
        (tmp_path / "00_broken.py").symlink_to(tmp_path / "does_not_exist.py")
        (tmp_path / "zz_app.py").write_text("def target_fn():\n    return 1\n", encoding="utf-8")
        loc = _volition._locate_symbol_in_project("target_fn", str(tmp_path))
        assert loc is not None
        assert loc["file"] == "zz_app.py"

    def test_insert_docstring_before_decorated_first_class_member(self) -> None:
        src = (
            "class Service:\n"
            "    @staticmethod\n"
            "    def ping():\n"
            "        return 'ok'\n"
        )
        lines = src.splitlines()
        loc = {"start_line": 1, "end_line": 4}
        updated = _volition._docstring_new_lines(lines, loc, "Service wrapper.")
        assert updated is not None
        code = "\n".join(updated)
        ast.parse(code)
        assert updated[1] == '    """Service wrapper."""'
        assert updated[2] == "    @staticmethod"

    def test_replace_inline_docstring_preserves_def_header(self) -> None:
        src = 'def foo(): """Old doc."""\n'
        lines = src.splitlines()
        loc = {"start_line": 1, "end_line": 1}
        updated = _volition._docstring_new_lines(lines, loc, "New doc.")
        assert updated is not None
        code = "\n".join(updated)
        tree = ast.parse(code)
        fn = tree.body[0]
        assert isinstance(fn, ast.FunctionDef)
        assert fn.name == "foo"
        assert ast.get_docstring(fn) == "New doc."

    def test_replace_body_docstring_preserves_same_line_trailing_statement(self) -> None:
        src = 'def foo():\n    """Old doc."""; return 42\n'
        lines = src.splitlines()
        loc = {"start_line": 1, "end_line": 2}
        updated = _volition._docstring_new_lines(lines, loc, "New doc.")
        assert updated is not None
        code = "\n".join(updated)
        ns: dict[str, Any] = {}
        exec(compile(code, "<test>", "exec"), ns)
        assert ns["foo"].__doc__ == "New doc."
        assert ns["foo"]() == 42

    def test_replace_non_ascii_body_docstring_preserves_trailing_statement(self) -> None:
        src = 'def foo():\n    """Документация"""; return 42\n'
        lines = src.splitlines()
        loc = {"start_line": 1, "end_line": 2}
        updated = _volition._docstring_new_lines(lines, loc, "New doc.")
        assert updated is not None
        code = "\n".join(updated)
        ns: dict[str, Any] = {}
        exec(compile(code, "<test>", "exec"), ns)
        assert ns["foo"].__doc__ == "New doc."
        assert ns["foo"]() == 42

    def test_multiline_docstring_diff_splits_physical_lines(self) -> None:
        for label, src, loc in [
            ("insert", "def bar():\n    return 1\n", {"start_line": 1, "end_line": 2}),
            ("replace", 'def bar():\n    """Old."""\n    return 1\n', {"start_line": 1, "end_line": 3}),
        ]:
            lines = src.splitlines()
            new_lines = _volition._docstring_new_lines(lines, loc, "First line.\nSecond line.")
            assert new_lines is not None, label
            assert all("\n" not in ln for ln in new_lines), label
            diff = _volition._docstring_diff(lines, loc, "First line.\nSecond line.", "bar.py")
            assert diff is not None
            added = [ln for ln in diff.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
            assert any(ln == '+    """First line.' for ln in added), added
            assert any(ln == '+    Second line."""' for ln in added), added
            tree = ast.parse("\n".join(new_lines))
            assert ast.get_docstring(tree.body[0]) == "First line.\nSecond line."

    def test_docstring_replacement_escapes_backslashes_and_quotes(self) -> None:
        src = 'def load():\n    """Old."""\n    return 1\n'
        lines = src.splitlines()
        loc = {"start_line": 1, "end_line": 3}
        for sample in (
            r"Read C:\users\file",
            r"Keep literal \n and \t escapes",
            "Ends with backslash\\",
            'Ends with quote"',
            'Contains """ and \'\'\' together',
            'Contains \'\'\' and ends with """',
            'Contains """ and ends with \'\'\'',
            'Contains \'\'\' and ends with """"',
        ):
            updated = _volition._docstring_new_lines(lines, loc, sample)
            assert updated is not None
            tree = ast.parse("\n".join(updated))
            assert ast.get_docstring(tree.body[0]) == sample

    def test_unicode_subjects_pass_information_completeness(self) -> None:
        jp = _classify.assess_information_completeness("llm_call", "explain 日本語")
        ru = _classify.assess_information_completeness("web_search", "search Настройка сервера")
        assert jp.info_complete is True
        assert ru.info_complete is True


class TestExecutorAndRecoveryHardening:
    def test_compute_effect_id_incorporates_inputs(self) -> None:
        s1 = _planner.PlanStep(step_id="s1", handler="code_edit", action="edit", inputs={"target_path": "a.py"})
        s2 = _planner.PlanStep(step_id="s1", handler="code_edit", action="edit", inputs={"target_path": "b.py"})
        assert _executor.compute_effect_id("p1", s1) != _executor.compute_effect_id("p1", s2)

    @pytest.mark.asyncio
    async def test_expected_pre_hash_rejects_missing_target_file(self, tmp_path: Path) -> None:
        _handlers.clear_registry()
        _handlers.register_defaults()
        called = 0

        async def _dispatch(action: str, inputs: dict[str, Any]) -> dict[str, Any]:
            nonlocal called
            called += 1
            return {"status": "success"}

        _handlers.get_handler("code_edit").dispatch_fn = _dispatch
        missing = tmp_path / "deleted.py"
        plan = _make_plan(
            _planner.PlanStep(
                step_id="s1",
                handler="code_edit",
                action="edit missing",
                inputs={"target_path": str(missing), "expected_pre_hash": "deadbeef12345678"},
            ),
            plan_id="missing-target-plan",
        )
        outcomes = await _executor.execute_plan(plan, db_path=tmp_path / "state.db")
        assert called == 0
        assert outcomes[0].status == "error"
        assert outcomes[0].data.get("code") == "STALE_STATE_CONFLICT"

    @pytest.mark.asyncio
    async def test_pending_irreversible_effect_refuses_blind_redispatch(self, tmp_path: Path) -> None:
        from shared.state_store import StateStore

        _handlers.clear_registry()
        _handlers.register_defaults()
        called = 0

        async def _dispatch(action: str, inputs: dict[str, Any]) -> dict[str, Any]:
            nonlocal called
            called += 1
            return {"status": "success"}

        _handlers.get_handler("security").dispatch_fn = _dispatch
        db = tmp_path / "state.db"
        step = _planner.PlanStep(step_id="s1", handler="security", action="scan 1.2.3.4")
        plan = _make_plan(step, plan_id="pending-irrev")
        eff = _executor.compute_effect_id(plan.plan_id, step)
        StateStore(db).record_step_execution({
            "effect_id": eff,
            "plan_id": plan.plan_id,
            "step_id": step.step_id,
            "handler": "security",
            "action": step.action,
            "status": "pending",
            "committed": False,
            "postcondition_ok": False,
            "taint_flagged": False,
            "duration_ms": 0,
            "output_summary": "",
            "updated_at": "2026-12-08T00:00:00Z",
        })
        outcomes = await _executor.execute_plan(plan, persist_effects=True, db_path=db)
        assert called == 0
        assert outcomes[0].status == "error"
        assert outcomes[0].data.get("code") == "PENDING_IRREVERSIBLE_EFFECT"

        # Repeated resume must STILL refuse because the pending ledger row was preserved
        outcomes2 = await _executor.execute_plan(plan, persist_effects=True, db_path=db)
        assert called == 0
        assert outcomes2[0].status == "error"
        assert outcomes2[0].data.get("code") == "PENDING_IRREVERSIBLE_EFFECT"
        assert StateStore(db).get_step_execution(eff)["status"] == "pending"

    def test_concurrent_workers_claim_pending_irreversible_effect_atomically(
        self, tmp_path: Path
    ) -> None:
        import asyncio
        import threading

        _handlers.clear_registry()
        _handlers.register_defaults()
        entered = threading.Event()
        release = threading.Event()
        dispatches = 0
        lock = threading.Lock()

        async def _slow_security(action: str, inputs: dict[str, Any]) -> dict[str, Any]:
            nonlocal dispatches
            with lock:
                dispatches += 1
            entered.set()
            release.wait(timeout=5.0)
            return {"status": "success", "summary": "scanned once"}

        _handlers.get_handler("security").dispatch_fn = _slow_security
        db = tmp_path / "race.db"
        plan = _make_plan(
            _planner.PlanStep(step_id="s1", handler="security", action="scan 1.2.3.4"),
            plan_id="atomic-claim-race",
        )
        results: list[list[Any]] = []

        def _worker(wait_for_first: bool) -> None:
            if wait_for_first:
                assert entered.wait(timeout=5.0)
            out = asyncio.run(_executor.execute_plan(plan, persist_effects=True, db_path=db))
            with lock:
                results.append(out)
            if wait_for_first:
                release.set()

        t1 = threading.Thread(target=_worker, args=(False,))
        t2 = threading.Thread(target=_worker, args=(True,))
        t1.start()
        t2.start()
        t1.join(timeout=10.0)
        t2.join(timeout=10.0)

        assert dispatches == 1
        assert len(results) == 2
        statuses = sorted(r[0].status for r in results)
        assert statuses == ["error", "success"]
        err_out = next(r[0] for r in results if r[0].status == "error")
        assert err_out.data.get("code") == "PENDING_IRREVERSIBLE_EFFECT"

    @pytest.mark.asyncio
    async def test_interrupted_pending_reversible_step_resumes_cleanly(
        self, tmp_path: Path
    ) -> None:
        from shared.state_store import StateStore

        _handlers.clear_registry()
        _handlers.register_defaults()
        called = 0

        async def _edit(action: str, inputs: dict[str, Any]) -> dict[str, Any]:
            nonlocal called
            called += 1
            return {"status": "success", "summary": "recovered edit"}

        _handlers.get_handler("code_edit").dispatch_fn = _edit
        db = tmp_path / "state.db"
        step = _planner.PlanStep(step_id="s1", handler="code_edit", action="edit mod.py")
        plan = _make_plan(step, plan_id="pending-reversible")
        eff = _executor.compute_effect_id(plan.plan_id, step)
        StateStore(db).record_step_execution({
            "effect_id": eff,
            "plan_id": plan.plan_id,
            "step_id": step.step_id,
            "handler": "code_edit",
            "action": step.action,
            "status": "pending",
            "committed": False,
            "postcondition_ok": False,
            "taint_flagged": False,
            "duration_ms": 0,
            "output_summary": "",
            "updated_at": "2026-12-08T00:00:00Z",
        })
        outcomes = await _executor.execute_plan(plan, persist_effects=True, db_path=db)
        assert called == 1
        assert outcomes[0].status == "success"
        assert StateStore(db).get_step_execution(eff)["committed"] is True

    def test_simultaneous_barrier_claim_grants_exactly_one_worker(
        self, tmp_path: Path
    ) -> None:
        import threading
        from shared.state_store import StateStore

        db = tmp_path / "barrier.db"
        # Initialize schema before launching contenders
        StateStore(db)
        n_workers = 6
        barrier = threading.Barrier(n_workers)
        outcomes: list[tuple[bool, dict[str, Any] | None]] = []
        lock = threading.Lock()

        def _contender(idx: int) -> None:
            store = StateStore(db)
            record = {
                "effect_id": "barrier-eff-1",
                "plan_id": "barrier-plan",
                "step_id": "s1",
                "handler": "security",
                "action": f"scan-{idx}",
                "pre_state_hash": None,
                "updated_at": "2026-12-09T00:00:00Z",
            }
            barrier.wait(timeout=5.0)
            res = store.claim_step_execution(record, allow_claim=True, block_pending=True)
            with lock:
                outcomes.append(res)

        threads = [threading.Thread(target=_contender, args=(i,)) for i in range(n_workers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)

        winners = [o for o in outcomes if o[0] is True]
        losers = [o for o in outcomes if o[0] is False]
        assert len(winners) == 1
        assert len(losers) == n_workers - 1
        assert all(existing is not None and existing["status"] == "pending" for _, existing in losers)

    @pytest.mark.asyncio
    async def test_ledger_lock_contention_returns_graceful_error_outcome(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import sqlite3
        from shared.state_store import StateStore

        _handlers.clear_registry()
        _handlers.register_defaults()
        called = 0

        async def _dispatch(action: str, inputs: dict[str, Any]) -> dict[str, Any]:
            nonlocal called
            called += 1
            return {"status": "success"}

        _handlers.get_handler("code_edit").dispatch_fn = _dispatch
        db = tmp_path / "locked.db"
        StateStore(db)

        def _locked(*args: Any, **kwargs: Any) -> Any:
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(StateStore, "claim_step_execution", _locked)
        plan = _make_plan(
            _planner.PlanStep(step_id="s1", handler="code_edit", action="edit mod.py"),
            plan_id="locked-plan",
        )
        outcomes = await _executor.execute_plan(
            plan, persist_effects=True, db_path=db, recovery_budget=2
        )
        assert called == 0
        assert outcomes[0].status == "error"
        assert outcomes[0].data.get("code") == "LEDGER_CONTENTION"

        # Non-lock OperationalError must classify as LEDGER_ERROR rather than LEDGER_CONTENTION
        def _corrupt(*args: Any, **kwargs: Any) -> Any:
            raise sqlite3.OperationalError("no such table: step_executions")

        monkeypatch.setattr(StateStore, "claim_step_execution", _corrupt)
        outcomes_err = await _executor.execute_plan(
            plan, persist_effects=True, db_path=db, recovery_budget=2
        )
        assert called == 0
        assert outcomes_err[0].status == "error"
        assert outcomes_err[0].data.get("code") == "LEDGER_ERROR"

    @pytest.mark.asyncio
    async def test_idempotent_replay_restores_output_and_checks_live_post_state(
        self, tmp_path: Path
    ) -> None:
        _handlers.clear_registry()
        _handlers.register_defaults()
        target = tmp_path / "mod.py"
        target.write_text("x = 1\n", encoding="utf-8")
        calls = {"s1": 0, "s2": 0}
        seen_by_s2: list[Any] = []

        async def _edit(action: str, inputs: dict[str, Any]) -> dict[str, Any]:
            calls["s1"] += 1
            target.write_text("x = 2\n", encoding="utf-8")
            return {"status": "success", "summary": "updated x", "token": "v2"}

        async def _llm(action: str, inputs: dict[str, Any]) -> dict[str, Any]:
            calls["s2"] += 1
            seen_by_s2.append(inputs.get("prev"))
            if calls["s2"] == 1:
                return {"status": "error", "message": "transient"}
            return {"status": "success", "summary": "done"}

        _handlers.get_handler("code_edit").dispatch_fn = _edit
        _handlers.get_handler("llm_call").dispatch_fn = _llm
        db = tmp_path / "state.db"
        plan = _make_plan(
            _planner.PlanStep(
                step_id="s1",
                handler="code_edit",
                action="edit mod.py",
                inputs={"target_path": str(target)},
            ),
            _planner.PlanStep(
                step_id="s2",
                handler="llm_call",
                action="verify",
                inputs={"prev": "s1.output"},
                depends_on=["s1"],
            ),
            plan_id="resume-plan",
        )
        first = await _executor.execute_plan(plan, persist_effects=True, db_path=db)
        assert first[0].status == "success" and first[1].status == "error"

        # Second run replays s1 with full restored `token` so s2 receives "v2" and commits
        second = await _executor.execute_plan(plan, persist_effects=True, db_path=db)
        assert calls["s1"] == 1
        assert calls["s2"] == 2
        assert second[0].data.get("idempotent_replay") is True
        assert second[0].data.get("token") == "v2"
        assert second[1].status == "success"
        assert isinstance(seen_by_s2[-1], dict) and seen_by_s2[-1].get("token") == "v2"

        # Third run replays BOTH committed steps with zero handler calls
        third = await _executor.execute_plan(plan, persist_effects=True, db_path=db)
        assert calls["s1"] == 1
        assert calls["s2"] == 2
        assert third[0].data.get("idempotent_replay") is True
        assert third[1].data.get("idempotent_replay") is True

        # External overwrite of target must fail stale-state check instead of replaying
        target.write_text("x = 999\n", encoding="utf-8")
        fourth = await _executor.execute_plan(plan, persist_effects=True, db_path=db)
        assert fourth[0].status == "error"
        assert fourth[0].data.get("code") == "STALE_STATE_CONFLICT"

    @pytest.mark.asyncio
    async def test_multi_step_edits_to_same_target_resume_cleanly(self, tmp_path: Path) -> None:
        _handlers.clear_registry()
        _handlers.register_defaults()
        target = tmp_path / "shared.py"
        target.write_text("x = 0\n", encoding="utf-8")
        calls = {"s1": 0, "s2": 0}

        async def _edit(action: str, inputs: dict[str, Any]) -> dict[str, Any]:
            if action == "write 1":
                calls["s1"] += 1
                target.write_text("x = 1\n", encoding="utf-8")
                return {"status": "success", "summary": "wrote 1"}
            calls["s2"] += 1
            target.write_text("x = 2\n", encoding="utf-8")
            return {"status": "success", "summary": "wrote 2"}

        _handlers.get_handler("code_edit").dispatch_fn = _edit
        db = tmp_path / "state.db"
        plan = _make_plan(
            _planner.PlanStep(
                step_id="s1",
                handler="code_edit",
                action="write 1",
                inputs={"target_path": str(target)},
            ),
            _planner.PlanStep(
                step_id="s2",
                handler="code_edit",
                action="write 2",
                inputs={"target_path": str(target)},
                depends_on=["s1"],
            ),
            plan_id="same-target-two-edits",
        )
        first = await _executor.execute_plan(plan, persist_effects=True, db_path=db)
        assert [o.status for o in first] == ["success", "success"]
        assert calls == {"s1": 1, "s2": 1}

        # Resuming must accept both steps because live target matches s2's final committed hash
        resumed = await _executor.execute_plan(plan, persist_effects=True, db_path=db)
        assert [o.status for o in resumed] == ["success", "success"]
        assert all(o.data.get("idempotent_replay") is True for o in resumed)
        assert calls == {"s1": 1, "s2": 1}

        # External revert back to s1's intermediate content still conflicts against latest committed hash
        target.write_text("x = 1\n", encoding="utf-8")
        conflicted = await _executor.execute_plan(plan, persist_effects=True, db_path=db)
        assert conflicted[0].status == "error"
        assert conflicted[0].data.get("code") == "STALE_STATE_CONFLICT"


    @pytest.mark.asyncio
    async def test_unopenable_ledger_aborts_before_dispatch(self, tmp_path: Path) -> None:
        _handlers.clear_registry()
        _handlers.register_defaults()
        called = 0

        async def _dispatch(action: str, inputs: dict[str, Any]) -> dict[str, Any]:
            nonlocal called
            called += 1
            return {"status": "success"}

        _handlers.get_handler("code_edit").dispatch_fn = _dispatch
        bad_db_dir = tmp_path / "is_a_directory"
        bad_db_dir.mkdir()
        plan = _make_plan(
            _planner.PlanStep(step_id="s1", handler="code_edit", action="edit x"),
            plan_id="bad-ledger",
        )
        outcomes = await _executor.execute_plan(plan, persist_effects=True, db_path=bad_db_dir)
        assert called == 0
        assert outcomes[0].status == "error"
        assert outcomes[0].data.get("code") == "LEDGER_UNAVAILABLE"

    @pytest.mark.asyncio
    async def test_changed_producer_inputs_invalidate_persisted_consumer(self, tmp_path: Path) -> None:
        _handlers.clear_registry()
        _handlers.register_defaults()
        calls = {"s1": 0, "s2": 0}

        async def _llm(action: str, inputs: dict[str, Any]) -> dict[str, Any]:
            if action == "produce":
                calls["s1"] += 1
                return {"status": "success", "val": inputs["seed"]}
            calls["s2"] += 1
            return {"status": "success", "consumed": f"consumed {inputs['up']['val']}"}

        _handlers.get_handler("llm_call").dispatch_fn = _llm
        db = tmp_path / "state.db"
        plan_v1 = _make_plan(
            _planner.PlanStep(step_id="s1", handler="llm_call", action="produce", inputs={"seed": "one"}),
            _planner.PlanStep(
                step_id="s2",
                handler="llm_call",
                action="consume",
                inputs={"up": "s1.output"},
                depends_on=["s1"],
            ),
            plan_id="merkle-chain",
        )
        out1 = await _executor.execute_plan(plan_v1, persist_effects=True, db_path=db)
        assert out1[1].data.get("consumed") == "consumed one"
        assert calls == {"s1": 1, "s2": 1}

        # Re-running identical plan replays BOTH steps with 0 handler calls
        out_replay = await _executor.execute_plan(plan_v1, persist_effects=True, db_path=db)
        assert all(o.data.get("idempotent_replay") is True for o in out_replay)
        assert calls == {"s1": 1, "s2": 1}

        # Changing producer input invalidates consumer too (must NOT replay "consumed one")
        plan_v2 = _make_plan(
            _planner.PlanStep(step_id="s1", handler="llm_call", action="produce", inputs={"seed": "two"}),
            _planner.PlanStep(
                step_id="s2",
                handler="llm_call",
                action="consume",
                inputs={"up": "s1.output"},
                depends_on=["s1"],
            ),
            plan_id="merkle-chain",
        )
        out2 = await _executor.execute_plan(plan_v2, persist_effects=True, db_path=db)
        assert calls == {"s1": 2, "s2": 2}
        assert out2[1].data.get("idempotent_replay") is not True
        assert out2[1].data.get("consumed") == "consumed two"
    @pytest.mark.asyncio
    async def test_dependency_rollback_skips_irreversible_ancestor(self, tmp_path: Path) -> None:
        _handlers.clear_registry()
        _handlers.register_defaults()
        counts = {"sec": 0, "llm": 0}

        async def _sec(action: str, inputs: dict[str, Any]) -> dict[str, Any]:
            counts["sec"] += 1
            return {"status": "success", "summary": "scanned"}

        async def _llm(action: str, inputs: dict[str, Any]) -> dict[str, Any]:
            counts["llm"] += 1
            if counts["llm"] == 1:
                return {"status": "error", "message": "temporary failure"}
            return {"status": "success", "summary": "recovered"}

        _handlers.get_handler("security").dispatch_fn = _sec
        _handlers.get_handler("llm_call").dispatch_fn = _llm
        plan = _make_plan(
            _planner.PlanStep(step_id="s1", handler="security", action="scan"),
            _planner.PlanStep(step_id="s2", handler="llm_call", action="analyze", depends_on=["s1"]),
            plan_id="irrev-anc",
        )
        outcomes = await _executor.execute_plan(plan, db_path=tmp_path / "state.db", recovery_budget=1)
        assert counts["sec"] == 1  # Irreversible ancestor must NOT be replayed
        assert counts["llm"] == 2
        assert outcomes[-1].status == "success"

    @pytest.mark.asyncio
    async def test_dependency_rollback_recomputes_completed_sibling_descendants(
        self, tmp_path: Path
    ) -> None:
        _handlers.clear_registry()
        _handlers.register_defaults()
        versions = {"A": 0, "C": 0}
        seen_by_d: dict[str, Any] = {}

        async def _llm(action: str, inputs: dict[str, Any]) -> dict[str, Any]:
            if action == "A":
                versions["A"] += 1
                return {"status": "success", "val": f"a{versions['A']}"}
            if action == "B":
                return {"status": "success", "val": f"b({inputs['a']['val']})"}
            if action == "C":
                versions["C"] += 1
                if versions["C"] == 1:
                    return {"status": "error", "message": "stale a"}
                return {"status": "success", "val": f"c({inputs['a']['val']})"}
            seen_by_d["b"] = inputs["b"]["val"]
            seen_by_d["c"] = inputs["c"]["val"]
            return {"status": "success", "val": f"d({seen_by_d['b']},{seen_by_d['c']})"}

        _handlers.get_handler("llm_call").dispatch_fn = _llm
        plan = _make_plan(
            _planner.PlanStep(step_id="A", handler="llm_call", action="A"),
            _planner.PlanStep(step_id="B", handler="llm_call", action="B", inputs={"a": "A.output"}, depends_on=["A"]),
            _planner.PlanStep(step_id="C", handler="llm_call", action="C", inputs={"a": "A.output"}, depends_on=["A"]),
            _planner.PlanStep(
                step_id="D",
                handler="llm_call",
                action="D",
                inputs={"b": "B.output", "c": "C.output"},
                depends_on=["B", "C"],
            ),
            plan_id="diamond-rollback",
        )
        outcomes = await _executor.execute_plan(plan, db_path=tmp_path / "state.db", recovery_budget=1)
        assert all(o.status == "success" for o in outcomes)
        # Both B and C must reflect A's second (rolled-back) execution a2, not mixed a1/a2
        assert seen_by_d == {"b": "b(a2)", "c": "c(a2)"}
