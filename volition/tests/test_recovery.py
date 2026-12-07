"""Tests for Volition v7 P2: EDGAR Recovery, FactLedger, TabuList, and Handler Postconditions."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Module loading (consistent leaf-module pattern across volition/tests/)
# ---------------------------------------------------------------------------

_scripts_dir = Path(__file__).resolve().parent.parent / "scripts"
_repo_root = _scripts_dir.parent.parent

if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

sys.modules.setdefault("volition", type(sys)("volition"))
sys.modules["volition"].__path__ = [str(_scripts_dir.parent)]
sys.modules.setdefault("volition.scripts", type(sys)("volition.scripts"))
sys.modules["volition.scripts"].__path__ = [str(_scripts_dir)]


def _load(name: str, filename: str):
    fqn = f"volition.scripts.{name}"
    if fqn in sys.modules:
        return sys.modules[fqn]
    spec = importlib.util.spec_from_file_location(fqn, _scripts_dir / filename)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "volition.scripts"
    sys.modules[fqn] = mod
    spec.loader.exec_module(mod)
    return mod


_handlers = _load("handlers", "handlers.py")
_classify = _load("classify", "classify.py")
_planner = _load("planner", "planner.py")
_recovery = _load("recovery", "recovery.py")
_executor = _load("executor", "executor.py")

PlanStep = _planner.PlanStep
ActionPlan = _planner.ActionPlan
ancestor_subgraph = _planner.ancestor_subgraph
descendant_subgraph = _planner.descendant_subgraph

RecoveryMode = _recovery.RecoveryMode
TabuList = _recovery.TabuList
FactLedger = _recovery.FactLedger
RecoveryController = _recovery.RecoveryController

verify_step_postcondition = _executor.verify_step_postcondition
execute_plan = _executor.execute_plan


# ---------------------------------------------------------------------------
# DAG subgraph helpers
# ---------------------------------------------------------------------------

class TestDAGSubgraphs:
    def test_ancestor_and_descendant_subgraphs(self):
        # Diamond + independent branch:
        # s1 -> s2 -> s4
        # s1 -> s3 -> s4
        # s5 (independent)
        steps = [
            PlanStep(step_id="s1", handler="web_search", action="gather docs"),
            PlanStep(step_id="s2", handler="llm_call", action="analyze A", depends_on=["s1"]),
            PlanStep(step_id="s3", handler="llm_call", action="analyze B", depends_on=["s1"]),
            PlanStep(step_id="s4", handler="code_edit", action="apply", depends_on=["s2", "s3"]),
            PlanStep(step_id="s5", handler="web_search", action="unrelated"),
        ]
        assert ancestor_subgraph(steps, "s4") == {"s1", "s2", "s3", "s4"}
        assert ancestor_subgraph(steps, "s2") == {"s1", "s2"}
        assert ancestor_subgraph(steps, "s5") == {"s5"}
        assert "s5" not in ancestor_subgraph(steps, "s4")

        assert descendant_subgraph(steps, "s1") == {"s2", "s3", "s4"}
        assert descendant_subgraph(steps, "s2") == {"s4"}
        assert descendant_subgraph(steps, "s5") == set()


# ---------------------------------------------------------------------------
# TabuList & FactLedger
# ---------------------------------------------------------------------------

class TestTabuAndFactLedger:
    def test_tabu_blocks_duplicate_failures_and_ignores_diagnosis_keys(self):
        tabu = TabuList()
        assert tabu.is_tabu("code_edit", "fix auth", {"file": "auth.py"}) is False

        tabu.add("code_edit", "fix auth", {"file": "auth.py"}, reason="syntax error")
        assert tabu.is_tabu("code_edit", "fix auth", {"file": "auth.py"}) is True
        # Injected recovery metadata should not mask the underlying tabu fingerprint
        assert tabu.is_tabu(
            "code_edit",
            "fix auth",
            {"file": "auth.py", "recovery_diagnosis": "try again", "preserved_facts": []},
        ) is True
        assert tabu.is_tabu("text_edit", "fix auth", {"file": "auth.py"}) is False
        assert tabu.reason_for("code_edit", "fix auth", {"file": "auth.py"}) == "syntax error"

    def test_fact_ledger_persists_to_sqlite(self, tmp_path: Path):
        from shared.state_store import StateStore

        db = tmp_path / "state.db"
        store = StateStore(db)
        ledger1 = FactLedger("plan-edgar-1", state_store=store)
        ledger1.record("s1", "web_search", "python_version", {"version": "3.14"})
        assert len(ledger1) == 1

        # Re-open fresh ledger against same SQLite DB
        ledger2 = FactLedger("plan-edgar-1", state_store=StateStore(db))
        assert len(ledger2) == 1
        assert ledger2.all_facts()[0]["fact"] == {"version": "3.14"}


# ---------------------------------------------------------------------------
# RecoveryController decisions
# ---------------------------------------------------------------------------

class TestRecoveryController:
    def test_irreversible_always_hard_aborts(self):
        ctrl = RecoveryController(max_budget=3)
        step = PlanStep(step_id="s1", handler="security", action="scan AS12345")
        decision = ctrl.decide(
            steps=[step],
            failed_step=step,
            reversibility="irreversible",
            error_message="network timeout",
        )
        assert decision.mode == RecoveryMode.HARD_ABORT
        assert ctrl.used_budget == 0

    def test_stale_state_conflict_always_hard_aborts(self):
        ctrl = RecoveryController(max_budget=3)
        step = PlanStep(step_id="s1", handler="code_edit", action="edit auth.py")
        decision = ctrl.decide(
            steps=[step],
            failed_step=step,
            reversibility="reversible",
            error_code="STALE_STATE_CONFLICT",
            error_message="hash mismatch",
        )
        assert decision.mode == RecoveryMode.HARD_ABORT

    def test_guided_continuation_dependency_rollback_and_reflective_restart(self):
        s1 = PlanStep(step_id="s1", handler="web_search", action="fetch spec")
        s2 = PlanStep(step_id="s2", handler="code_edit", action="apply edit", depends_on=["s1"])

        ctrl = RecoveryController(max_budget=3)
        d1 = ctrl.decide(
            steps=[s1, s2],
            failed_step=s2,
            reversibility="reversible",
            untried_fallbacks=["text_edit"],
            error_message="LSP unavailable",
        )
        assert d1.mode == RecoveryMode.GUIDED_CONTINUATION
        assert d1.fallback_handler == "text_edit"

        d2 = ctrl.decide(
            steps=[s1, s2],
            failed_step=s2,
            reversibility="reversible",
            taint_flagged=True,
            error_message="syntax_error_postcondition",
        )
        assert d2.mode == RecoveryMode.REFLECTIVE_RESTART

        d3 = ctrl.decide(
            steps=[s1, s2],
            failed_step=s2,
            reversibility="reversible",
            error_message="upstream context incomplete",
            preserved_facts_count=2,
        )
        assert d3.mode == RecoveryMode.DEPENDENCY_ROLLBACK
        assert d3.target_step_ids == ("s1", "s2")
        assert d3.preserved_facts_count == 2

        # Budget exhausted -> HARD_ABORT
        d4 = ctrl.decide(steps=[s1, s2], failed_step=s2, reversibility="reversible")
        assert d4.mode == RecoveryMode.HARD_ABORT


# ---------------------------------------------------------------------------
# Handler-specific postconditions & end-to-end EDGAR execution
# ---------------------------------------------------------------------------

class TestHandlerPostconditionsAndEDGARExecution:
    def test_code_edit_syntax_error_postcondition(self, tmp_path: Path):
        bad_py = tmp_path / "broken.py"
        bad_py.write_text("def broken(:\n    pass\n", encoding="utf-8")

        step = PlanStep(step_id="s1", handler="code_edit", action="edit broken.py")
        ok, reason = verify_step_postcondition(
            step,
            {"status": "success", "summary": "edited", "data": {"file": str(bad_py), "applied": True}},
            pre_hash="oldhash",
            post_hash="newhash",
            target_path=str(bad_py),
        )
        assert ok is False
        assert reason is not None and reason.startswith("syntax_error_postcondition")

        good_py = tmp_path / "valid.py"
        good_py.write_text("def valid():\n    return 42\n", encoding="utf-8")
        ok2, reason2 = verify_step_postcondition(
            step,
            {"status": "success", "summary": "edited", "data": {"file": str(good_py), "applied": True}},
            pre_hash="oldhash",
            post_hash="newhash",
            target_path=str(good_py),
        )
        assert ok2 is True and reason2 is None

    def test_web_search_empty_result_postcondition(self):
        step = PlanStep(step_id="s1", handler="web_search", action="search python")
        ok, reason = verify_step_postcondition(step, {"status": "success", "summary": "", "data": {}})
        assert ok is False
        assert reason == "empty_search_result"

    async def test_edgar_recovery_recovers_reversible_step_and_preserves_facts(self, tmp_path: Path):
        db = tmp_path / "state.db"
        read_calls = 0
        edit_calls = 0

        async def mock_read(action, inputs):
            nonlocal read_calls
            read_calls += 1
            return {"status": "success", "summary": f"fact-v{read_calls}", "data": {"v": read_calls}}

        async def mock_edit(action, inputs):
            nonlocal edit_calls
            edit_calls += 1
            # Fail on first attempt, succeed once EDGAR injects recovery_diagnosis + preserved_facts
            if edit_calls == 1:
                return {"status": "error", "message": "transient formatting failure"}
            assert "recovery_diagnosis" in inputs
            assert len(inputs.get("preserved_facts", [])) >= 1
            return {"status": "success", "summary": "recovered edit"}

        _handlers.register_handler(
            _handlers.HandlerConfig(name="edgar_read", dispatch_fn=mock_read, reversibility="read")
        )
        _handlers.register_handler(
            _handlers.HandlerConfig(name="edgar_edit", dispatch_fn=mock_edit, reversibility="reversible")
        )

        plan = ActionPlan(
            plan_id="edgar-e2e-001",
            original_action="read then edit",
            steps=[
                PlanStep(step_id="s1", handler="edgar_read", action="read state"),
                PlanStep(step_id="s2", handler="edgar_edit", action="apply edit", depends_on=["s1"]),
            ],
        )

        outcomes = await execute_plan(plan, db_path=db, recovery_budget=2)
        assert len(outcomes) == 2
        assert outcomes[0].status == "success"
        assert outcomes[1].status == "success"
        assert edit_calls == 2
        assert read_calls == 2  # dependency rollback re-ran ancestor s1
        assert outcomes[1].data["recovery"][0]["mode"] == "dependency_rollback"

        from shared.state_store import StateStore
        facts = StateStore(db).load_facts(plan_id="edgar-e2e-001")
        assert len(facts) >= 2
