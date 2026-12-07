"""Fail-closed tests for Volition preflight and membrane enforcement.

Three holes are covered here:

1. A crashing Rhetoric validator used to be swallowed (``except Exception:
   pass``), so a high-risk step passed preflight on a broken validator.
2. An unwritable/corrupt commitment store used to be swallowed, so plan
   coherence passed without ever checking commitments.
3. A refused execution event used to be swallowed, so an action ran even
   though the membrane (or the event store) refused to record it.
"""

from __future__ import annotations

import importlib
import importlib.util
import sqlite3
import sys
from pathlib import Path

import pytest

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


_planner = _load("planner", "planner.py")
_preflight = _load("preflight", "preflight.py")
_commitments = _load("commitments", "commitments.py")
_handlers = _load("handlers", "handlers.py")
_executor = _load("executor", "executor.py")

PlanStep = _planner.PlanStep
ActionPlan = _planner.ActionPlan
pass_commitment_coherence = _preflight.pass_commitment_coherence
pass_risk_assessment = _preflight.pass_risk_assessment
preflight_validate = _preflight.preflight_validate
execute_plan = _executor.execute_plan
HandlerConfig = _handlers.HandlerConfig
register_handler = _handlers.register_handler
clear_registry = _handlers.clear_registry


def _make_plan(*steps: PlanStep) -> ActionPlan:
    return ActionPlan(plan_id="test-plan", original_action="test action", steps=list(steps))


def _toulmin_validate_module():
    """Return the ``toulmin.validate`` module.

    ``toulmin/__init__.py`` re-exports the ``validate`` *function*, so the
    package attribute ``toulmin.validate`` is the function, not the module.
    The module has to come from ``sys.modules``.
    """
    rhetoric_scripts = str(_repo_root / "rhetoric" / "scripts")
    if rhetoric_scripts not in sys.path:
        sys.path.insert(0, rhetoric_scripts)
    importlib.import_module("toulmin.validate")
    return sys.modules["toulmin.validate"]


# ---------------------------------------------------------------------------
# 1. Rhetoric validator crash fails closed
# ---------------------------------------------------------------------------

class TestRhetoricPreflightFailsClosed:
    def test_validator_crash_yields_critical_internal_error(self, monkeypatch):
        module = _toulmin_validate_module()

        def boom(*_args, **_kwargs):
            raise RuntimeError("validator exploded")

        monkeypatch.setattr(module, "validate", boom)

        plan = _make_plan(PlanStep(
            step_id="s1", handler="llm_call", action="analyze", risk_level="HIGH",
        ))
        result = pass_risk_assessment(plan, confirm=True, rhetoric_preflight=True)

        assert result.status == "flagged"
        internal = [f for f in result.flags if f.type == "preflight_internal_error"]
        assert internal, "a crashing validator must not be swallowed"
        assert internal[0].severity == "CRITICAL"

    def test_validator_crash_blocks_full_preflight(self, monkeypatch):
        module = _toulmin_validate_module()
        from shared import feature_flags

        def boom(*_args, **_kwargs):
            raise RuntimeError("validator exploded")

        monkeypatch.setattr(module, "validate", boom)
        monkeypatch.setitem(feature_flags.FEATURE_FLAGS, "RHETORIC_PREFLIGHT", True)

        plan = _make_plan(PlanStep(
            step_id="s1", handler="llm_call", action="analyze", risk_level="HIGH",
        ))
        caps = {"llm_consultation": {"status": "available"}}
        result = preflight_validate(plan, capabilities=caps, confirm=True)

        assert result.has_critical
        assert result.status == "blocked"
        assert any(f.type == "preflight_internal_error" for f in result.all_flags)


# ---------------------------------------------------------------------------
# 2. Commitment store failure fails closed
# ---------------------------------------------------------------------------

class TestCommitmentStoreFailsClosed:
    def test_unreadable_store_yields_critical_internal_error(self, monkeypatch):
        def boom(*_args, **_kwargs):
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(_commitments, "CommitmentStore", boom)

        plan = _make_plan(PlanStep(step_id="s1", handler="llm_call", action="analyze"))
        result = pass_commitment_coherence(plan)

        assert result.status == "flagged"
        internal = [f for f in result.flags if f.type == "preflight_internal_error"]
        assert internal, "an unreadable commitment store must not be swallowed"
        assert internal[0].severity == "CRITICAL"

    def test_unreadable_store_blocks_full_preflight(self, monkeypatch):
        def boom(*_args, **_kwargs):
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(_commitments, "CommitmentStore", boom)

        plan = _make_plan(PlanStep(step_id="s1", handler="llm_call", action="analyze"))
        caps = {"llm_consultation": {"status": "available"}}
        result = preflight_validate(plan, capabilities=caps)

        assert result.has_critical
        assert result.status == "blocked"
        assert any(f.type == "preflight_internal_error" for f in result.all_flags)


# ---------------------------------------------------------------------------
# 3. Refused execution event blocks the action
# ---------------------------------------------------------------------------

class TestMembraneGateFailsClosed:
    def setup_method(self):
        clear_registry()

    @staticmethod
    def _register_handler(calls: list[str]):
        async def dispatch(action, inputs):
            calls.append(action)
            return {"status": "success", "summary": "ran"}

        register_handler(HandlerConfig(name="llm_call", dispatch_fn=dispatch))

    @pytest.mark.asyncio
    async def test_refused_event_blocks_step(self, tmp_path, monkeypatch):
        """A refused execution event blocks the step (policy refusal)."""
        from shared import membrane, state_store

        calls: list[str] = []
        self._register_handler(calls)

        # The membrane refuses every event type: the policy block case.
        refusing = membrane.Membrane(name="volition", absorbs=[], emits=set())
        monkeypatch.setattr(membrane, "get_membrane", lambda _name: refusing)
        monkeypatch.setattr(state_store, "publish_event", lambda *a, **k: False)

        plan = _make_plan(PlanStep(step_id="s1", handler="llm_call", action="analyze"))

        with monkeypatch.context() as m:
            m.setattr(_executor, "VOLITION_DIR", tmp_path)
            m.setattr(_executor, "AUDIT_LOG", tmp_path / "audit.log")
            outcomes = await execute_plan(plan)

        assert len(outcomes) == 1
        assert outcomes[0].status == "error"
        assert outcomes[0].data["membrane_rejected"] is True
        assert outcomes[0].data["event_refusal_reason"] == "membrane"
        assert outcomes[0].output_summary == "Blocked by volition membrane policy"
        assert calls == [], "a refused execution event must stop the action"

    @pytest.mark.asyncio
    async def test_storage_failure_is_not_reported_as_a_policy_block(
        self, tmp_path, monkeypatch
    ):
        """A failing event store blocks the action but is not a policy block."""
        from shared import state_store

        calls: list[str] = []
        self._register_handler(calls)

        # The default volition membrane allows action.started, so a refused
        # publish is a storage failure, not a policy refusal.
        monkeypatch.setattr(state_store, "publish_event", lambda *a, **k: False)

        plan = _make_plan(PlanStep(step_id="s1", handler="llm_call", action="analyze"))

        with monkeypatch.context() as m:
            m.setattr(_executor, "VOLITION_DIR", tmp_path)
            m.setattr(_executor, "AUDIT_LOG", tmp_path / "audit.log")
            outcomes = await execute_plan(plan)

        assert outcomes[0].status == "error"
        assert outcomes[0].data["event_refusal_reason"] == "storage"
        assert outcomes[0].data["membrane_rejected"] is False
        assert outcomes[0].output_summary == "Event publication failed"
        assert calls == [], "an unrecordable action must not run"
