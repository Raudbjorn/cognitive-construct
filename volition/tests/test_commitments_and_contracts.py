"""Tests for Volition v7 P1: BDI Commitments, PrivacyFlow Pre-flight, and Safe Continuation."""

from __future__ import annotations

import importlib.util
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Module loading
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
_commitments = _load("commitments", "commitments.py")
_preflight = _load("preflight", "preflight.py")
_executor = _load("executor", "executor.py")

Commitment = _commitments.Commitment
CommitmentStore = _commitments.CommitmentStore
PlanStep = _planner.PlanStep
ActionPlan = _planner.ActionPlan
pass_commitment_coherence = _preflight.pass_commitment_coherence
pass_information_flow = _preflight.pass_information_flow
preflight_validate = _preflight.preflight_validate
compute_effect_id = _executor.compute_effect_id
verify_step_postcondition = _executor.verify_step_postcondition
execute_plan = _executor.execute_plan


def _make_plan(*steps: PlanStep, plan_id: str = "test-v7-plan") -> ActionPlan:
    return ActionPlan(plan_id=plan_id, original_action="test action", steps=list(steps))


# ---------------------------------------------------------------------------
# Persistent BDI Commitment Store
# ---------------------------------------------------------------------------

class TestCommitmentStore:
    def test_persistence_across_instances(self, tmp_path: Path):
        db = tmp_path / "state.db"
        store1 = CommitmentStore(db_path=db)
        cmt = store1.add(
            "Only touch auth module without external network",
            scope_allow=["auth"],
            scope_deny=["billing"],
            forbidden_handlers=["security"],
            allow_external_network=False,
        )
        assert cmt.id.startswith("cmt-")

        # Re-open fresh instance against same SQLite DB
        store2 = CommitmentStore(db_path=db)
        active = store2.list_active()
        assert len(active) == 1
        assert active[0].id == cmt.id
        assert active[0].scope_allow == ["auth"]
        assert active[0].scope_deny == ["billing"]
        assert active[0].forbidden_handlers == ["security"]
        assert active[0].allow_external_network is False

    def test_revoke_and_fulfill(self, tmp_path: Path):
        db = tmp_path / "state.db"
        store = CommitmentStore(db_path=db)
        c1 = store.add("Keep edits local")
        c2 = store.add("Finish auth refactor")

        assert store.revoke(c1.id) is True
        assert store.revoke("cmt-nonexistent") is False
        active_ids = [c.id for c in store.list_active()]
        assert active_ids == [c2.id]

        assert store.fulfill(c2.id) is True
        assert store.list_active() == []

    def test_expired_commitments_filtered_out(self, tmp_path: Path):
        db = tmp_path / "state.db"
        store = CommitmentStore(db_path=db)
        past = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        future = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()

        store.add("Expired commitment", expires_at=past)
        live = store.add("Active commitment", expires_at=future)

        active = store.list_active()
        assert [c.id for c in active] == [live.id]


# ---------------------------------------------------------------------------
# Pre-flight Pass 5: Commitment Coherence
# ---------------------------------------------------------------------------

class TestPassCommitmentCoherence:
    def test_blocks_forbidden_handler(self):
        cmt = Commitment(id="cmt-1", goal="No security scans", forbidden_handlers=["security"])
        plan = _make_plan(PlanStep(step_id="s1", handler="security", action="scan AS12345"))
        res = pass_commitment_coherence(plan, commitments=[cmt])
        assert res.status == "flagged"
        assert any(f.type == "commitment_violation" and f.severity == "CRITICAL" for f in res.flags)

    def test_blocks_network_under_no_network_commitment(self):
        _handlers.register_defaults()
        cmt = Commitment(id="cmt-2", goal="Air-gapped work", allow_external_network=False)

        web_plan = _make_plan(PlanStep(step_id="s1", handler="web_search", action="search Python 3.14"))
        web_res = pass_commitment_coherence(web_plan, commitments=[cmt])
        assert web_res.status == "flagged"
        assert web_res.flags[0].type == "commitment_violation"

        local_plan = _make_plan(PlanStep(step_id="s1", handler="code_edit", action="refactor auth.py"))
        local_res = pass_commitment_coherence(local_plan, commitments=[cmt])
        assert local_res.status == "pass"

    def test_enforces_scope_allow_and_scope_deny(self):
        cmt = Commitment(
            id="cmt-3",
            goal="Only edit auth, never billing",
            scope_allow=["auth"],
            scope_deny=["billing"],
        )

        ok_plan = _make_plan(PlanStep(step_id="s1", handler="code_edit", action="update auth/login.py"))
        assert pass_commitment_coherence(ok_plan, commitments=[cmt]).status == "pass"

        outside_plan = _make_plan(PlanStep(step_id="s1", handler="code_edit", action="update logging/fmt.py"))
        outside_res = pass_commitment_coherence(outside_plan, commitments=[cmt])
        assert outside_res.status == "flagged"
        assert outside_res.flags[0].severity == "CRITICAL"

        denied_plan = _make_plan(PlanStep(step_id="s1", handler="llm_call", action="inspect billing service"))
        denied_res = pass_commitment_coherence(denied_plan, commitments=[cmt])
        assert denied_res.status == "flagged"
        assert denied_res.flags[0].severity == "CRITICAL"

    def test_preflight_validate_blocks_on_commitment_violation(self):
        cmt = Commitment(id="cmt-4", goal="No web calls", allow_external_network=False)
        plan = _make_plan(PlanStep(step_id="s1", handler="web_search", action="search docs"))
        caps = {"web_search": {"status": "available"}}
        pf = preflight_validate(plan, capabilities=caps, commitments=[cmt])
        assert pf.status == "blocked"
        assert pf.has_critical is True
        assert pf.passes["commitment_coherence"].status == "flagged"


# ---------------------------------------------------------------------------
# Pre-flight Pass 6: Information Flow (PrivacyFlow)
# ---------------------------------------------------------------------------

class TestPassInformationFlow:
    def test_blocks_direct_api_key_egress_to_web_search(self):
        plan = _make_plan(
            PlanStep(
                step_id="s1",
                handler="web_search",
                action="lookup error for sk-proj-abcdefghijklmnop1234",
            )
        )
        res = pass_information_flow(plan)
        assert res.status == "flagged"
        assert any(f.type == "sensitive_data_egress" and f.severity == "CRITICAL" for f in res.flags)

    def test_blocks_propagated_credential_file_across_dag(self):
        plan = _make_plan(
            PlanStep(step_id="step-1", handler="code_edit", action="read .env configuration"),
            PlanStep(
                step_id="step-2",
                handler="web_search",
                action="search for matching docs",
                depends_on=["step-1"],
                inputs={"query": "step-1.output"},
            ),
        )
        res = pass_information_flow(plan)
        assert res.status == "flagged"
        assert len(res.flags) == 1
        assert res.flags[0].step_id == "step-2"
        assert res.flags[0].type == "sensitive_data_egress"
        assert res.flags[0].severity == "CRITICAL"

    def test_blocks_private_key_to_llm_call(self):
        plan = _make_plan(
            PlanStep(
                step_id="s1",
                handler="llm_call",
                action="explain this key: -----BEGIN RSA PRIVATE KEY-----",
            )
        )
        res = pass_information_flow(plan)
        assert res.status == "flagged"
        assert res.flags[0].type == "sensitive_data_egress"

    def test_blocks_explicitly_tagged_secret_to_external_sink(self):
        plan = _make_plan(
            PlanStep(
                step_id="s1",
                handler="web_search",
                action="search internal customer id",
                inputs={"sensitivity": "secret"},
            )
        )
        res = pass_information_flow(plan)
        assert res.status == "flagged"
        assert res.flags[0].severity == "CRITICAL"

    def test_allows_clean_public_query(self):
        plan = _make_plan(
            PlanStep(step_id="s1", handler="web_search", action="search Python 3.14 release notes")
        )
        res = pass_information_flow(plan)
        assert res.status == "pass"


# ---------------------------------------------------------------------------
# Safe-Continuation Contracts & Hard Knowledge-Action Taint Gate
# ---------------------------------------------------------------------------

class TestSafeContinuationAndTaintGate:
    def _register_mock_handler(self, name: str, fn):
        _handlers.register_handler(
            _handlers.HandlerConfig(
                name=name,
                dispatch_fn=fn,
                risk_level="LOW",
                base_consequence=0.2,
                reversibility="reversible",
            )
        )

    def test_effect_id_is_deterministic(self):
        step = PlanStep(step_id="s1", handler="code_edit", action="update auth.py")
        assert compute_effect_id("plan-1", step) == compute_effect_id("plan-1", step)
        assert compute_effect_id("plan-1", step) != compute_effect_id("plan-2", step)

    def test_verify_step_postcondition_catches_tainted_outputs(self):
        step = PlanStep(step_id="s1", handler="code_edit", action="edit")
        assert verify_step_postcondition(step, {"status": "success", "summary": "ok"}) == (True, None)

        ok, reason = verify_step_postcondition(step, {"status": "success", "corrupted": True})
        assert ok is False and reason == "corrupted_tool_output"

        ok, reason = verify_step_postcondition(step, {"status": "success", "data": {"stale": True}})
        assert ok is False and reason == "stale_tool_output"

        ok, reason = verify_step_postcondition(
            step, {"status": "success", "error": "partial write failed"}
        )
        assert ok is False and reason is not None and reason.startswith("fabricated_success")

    async def test_idempotent_replay_skips_duplicate_execution(self, tmp_path: Path):
        db = tmp_path / "state.db"
        calls = 0

        async def mock_fn(action, inputs):
            nonlocal calls
            calls += 1
            return {"status": "success", "summary": f"ran-{calls}", "data": {"n": calls}}

        self._register_mock_handler("test_idem", mock_fn)
        plan = _make_plan(
            PlanStep(step_id="s1", handler="test_idem", action="apply migration"),
            plan_id="idem-plan-001",
        )

        out1 = await execute_plan(plan, db_path=db)
        assert len(out1) == 1
        assert out1[0].status == "success"
        assert calls == 1

        # Second run with identical plan_id + step replays from ledger without re-running handler
        out2 = await execute_plan(plan, db_path=db)
        assert len(out2) == 1
        assert out2[0].status == "success"
        assert out2[0].data.get("idempotent_replay") is True
        assert out2[0].output_summary == "ran-1"
        assert calls == 1

    async def test_optimistic_concurrency_aborts_on_hash_mismatch(self, tmp_path: Path):
        db = tmp_path / "state.db"
        target = tmp_path / "module.py"
        target.write_text("x = 1\n", encoding="utf-8")

        called = False

        async def mock_fn(action, inputs):
            nonlocal called
            called = True
            return {"status": "success", "summary": "edited"}

        self._register_mock_handler("test_occ", mock_fn)

        plan = _make_plan(
            PlanStep(
                step_id="s1",
                handler="test_occ",
                action="edit module.py",
                inputs={"target_path": str(target), "expected_pre_hash": "0000000000000000"},
            ),
            plan_id="occ-plan-001",
        )

        outcomes = await execute_plan(plan, db_path=db)
        assert len(outcomes) == 1
        assert outcomes[0].status == "error"
        assert outcomes[0].data.get("code") == "STALE_STATE_CONFLICT"
        assert called is False

    @pytest.mark.parametrize(
        "tainted_payload",
        [
            {"status": "success", "summary": "bad", "corrupted": True},
            {"status": "success", "summary": "old", "data": {"stale": True}},
            {"status": "success", "summary": "fake ok", "error": "disk full"},
        ],
    )
    async def test_taint_gate_hard_blocks_downstream_steps(
        self, tmp_path: Path, tainted_payload: dict
    ):
        db = tmp_path / "state.db"
        step2_called = False

        async def step1_fn(action, inputs):
            return dict(tainted_payload)

        async def step2_fn(action, inputs):
            nonlocal step2_called
            step2_called = True
            return {"status": "success", "summary": "should never run"}

        self._register_mock_handler("test_taint_1", step1_fn)
        self._register_mock_handler("test_taint_2", step2_fn)

        plan = _make_plan(
            PlanStep(step_id="step-1", handler="test_taint_1", action="produce output"),
            PlanStep(
                step_id="step-2",
                handler="test_taint_2",
                action="consume output",
                depends_on=["step-1"],
                inputs={"prior": "step-1.output"},
            ),
            plan_id="taint-plan",
        )

        outcomes = await execute_plan(plan, db_path=db)
        assert len(outcomes) == 1
        assert outcomes[0].status == "error"
        assert outcomes[0].data.get("tainted") is True
        assert step2_called is False

        # Verify ledger recorded taint_flagged=True and committed=False
        from shared.state_store import StateStore

        rec = StateStore(db).get_step_execution(compute_effect_id("taint-plan", plan.steps[0]))
        assert rec is not None
        assert rec["committed"] is False
        assert rec["postcondition_ok"] is False
        assert rec["taint_flagged"] is True
