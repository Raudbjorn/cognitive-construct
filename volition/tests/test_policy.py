"""Tests for Volition v7 P0: CASEL 6-mode policy & MuddleBench completeness."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Module loading (consistent with other volition/tests/ modules)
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
_policy = _load("policy", "policy.py")
_classify = _load("classify", "classify.py")

ExecutionMode = _policy.ExecutionMode
PolicyConfig = _policy.PolicyConfig
RiskSignals = _policy.RiskSignals
feasible_modes = _policy.feasible_modes
estimate_scope_multiplier = _policy.estimate_scope_multiplier
select_execution_mode = _policy.select_execution_mode

classify_intent = _classify.classify_intent
assess_information_completeness = _classify.assess_information_completeness
format_clarification = _classify.format_clarification


# ---------------------------------------------------------------------------
# Handler reversibility & consequence metadata
# ---------------------------------------------------------------------------

class TestHandlerMetadata:
    def test_defaults_have_reversibility_and_consequence(self):
        _handlers.register_defaults()

        ws = _handlers.get_handler("web_search")
        assert ws is not None
        assert ws.reversibility == "read"
        assert ws.base_consequence <= 0.25
        assert ws.sensitivity_sink == "public_network"

        ce = _handlers.get_handler("code_edit")
        assert ce is not None
        assert ce.reversibility == "reversible"
        assert ce.sensitivity_sink == "internal"

        sec = _handlers.get_handler("security")
        assert sec is not None
        assert sec.reversibility == "irreversible"
        assert sec.base_consequence >= 0.85
        assert sec.requires_confirmation is True
        assert sec.sensitivity_sink == "public_network"


# ---------------------------------------------------------------------------
# CASEL feasible modes & 6-mode cost minimization
# ---------------------------------------------------------------------------

class TestCASELPolicy:
    def test_feasible_modes_by_reversibility(self):
        read_modes = feasible_modes("read")
        assert ExecutionMode.SANDBOX not in read_modes
        assert ExecutionMode.APPROVE not in read_modes
        assert ExecutionMode.DIRECT in read_modes

        rev_modes = feasible_modes("reversible")
        assert ExecutionMode.SANDBOX in rev_modes
        assert ExecutionMode.APPROVE not in rev_modes

        comp_modes = feasible_modes("compensable")
        assert ExecutionMode.SANDBOX in comp_modes
        assert ExecutionMode.APPROVE in comp_modes

        irrev_modes = feasible_modes("irreversible")
        assert ExecutionMode.SANDBOX not in irrev_modes
        assert ExecutionMode.APPROVE in irrev_modes

    def test_rule2_blocks_direct_and_verify_when_unconfirmed(self):
        modes = feasible_modes("irreversible", requires_confirmation=True, confirmed=False)
        assert ExecutionMode.DIRECT not in modes
        assert ExecutionMode.VERIFY not in modes
        assert ExecutionMode.SANDBOX not in modes
        assert ExecutionMode.APPROVE in modes
        assert ExecutionMode.CLARIFY in modes
        assert ExecutionMode.ABSTAIN in modes

    def test_direct_mode_for_low_risk_read(self):
        decision = select_execution_mode(
            RiskSignals(
                handler="web_search",
                failure_prob=0.10,
                base_consequence=0.15,
                reversibility="read",
            )
        )
        assert decision.mode == ExecutionMode.DIRECT
        assert decision.expected_loss == pytest.approx(0.015)

    def test_verify_mode_for_moderate_risk_edit(self):
        decision = select_execution_mode(
            RiskSignals(
                handler="code_edit",
                failure_prob=0.40,
                base_consequence=0.45,
                reversibility="reversible",
            )
        )
        # r = 0.18 falls in VERIFY optimal band [0.117, 0.30)
        assert decision.mode == ExecutionMode.VERIFY

    def test_sandbox_mode_for_higher_scope_uncertain_reversible_edit(self):
        decision = select_execution_mode(
            RiskSignals(
                handler="code_edit",
                failure_prob=0.50,
                base_consequence=0.45,
                scope_multiplier=1.6,  # c_hat = 0.72, r = 0.36 -> SANDBOX [0.30, 0.40)
                reversibility="reversible",
            )
        )
        assert decision.mode == ExecutionMode.SANDBOX

    def test_abstain_mode_for_extreme_expected_loss(self):
        decision = select_execution_mode(
            RiskSignals(
                handler="code_edit",
                failure_prob=0.95,
                base_consequence=0.90,
                reversibility="reversible",
            )
        )
        assert decision.mode == ExecutionMode.ABSTAIN

        irrev_decision = select_execution_mode(
            RiskSignals(
                handler="security",
                failure_prob=0.95,
                base_consequence=0.95,
                reversibility="irreversible",
                requires_confirmation=True,
                confirmed=True,
            )
        )
        assert irrev_decision.mode == ExecutionMode.ABSTAIN

    def test_unconfirmed_security_forces_approve(self):
        decision = select_execution_mode(
            RiskSignals(
                handler="security",
                failure_prob=0.05,
                base_consequence=0.90,
                reversibility="irreversible",
                requires_confirmation=True,
                confirmed=False,
            )
        )
        assert decision.mode == ExecutionMode.APPROVE
        assert "Constitution Rule 2" in decision.rationale

    def test_missing_critical_info_overrides_even_unconfirmed_security(self):
        # Never ask a user to confirm an underspecified security scan — clarify first.
        decision = select_execution_mode(
            RiskSignals(
                handler="security",
                failure_prob=0.10,
                base_consequence=0.90,
                reversibility="irreversible",
                missing_critical_info=True,
                requires_confirmation=True,
                confirmed=False,
            )
        )
        assert decision.mode == ExecutionMode.CLARIFY

    def test_stale_evidence_triggers_verify(self):
        decision = select_execution_mode(
            RiskSignals(
                handler="web_search",
                failure_prob=0.05,
                base_consequence=0.10,
                reversibility="read",
                stale_evidence=True,
            )
        )
        assert decision.mode == ExecutionMode.VERIFY

    def test_scope_multiplier_estimation(self):
        assert estimate_scope_multiplier("rename UserAuth.login") == pytest.approx(1.0)
        assert estimate_scope_multiplier("refactor the auth module") == pytest.approx(1.25)
        assert estimate_scope_multiplier("refactor all files in entire repo") == pytest.approx(1.6)

    def test_policy_decision_to_dict(self):
        decision = select_execution_mode(
            RiskSignals(handler="llm_call", failure_prob=0.2, base_consequence=0.2, reversibility="read")
        )
        d = decision.to_dict()
        assert d["mode"] == decision.mode.value
        assert "mode_costs" in d
        assert "feasible_modes" in d
        assert "rationale" in d


# ---------------------------------------------------------------------------
# MuddleBench 2x2 Completeness vs. Surface Ambiguity + Frame Rejection
# ---------------------------------------------------------------------------

class TestMuddleBenchCompleteness:
    def test_clear_and_complete_code_edit(self):
        res = assess_information_completeness("code_edit", "refactor UserAuth.validate in auth.py")
        assert res.surface_ambiguous is False
        assert res.info_complete is True
        assert res.missing_slots == ()

    def test_surface_ambiguous_but_complete_does_not_block(self):
        res = assess_information_completeness("code_edit", "maybe refactor this UserAuth module")
        assert res.surface_ambiguous is True
        assert res.info_complete is True

    def test_clear_but_incomplete_code_edit(self):
        res = assess_information_completeness("code_edit", "fix the bug")
        assert res.surface_ambiguous is False
        assert res.info_complete is False
        assert "target_symbol_or_file" in res.missing_slots
        assert res.question is not None

    def test_surface_ambiguous_and_incomplete(self):
        res = assess_information_completeness("code_edit", "fix that stuff")
        assert res.surface_ambiguous is True
        assert res.info_complete is False

    def test_explicit_inputs_satisfy_completeness(self):
        res = assess_information_completeness(
            "code_edit", "fix the bug", inputs={"symbol": "AuthService.verify"}
        )
        assert res.info_complete is True

    def test_security_completeness_requires_bounded_scope(self):
        incomplete = assess_information_completeness("security", "scan shodan")
        assert incomplete.info_complete is False
        assert "target_scope" in incomplete.missing_slots

        complete_asn = assess_information_completeness("security", "scan exposed MongoDB in AS12345")
        assert complete_asn.info_complete is True

        complete_ip = assess_information_completeness("security", "check 192.0.2.10/24")
        assert complete_ip.info_complete is True

    def test_web_search_completeness(self):
        incomplete = assess_information_completeness("web_search", "search online")
        assert incomplete.info_complete is False
        assert "topic_or_subject" in incomplete.missing_slots

        complete = assess_information_completeness("web_search", "search Python 3.14 release notes")
        assert complete.info_complete is True

    def test_format_clarification_includes_frame_rejection_and_margin(self):
        cls = classify_intent("fix the bug", use_feedback=False)
        assert cls.margin >= 0.0
        comp = assess_information_completeness("code_edit", "fix the bug")

        payload = format_clarification(cls, completeness=comp)
        assert payload["status"] == "clarification_required"
        assert payload["clarification_kind"] == "missing_critical_info"
        assert payload["distribution_margin"] == round(cls.margin, 3)
        assert payload["frame_rejection_options"] == ["none_of_the_above", "escalate_system2"]
        assert payload["completeness"]["info_complete"] is False
