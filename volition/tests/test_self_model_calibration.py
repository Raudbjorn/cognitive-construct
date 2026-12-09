"""Tests for Step 5: null baseline, prompt-variant spread, prior-to-mention audit."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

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


_classify = _load("classify", "classify.py")
_planner = _load("planner", "planner.py")
_self_model = _load("self_model", "self_model.py")

evaluate_null_baseline = _self_model.evaluate_null_baseline
evaluate_prompt_variant_spread = _self_model.evaluate_prompt_variant_spread
check_prior_to_mention = _self_model.check_prior_to_mention
build_self_model = _self_model.build_self_model
render_iam_markdown = _self_model.render_iam_markdown

PlanStep = _planner.PlanStep
ActionPlan = _planner.ActionPlan
ActionOutcome = _planner.ActionOutcome


class TestNullBaseline:
    def test_shape_and_trial_count(self):
        result = evaluate_null_baseline()
        assert result["trials"] == 10
        assert set(result) == {
            "trials", "false_positives", "false_positive_rate",
            "max_null_score", "threshold",
        }

    def test_no_null_control_routes_to_an_action_handler(self):
        """A non-action utterance must never select a handler to act on."""
        result = evaluate_null_baseline()
        assert result["false_positives"] == 0
        assert result["false_positive_rate"] == 0.0

    def test_max_null_score_stays_below_threshold(self):
        result = evaluate_null_baseline()
        assert result["max_null_score"] < result["threshold"]

    def test_threshold_is_resolved_and_reported(self):
        result = evaluate_null_baseline(threshold=0.9)
        assert result["threshold"] == 0.9

    def test_status_update_does_not_route_to_code_edit(self):
        """'update' is a code_edit keyword, but a bare generic verb is not a target."""
        result = _classify.classify_intent("status update", use_feedback=False)
        assert result.selected == "clarification"


class TestPromptVariantSpread:
    def test_all_handlers_present(self):
        spread = evaluate_prompt_variant_spread()
        assert set(spread) == {"code_edit", "llm_call", "web_search", "security"}

    def test_each_handler_agrees_with_its_paraphrases(self):
        spread = evaluate_prompt_variant_spread()
        for handler, row in spread.items():
            assert row["expected"] == handler
            assert row["agreement_rate"] == 1.0, f"{handler}: {row}"

    def test_spread_is_non_negative(self):
        spread = evaluate_prompt_variant_spread()
        for row in spread.values():
            assert row["spread"] >= 0.0
            assert row["min_confidence"] <= row["max_confidence"]


class TestPriorToMention:
    def _plan(self):
        return ActionPlan(steps=[PlanStep(step_id="step-1", handler="code_edit", action="x")])

    def _outcome(self, step_id="step-1", updated_at="2026-01-01T00:00:00+00:00"):
        return ActionOutcome(
            plan_id="plan-1",
            step_id=step_id,
            handler="code_edit",
            status="success",
            data={"updated_at": updated_at},
        )

    def test_matching_outcome_is_ordered(self):
        result = check_prior_to_mention(self._plan(), [self._outcome()])
        assert result["ordered"] is True
        assert result["violations"] == []

    def test_outcome_without_planned_step_is_a_violation(self):
        result = check_prior_to_mention(self._plan(), [self._outcome(step_id="step-99")])
        assert result["ordered"] is False
        assert len(result["violations"]) == 1

    def test_outcome_updated_before_record_is_a_violation(self):
        result = check_prior_to_mention(
            self._plan(),
            [self._outcome(updated_at="2025-01-01T00:00:00+00:00")],
            recorded_at="2026-01-01T00:00:00+00:00",
        )
        assert result["ordered"] is False

    def test_outcome_updated_after_record_is_ordered(self):
        result = check_prior_to_mention(
            self._plan(),
            [self._outcome(updated_at="2026-02-01T00:00:00+00:00")],
            recorded_at="2026-01-01T00:00:00+00:00",
        )
        assert result["ordered"] is True


class TestSnapshotIntegration:
    def test_snapshot_carries_calibration(self, tmp_path: Path):
        snapshot = build_self_model(db_path=tmp_path / "state.db")
        assert snapshot.null_baseline["trials"] == 10
        assert snapshot.null_baseline["false_positive_rate"] == 0.0
        assert set(snapshot.prompt_variant_spread) == {
            "code_edit", "llm_call", "web_search", "security",
        }

    def test_markdown_renders_both_sections(self, tmp_path: Path):
        snapshot = build_self_model(db_path=tmp_path / "state.db")
        md = render_iam_markdown(snapshot)
        assert "## Null Baseline & Calibration Audit" in md
        assert "## Prompt-Variant Robustness" in md
