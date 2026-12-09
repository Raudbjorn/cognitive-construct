"""Unit and integration tests for volition/scripts/epistemic.py (Rank #3)."""

from __future__ import annotations

import random
import sqlite3
import statistics
import sys
import time
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
_REPO_ROOT = _SCRIPTS_DIR.parent.parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from classify import classify_intent  # noqa: E402
from epistemic import (  # noqa: E402
    beta_posterior_from_params,
    compute_handler_posteriors,
    evaluate_epistemic_efe,
    fit_conformal_calibrator,
)
from handlers import get_all_handlers, register_defaults  # noqa: E402
from planner import ActionPlan, PlanStep  # noqa: E402
from policy import ExecutionMode, RiskSignals, calibrate_failure_prob, select_execution_mode  # noqa: E402
from preflight import preflight_validate  # noqa: E402
from self_model import (  # noqa: E402
    _NULL_CONTROL_ACTIONS,
    _PROMPT_VARIANT_SETS,
    build_self_model,
    render_iam_markdown,
)


def _seed_db(
    path: Path,
    *,
    feedback: list[tuple[str, str, str]] | None = None,
    steps: list[tuple[str, str, int, int, str]] | None = None,
) -> None:
    conn = sqlite3.connect(str(path))
    conn.executescript(
        """
        CREATE TABLE step_executions (
            effect_id TEXT PRIMARY KEY, plan_id TEXT, step_id TEXT, handler TEXT,
            action TEXT, status TEXT, committed INTEGER, postcondition_ok INTEGER,
            taint_flagged INTEGER, duration_ms INTEGER, output_summary TEXT, updated_at TEXT
        );
        CREATE TABLE feedback_signals (
            id INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT, signal_type TEXT,
            source TEXT, weight REAL DEFAULT 1.0, context_json TEXT DEFAULT '{}', timestamp TEXT
        );
        """
    )
    for idx, (src, sig, ts) in enumerate(feedback or []):
        conn.execute(
            "INSERT INTO feedback_signals (event_id, signal_type, source, weight, timestamp) VALUES (?, ?, ?, 1.0, ?)",
            (f"ev-{idx}", sig, src, ts),
        )
    for idx, (handler, status, post_ok, taint, ts) in enumerate(steps or []):
        conn.execute(
            """
            INSERT INTO step_executions
            (effect_id, plan_id, step_id, handler, action, status, committed, postcondition_ok, taint_flagged, duration_ms, output_summary, updated_at)
            VALUES (?, 'p1', ?, ?, 'act', ?, 1, ?, ?, 10, '', ?)
            """,
            (f"eff-{idx}", f"s-{idx}", handler, status, post_ok, taint, ts),
        )
    conn.commit()
    conn.close()


class TestBetaPosteriorsAndPollutionFiltering:
    def test_filters_unregistered_test_handlers(self, tmp_path: Path) -> None:
        register_defaults()
        db = tmp_path / "polluted.db"
        _seed_db(
            db,
            feedback=[
                ("test_taint_1", "not_useful", "2026-12-09T10:00:00+00:00"),
                ("nonexistent", "not_useful", "2026-12-09T10:01:00+00:00"),
                ("test_occ", "not_useful", "2026-12-09T10:02:00+00:00"),
                ("edgar_edit", "useful", "2026-12-09T10:03:00+00:00"),
                ("code_edit", "useful", "2026-12-09T10:04:00+00:00"),
                ("code_edit", "useful", "2026-12-09T10:05:00+00:00"),
                ("code_edit", "useful", "2026-12-09T10:06:00+00:00"),
                ("code_edit", "useful", "2026-12-09T10:07:00+00:00"),
            ],
        )

        posteriors = compute_handler_posteriors(db_path=db)
        assert set(posteriors.keys()) == set(get_all_handlers().keys())
        assert "test_taint_1" not in posteriors
        assert "nonexistent" not in posteriors
        assert posteriors["code_edit"].effective_samples >= 3.0
        assert posteriors["web_search"].regime == "cold_start"

    def test_cold_start_vs_healthy_vs_degraded_regimes(self, tmp_path: Path) -> None:
        cold_db = tmp_path / "cold.db"
        healthy_db = tmp_path / "healthy.db"
        degraded_db = tmp_path / "degraded.db"
        _seed_db(cold_db)
        _seed_db(
            healthy_db,
            feedback=[("code_edit", "useful", f"2026-12-09T10:{i:02d}:00+00:00") for i in range(25)],
        )
        _seed_db(
            degraded_db,
            feedback=[("code_edit", "not_useful", f"2026-12-09T10:{i:02d}:00+00:00") for i in range(18)]
            + [("code_edit", "useful", "2026-12-09T09:00:00+00:00")] * 2,
        )

        p_cold = compute_handler_posteriors(db_path=cold_db)["code_edit"]
        p_healthy = compute_handler_posteriors(db_path=healthy_db)["code_edit"]
        p_degraded = compute_handler_posteriors(db_path=degraded_db)["code_edit"]

        assert p_cold.regime == "cold_start"
        assert p_healthy.regime == "healthy"
        assert p_degraded.regime == "degraded"
        assert p_cold.ci90_width > p_healthy.ci90_width
        assert p_degraded.failure_prob_upper > p_healthy.failure_prob_upper

    def test_exponential_recency_decay_weights_recent_failures_higher(self, tmp_path: Path) -> None:
        db = tmp_path / "decay.db"
        # 15 stale successes followed by 15 recent failures
        rows = [
            ("llm_call", "useful", f"2026-11-01T10:{i:02d}:00+00:00") for i in range(15)
        ] + [
            ("llm_call", "not_useful", f"2026-12-09T10:{i:02d}:00+00:00") for i in range(15)
        ]
        _seed_db(db, feedback=rows)
        post = compute_handler_posteriors(db_path=db, decay=0.90)["llm_call"]
        # With recency decay, recent failures outweigh older equal-count successes
        assert post.mean_reliability < 0.40
        assert post.regime == "degraded"

    def test_per_handler_window_limit_prevents_starvation(self, tmp_path: Path) -> None:
        db = tmp_path / "starvation.db"
        # Older code_edit history (both step_executions and feedback_signals) followed by
        # > window_limit newer llm_call rows must NOT starve code_edit into cold_start.
        old_code_steps = [
            ("code_edit", "success", 1, 0, f"2026-12-01T10:{i:02d}:00+00:00") for i in range(6)
        ]
        new_llm_steps = [
            ("llm_call", "success", 1, 0, f"2026-12-09T10:{i:02d}:00+00:00") for i in range(25)
        ]
        old_code_fb = [
            ("code_edit", "useful", f"2026-12-01T11:{i:02d}:00+00:00") for i in range(6)
        ]
        new_llm_fb = [
            ("llm_call", "useful", f"2026-12-09T11:{i:02d}:00+00:00") for i in range(25)
        ]
        _seed_db(db, steps=old_code_steps + new_llm_steps, feedback=old_code_fb + new_llm_fb)

        posteriors = compute_handler_posteriors(db_path=db, window_limit=10)
        assert posteriors["code_edit"].regime == "healthy"
        assert posteriors["code_edit"].effective_samples >= 5.0
        assert posteriors["llm_call"].regime == "healthy"


class TestSplitConformalSets:
    def test_coverage_and_null_control_rejection(self) -> None:
        cal = fit_conformal_calibrator(alpha_level=0.10)
        assert cal.empirical_coverage >= 0.90
        assert cal.calibration_size == sum(len(v) for v in _PROMPT_VARIANT_SETS.values())

        # Every null control returns an empty conformal set
        for txt in _NULL_CONTROL_ACTIONS:
            res = classify_intent(txt, use_feedback=False)
            assert res.conformal_handler_set == []

        # Clear single-handler request returns singleton set
        clear = classify_intent("refactor auth/tokens.py to rename verify_jwt", use_feedback=False)
        assert clear.conformal_handler_set == ["code_edit"]

        # Multi-handler ambiguous request returns multi-element set
        ambig = classify_intent(
            "refactor auth.py and scan exposed shodan ports for vulnerability",
            use_feedback=False,
        )
        assert len(ambig.conformal_handler_set) >= 2
        assert "security" in ambig.conformal_handler_set
        assert "code_edit" in ambig.conformal_handler_set


class TestDiscreteEFEAndRule5Monotonicity:
    def test_efe_distinguishes_safe_vs_ambiguous_vs_degraded_and_latency(self) -> None:
        p_healthy = beta_posterior_from_params("code_edit", 40.0, 2.0, 40.0)
        p_cold = beta_posterior_from_params("code_edit", 1.0, 1.0, 0.0)
        p_degraded = beta_posterior_from_params("code_edit", 3.0, 20.0, 21.0)

        d_safe = evaluate_epistemic_efe(
            confidence=0.90,
            margin=0.45,
            conformal_set_size=1,
            posterior=p_healthy,
            reversibility="reversible",
            base_consequence=0.55,
        )
        d_ambig = evaluate_epistemic_efe(
            confidence=0.80,
            margin=0.10,
            conformal_set_size=2,
            posterior=p_healthy,
            reversibility="reversible",
            base_consequence=0.55,
        )
        d_cold = evaluate_epistemic_efe(
            confidence=0.85,
            margin=0.40,
            conformal_set_size=1,
            posterior=p_cold,
            reversibility="reversible",
            base_consequence=0.55,
        )
        d_deg = evaluate_epistemic_efe(
            confidence=0.85,
            margin=0.40,
            conformal_set_size=1,
            posterior=p_degraded,
            reversibility="reversible",
            base_consequence=0.55,
        )

        assert d_safe.epistemic_advisory == "proceed"
        assert d_ambig.epistemic_advisory in ("investigate_first", "clarify")
        assert d_cold.epistemic_advisory in ("investigate_first", "clarify")
        assert d_deg.epistemic_advisory in ("investigate_first", "clarify")

        # Latency < 1 ms
        times_ms: list[float] = []
        for _ in range(50):
            t0 = time.perf_counter()
            evaluate_epistemic_efe(
                confidence=0.85,
                margin=0.40,
                conformal_set_size=1,
                posterior=p_healthy,
                reversibility="reversible",
                base_consequence=0.55,
            )
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        assert statistics.median(times_ms) < 1.0

    def test_constitution_rule5_monotonicity_and_preflight_integration(self) -> None:
        rng = random.Random(77)
        for _ in range(100):
            raw_score = rng.uniform(0.0, 1.0)
            rev = rng.choice(["read", "reversible", "compensable", "irreversible"])
            req_conf = rev == "irreversible"
            confirmed = rng.choice([True, False])
            a, b = rng.uniform(1.0, 30.0), rng.uniform(1.0, 30.0)
            post = beta_posterior_from_params("code_edit", a, b, a + b - 2.0)

            base_p = calibrate_failure_prob(raw_score, None)
            epi_p = max(base_p, post.failure_prob_upper if post.regime == "degraded" else base_p)
            assert epi_p >= base_p - 1e-12

            epi_pol = select_execution_mode(
                RiskSignals("code_edit", epi_p, 0.55, rev, requires_confirmation=req_conf, confirmed=confirmed)
            )
            if req_conf and not confirmed:
                assert epi_pol.mode == ExecutionMode.APPROVE

        # Preflight integration: CRITICAL block on unconfirmed security NEVER downgraded by epistemic proceed
        sec_plan = ActionPlan(
            plan_id="p-sec",
            original_action="scan exposed services on shodan",
            steps=[
                PlanStep(
                    step_id="step-1",
                    handler="security",
                    action="scan exposed services on shodan",
                    inputs={"query": "mongodb"},
                    risk_level="HIGH",
                )
            ],
        )
        p_healthy = beta_posterior_from_params("security", 40.0, 1.0, 39.0)
        proceed_dec = evaluate_epistemic_efe(
            confidence=0.95,
            margin=0.9,
            conformal_set_size=1,
            posterior=p_healthy,
            reversibility="read",
            base_consequence=0.05,
        )
        pf_blocked = preflight_validate(sec_plan, confirm=False, epistemic_decision=proceed_dec)
        assert pf_blocked.status == "blocked"
        assert pf_blocked.has_critical is True

        # Non-blocking warning attached when epistemic advises investigate_first
        edit_plan = ActionPlan(
            plan_id="p-edit",
            original_action="refactor auth.py",
            steps=[
                PlanStep(
                    step_id="step-1",
                    handler="code_edit",
                    action="refactor auth.py",
                    inputs={"symbol": "auth.py", "change": "refactor"},
                    risk_level="MEDIUM",
                )
            ],
        )
        p_deg = beta_posterior_from_params("code_edit", 2.0, 20.0, 20.0)
        caution_dec = evaluate_epistemic_efe(
            confidence=0.80,
            margin=0.4,
            conformal_set_size=1,
            posterior=p_deg,
            reversibility="reversible",
            base_consequence=0.55,
        )
        pf_warn = preflight_validate(edit_plan, capabilities={"code_edit": {"status": "available"}}, epistemic_decision=caution_dec)
        assert pf_warn.epistemic_advisory == "investigate_first"
        assert any(f.type == "epistemic_high_uncertainty" and f.severity == "WARNING" for f in pf_warn.all_flags)

    def test_self_model_includes_epistemic_posteriors_and_markdown_table(self, tmp_path: Path) -> None:
        db = tmp_path / "sm.db"
        _seed_db(
            db,
            feedback=[("code_edit", "useful", f"2026-12-09T10:{i:02d}:00+00:00") for i in range(10)],
        )
        snap = build_self_model(db_path=db)
        assert "code_edit" in snap.handler_posteriors
        assert snap.conformal_calibration["empirical_coverage"] >= 0.90
        md = render_iam_markdown(snap)
        assert "Epistemic Reliability Posteriors (Beta-Bernoulli)" in md
        assert "`code_edit`" in md

    def test_step_executions_deduplicate_automatic_feedback_by_plan_and_step(
        self, tmp_path: Path
    ) -> None:
        from shared.state_store import StateStore

        db = tmp_path / "dedup_epistemic.db"
        store = StateStore(db)
        for i in range(2):
            plan_id = f"p-{i}"
            step_id = "s1"
            ts = f"2026-12-09T10:0{i}:00+00:00"
            store.record_step_execution({
                "effect_id": f"eff-{i}",
                "plan_id": plan_id,
                "step_id": step_id,
                "handler": "code_edit",
                "action": "edit x",
                "status": "error",
                "committed": False,
                "postcondition_ok": False,
                "taint_flagged": False,
                "duration_ms": 10,
                "output_summary": "failed",
                "updated_at": ts,
            })
            store.record_feedback_signal({
                "event_id": f"ev-{i}",
                "signal_type": "not_useful",
                "source": "code_edit",
                "weight": 1.0,
                "context": {"plan_id": plan_id, "step_id": step_id, "action": "edit x"},
                "timestamp": ts,
            })
        # Manual opposite-polarity feedback for an already-recorded execution MUST survive
        store.record_feedback_signal({
            "event_id": "ev-override",
            "signal_type": "partial",
            "source": "code_edit",
            "weight": 1.0,
            "context": {"plan_id": "p-0", "step_id": "s1", "note": "human override"},
            "timestamp": "2026-12-09T10:04:00+00:00",
        })
        # Also add one genuinely independent manual feedback row (no matching execution)
        store.record_feedback_signal({
            "event_id": "ev-manual",
            "signal_type": "useful",
            "source": "code_edit",
            "weight": 1.0,
            "context": {"note": "manual"},
            "timestamp": "2026-12-09T10:05:00+00:00",
        })
        # Malformed context_json must not abort SQLite json_extract evaluation
        with store._connect() as conn:
            conn.execute(
                """
                INSERT INTO feedback_signals (event_id, signal_type, source, weight, context_json, timestamp)
                VALUES ('ev-bad-json', 'useful', 'code_edit', 1.0, '{not valid json', '2026-12-09T10:06:00+00:00')
                """
            )

        posteriors = compute_handler_posteriors(db_path=db, decay=0.95)
        p = posteriors["code_edit"]
        # 5 unique observations (2 failed executions + 1 partial override + 1 manual + 1 malformed-ctx feedback)
        expected_eff = sum(0.95**k for k in range(5))
        assert abs(p.effective_samples - expected_eff) < 1e-3
