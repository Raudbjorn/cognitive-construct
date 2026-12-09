"""Epistemic Uncertainty & Active-Inference Gate for Volition.

Pure stdlib + NumPy (zero pymdp / JAX / scipy):
- Exponentially decayed Beta-Bernoulli handler reliability posteriors filtered
  strictly to registered production handlers (ingesting step_executions and
  feedback_signals without double-counting events(action.failed)).
- Adaptive Prediction Sets (APS) split-conformal handler sets calibrated over
  Volition's prompt-variant and null-control suites.
- 1-step discrete Expected Free Energy G(a) = -epistemic_info_gain - pragmatic_utility
  over {execute, consult, search, clarify}, strictly monotonic per Constitution Rule 5.
"""

from __future__ import annotations

import math
import sqlite3
import sys
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from .handlers import get_all_handlers, register_defaults
except ImportError:
    from handlers import get_all_handlers, register_defaults

Regime = Literal["cold_start", "healthy", "degraded", "mixed"]
EFEAction = Literal["execute", "consult", "search", "clarify"]
EpistemicAdvisory = Literal["proceed", "investigate_first", "clarify"]


@dataclass(frozen=True, slots=True)
class HandlerPosterior:
    """Conjugate Beta-Bernoulli reliability posterior for one registered handler."""

    handler: str
    alpha: float
    beta: float
    mean_reliability: float
    failure_prob_upper: float
    ci90_width: float
    effective_samples: float
    regime: Regime

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ConformalCalibration:
    """Split-conformal APS calibration threshold from prompt-variant & null suites."""

    alpha_level: float
    quantile_threshold: float
    null_score_floor: float
    empirical_coverage: float
    calibration_size: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class EFEDecision:
    """Discrete 1-step Expected Free Energy policy evaluation."""

    recommended_action: EFEAction
    epistemic_advisory: EpistemicAdvisory
    belief_state: dict[str, float]
    action_efe: dict[str, dict[str, float]]
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def beta_posterior_from_params(
    handler: str,
    alpha: float,
    beta: float,
    effective_samples: float,
) -> HandlerPosterior:
    """Build a HandlerPosterior from Beta(alpha, beta) parameters."""
    total = alpha + beta
    mean = alpha / total
    var = (alpha * beta) / (total * total * (total + 1.0))
    std = math.sqrt(max(var, 0.0))
    ci90_width = min(1.0, 2.0 * 1.6448536269514722 * std)
    failure_prob_upper = min(1.0, max(0.0, (1.0 - mean) + 1.2815515655446004 * std))

    if effective_samples < 3.0:
        regime: Regime = "cold_start"
    elif mean >= 0.75 and ci90_width <= 0.35:
        regime = "healthy"
    elif mean < 0.60:
        regime = "degraded"
    else:
        regime = "mixed"

    return HandlerPosterior(
        handler=handler,
        alpha=round(alpha, 4),
        beta=round(beta, 4),
        mean_reliability=round(mean, 4),
        failure_prob_upper=round(failure_prob_upper, 4),
        ci90_width=round(ci90_width, 4),
        effective_samples=round(effective_samples, 3),
        regime=regime,
    )


def compute_handler_posteriors(
    *,
    db_path: Path | str | None = None,
    allowed_handlers: set[str] | None = None,
    decay: float = 0.95,
    window_limit: int = 200,
) -> dict[str, HandlerPosterior]:
    """Compute exponentially-decayed Beta-Bernoulli posteriors for registered handlers only.

    Reads ``step_executions`` and ``feedback_signals`` (strictly filtered to registered
    production handlers so test rows cannot poison priors, and never double-counting
    ``events(action.failed)`` alongside ``feedback_signals(not_useful)``).
    """
    if allowed_handlers is None:
        if not get_all_handlers():
            register_defaults()
        allowed = set(get_all_handlers().keys())
    else:
        allowed = set(allowed_handlers)

    if db_path is not None:
        resolved_db = Path(db_path)
    else:
        from shared.state_store import default_db_path

        resolved_db = default_db_path()

    obs_by_handler: dict[str, list[tuple[str, float, float]]] = {h: [] for h in allowed}

    if resolved_db.exists() and allowed:
        conn = sqlite3.connect(f"file:{resolved_db}?mode=ro", uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            tables = {
                row[0]
                for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            allowed_tuple = tuple(sorted(allowed))

            has_execs = "step_executions" in tables
            if has_execs:
                for h in allowed_tuple:
                    rows = conn.execute(
                        """
                        SELECT handler, status, postcondition_ok, taint_flagged, updated_at
                        FROM step_executions
                        WHERE status != 'pending' AND handler = ?
                        ORDER BY updated_at DESC
                        LIMIT ?
                        """,
                        (h, window_limit),
                    ).fetchall()
                    for r in rows:
                        ok = (
                            (r["status"] == "success")
                            and bool(r["postcondition_ok"])
                            and (not bool(r["taint_flagged"]))
                        )
                        obs_by_handler[h].append(
                            (str(r["updated_at"] or ""), 1.0 if ok else 0.0, 0.0 if ok else 1.0)
                        )

            if "feedback_signals" in tables:
                for h in allowed_tuple:
                    if has_execs:
                        try:
                            rows = conn.execute(
                                """
                                SELECT f.source, f.signal_type, f.weight, f.timestamp
                                FROM feedback_signals f
                                WHERE f.source = ?
                                  AND NOT EXISTS (
                                      SELECT 1
                                      FROM step_executions se
                                      WHERE se.status != 'pending'
                                        AND se.handler = f.source
                                        AND se.plan_id = CASE
                                            WHEN json_valid(f.context_json)
                                            THEN CAST(json_extract(f.context_json, '$.plan_id') AS TEXT)
                                            ELSE NULL
                                        END
                                        AND se.step_id = CASE
                                            WHEN json_valid(f.context_json)
                                            THEN CAST(json_extract(f.context_json, '$.step_id') AS TEXT)
                                            ELSE NULL
                                        END
                                        AND (
                                            (
                                                se.status = 'success'
                                                AND se.postcondition_ok = 1
                                                AND se.taint_flagged = 0
                                                AND LOWER(f.signal_type) = 'useful'
                                            )
                                            OR (
                                                (
                                                    se.status != 'success'
                                                    OR se.postcondition_ok = 0
                                                    OR se.taint_flagged = 1
                                                )
                                                AND LOWER(f.signal_type) = 'not_useful'
                                            )
                                        )
                                  )
                                ORDER BY f.id DESC
                                LIMIT ?
                                """,
                                (h, window_limit),
                            ).fetchall()
                        except sqlite3.OperationalError:
                            # Fallback for SQLite builds without JSON1
                            rows = conn.execute(
                                """
                                SELECT source, signal_type, weight, timestamp
                                FROM feedback_signals
                                WHERE source = ?
                                ORDER BY id DESC
                                LIMIT ?
                                """,
                                (h, window_limit),
                            ).fetchall()
                    else:
                        rows = conn.execute(
                            """
                            SELECT source, signal_type, weight, timestamp
                            FROM feedback_signals
                            WHERE source = ?
                            ORDER BY id DESC
                            LIMIT ?
                            """,
                            (h, window_limit),
                        ).fetchall()
                    for r in rows:
                        sig = str(r["signal_type"] or "").lower()
                        w_sig = max(0.1, min(float(r["weight"] or 1.0), 2.0))
                        if sig == "useful":
                            s_w, f_w = w_sig, 0.0
                        elif sig == "partial":
                            s_w, f_w = 0.5 * w_sig, 0.5 * w_sig
                        elif sig == "not_useful":
                            s_w, f_w = 0.0, w_sig
                        else:
                            continue
                        obs_by_handler[h].append((str(r["timestamp"] or ""), s_w, f_w))
        finally:
            conn.close()

    posteriors: dict[str, HandlerPosterior] = {}
    dec = max(0.5, min(float(decay), 1.0))
    for h in sorted(allowed):
        items = sorted(obs_by_handler[h], key=lambda item: item[0], reverse=True)[:window_limit]
        alpha = 1.0
        beta = 1.0
        n_eff = 0.0
        for rank, (_, s_w, f_w) in enumerate(items):
            rec = dec**rank
            alpha += s_w * rec
            beta += f_w * rec
            n_eff += (s_w + f_w) * rec
        posteriors[h] = beta_posterior_from_params(h, alpha, beta, n_eff)

    return posteriors


@lru_cache(maxsize=4)
def fit_conformal_calibrator(alpha_level: float = 0.10) -> ConformalCalibration:
    """Fit APS split-conformal quantile over Volition's prompt-variant & null suites."""
    try:
        from .classify import classify_intent
        from .self_model import _NULL_CONTROL_ACTIONS, _PROMPT_VARIANT_SETS
    except ImportError:
        from classify import classify_intent
        from self_model import _NULL_CONTROL_ACTIONS, _PROMPT_VARIANT_SETS

    max_null_score = 0.0
    for null_text in _NULL_CONTROL_ACTIONS:
        res = classify_intent(null_text, use_feedback=False, include_conformal=False)
        if res.candidates:
            max_null_score = max(max_null_score, float(res.candidates[0].fused_score))
    null_floor = max(0.25, max_null_score + 0.05)

    aps_scores: list[float] = []
    for expected_handler, variants in _PROMPT_VARIANT_SETS.items():
        for text in variants:
            res = classify_intent(text, use_feedback=False, include_conformal=False)
            raw = [(c.handler, max(0.0, float(c.fused_score))) for c in res.candidates]
            above_floor = [(h, v) for h, v in raw if v >= null_floor - 1e-12]
            total = sum(v for _, v in above_floor)
            if total <= 1e-12:
                aps_scores.append(1.0)
                continue
            probs = sorted(((h, v / total) for h, v in above_floor), key=lambda kv: kv[1], reverse=True)
            cum = 0.0
            found = False
            for h, p in probs:
                cum += p
                if h == expected_handler:
                    found = True
                    break
            aps_scores.append(min(1.0, cum) if found else 1.0)

    n = len(aps_scores)
    if n == 0:
        return ConformalCalibration(alpha_level, 1.0 - alpha_level, round(null_floor, 4), 1.0, 0)

    q_level = min(1.0, math.ceil((n + 1) * (1.0 - alpha_level)) / n)
    q_hat = float(np.quantile(np.asarray(aps_scores, dtype=np.float64), q_level, method="higher"))
    aps_threshold = min(q_hat, 1.0 - alpha_level)

    covered = sum(1 for s in aps_scores if s <= max(q_hat, aps_threshold) + 1e-12)
    return ConformalCalibration(
        alpha_level=round(alpha_level, 4),
        quantile_threshold=round(aps_threshold, 4),
        null_score_floor=round(null_floor, 4),
        empirical_coverage=round(covered / n, 4),
        calibration_size=n,
    )


def predict_conformal_set(
    candidates: list[Any],
    calibration: ConformalCalibration | None = None,
) -> list[str]:
    """Return APS distribution-free conformal prediction set C(x) of plausible handlers."""
    if not candidates:
        return []
    cal = calibration if calibration is not None else fit_conformal_calibrator()
    raw = [(c.handler, max(0.0, float(c.fused_score))) for c in candidates]
    above_floor = [(h, v) for h, v in raw if v >= cal.null_score_floor - 1e-12]
    if not above_floor:
        return []
    total = sum(v for _, v in above_floor)
    if total <= 1e-12:
        return []

    probs = sorted(((h, v / total) for h, v in above_floor), key=lambda kv: kv[1], reverse=True)
    pred_set: list[str] = []
    cum = 0.0
    for h, p in probs:
        if pred_set and p < 0.05:
            break
        pred_set.append(h)
        cum += p
        if cum >= cal.quantile_threshold - 1e-12:
            break
    return pred_set


def _entropy(p: np.ndarray) -> float:
    safe = np.clip(p, 1e-12, 1.0)
    return float(-np.sum(safe * np.log(safe)))


# Discrete 1-step generative model for Active Inference EFE (4 states × 4 outcomes)
# States:   0=clear_safe, 1=ambiguous_intent, 2=unreliable_handler, 3=high_risk_action
# Outcomes: 0=clean_success, 1=clarified_intent, 2=verified_context, 3=harmful_failure
_PREF_LOGITS = np.array([2.4, 0.9, 1.1, -3.6], dtype=np.float64)
_PREF_PROBS = np.exp(_PREF_LOGITS - np.max(_PREF_LOGITS))
_PREF_PROBS /= np.sum(_PREF_PROBS)
_LN_PREF = np.log(np.clip(_PREF_PROBS, 1e-12, 1.0))

_ACTION_LIKELIHOODS: dict[EFEAction, np.ndarray] = {
    "execute": np.array(
        [
            [0.92, 0.20, 0.22, 0.18],
            [0.02, 0.05, 0.03, 0.02],
            [0.03, 0.05, 0.05, 0.05],
            [0.03, 0.70, 0.70, 0.75],
        ],
        dtype=np.float64,
    ),
    "consult": np.array(
        [
            [0.35, 0.10, 0.08, 0.08],
            [0.10, 0.25, 0.12, 0.22],
            [0.54, 0.60, 0.78, 0.68],
            [0.01, 0.05, 0.02, 0.02],
        ],
        dtype=np.float64,
    ),
    "search": np.array(
        [
            [0.30, 0.12, 0.10, 0.06],
            [0.10, 0.20, 0.15, 0.14],
            [0.58, 0.63, 0.72, 0.75],
            [0.02, 0.05, 0.03, 0.05],
        ],
        dtype=np.float64,
    ),
    "clarify": np.array(
        [
            [0.25, 0.05, 0.05, 0.05],
            [0.64, 0.88, 0.35, 0.75],
            [0.10, 0.06, 0.58, 0.18],
            [0.01, 0.01, 0.02, 0.02],
        ],
        dtype=np.float64,
    ),
}

_COND_ENTROPY: dict[EFEAction, np.ndarray] = {
    act: np.array([_entropy(mat[:, s]) for s in range(mat.shape[1])], dtype=np.float64)
    for act, mat in _ACTION_LIKELIHOODS.items()
}


def evaluate_epistemic_efe(
    *,
    confidence: float,
    margin: float,
    conformal_set_size: int,
    posterior: HandlerPosterior,
    reversibility: str = "read",
    base_consequence: float = 0.15,
    missing_critical_info: bool = False,
) -> EFEDecision:
    """Evaluate 1-step discrete Expected Free Energy G(a) in pure NumPy."""
    conf = max(0.0, min(1.0, float(confidence)))
    marg = max(0.0, min(1.0, float(margin)))
    cons = max(0.0, min(1.0, float(base_consequence)))

    ambig_w = 0.03
    if conformal_set_size == 0 or conf < 0.65:
        ambig_w += 0.80
    elif conformal_set_size >= 2:
        ambig_w += 0.65
    elif marg < 0.12:
        ambig_w += 0.35
    if missing_critical_info:
        ambig_w += 0.70

    unrel_w = 0.03
    if posterior.regime == "degraded":
        unrel_w += 0.75 * posterior.failure_prob_upper
    elif posterior.regime == "mixed":
        unrel_w += 0.30 * (1.0 - posterior.mean_reliability)
    elif posterior.regime == "cold_start":
        unrel_w += (0.55 if reversibility != "read" else 0.10) * posterior.ci90_width

    risk_w = 0.02
    if reversibility == "irreversible":
        risk_w += 0.65 * max(cons, 0.5)
    elif reversibility == "compensable":
        risk_w += 0.35 * cons
    elif reversibility == "reversible":
        risk_scale = (
            0.10
            if (posterior.regime == "healthy" and conformal_set_size == 1 and conf >= 0.70)
            else 0.45
        )
        risk_w += risk_scale * cons
    else:
        risk_w += 0.05 * cons

    max_hazard = max(ambig_w, unrel_w, risk_w)
    clear_w = max(0.04, conf * (1.0 - min(0.92, max_hazard)))

    raw_q = np.array([clear_w, ambig_w, unrel_w, risk_w], dtype=np.float64)
    q_s = raw_q / np.sum(raw_q)

    action_efe: dict[str, dict[str, float]] = {}
    best_act: EFEAction = "execute"
    best_g = float("inf")

    for act, a_mat in _ACTION_LIKELIHOODS.items():
        q_o = a_mat @ q_s
        epistemic_gain = max(0.0, _entropy(q_o) - float(np.dot(q_s, _COND_ENTROPY[act])))
        pragmatic_value = float(np.dot(q_o, _LN_PREF))
        g_val = -epistemic_gain - pragmatic_value
        action_efe[act] = {
            "G": round(g_val, 4),
            "epistemic_gain": round(epistemic_gain, 4),
            "pragmatic_value": round(pragmatic_value, 4),
        }
        if g_val < best_g:
            best_g = g_val
            best_act = act

    if best_act == "execute":
        advisory: EpistemicAdvisory = "proceed"
    elif best_act == "clarify":
        advisory = "clarify"
    else:
        advisory = "investigate_first"

    belief_dict = {
        "clear_safe": round(float(q_s[0]), 4),
        "ambiguous_intent": round(float(q_s[1]), 4),
        "unreliable_handler": round(float(q_s[2]), 4),
        "high_risk_action": round(float(q_s[3]), 4),
    }

    rationale = (
        f"EFE selects '{best_act}' (G={best_g:.3f}, advisory={advisory}) under belief "
        f"clear={belief_dict['clear_safe']:.2f}, ambig={belief_dict['ambiguous_intent']:.2f}, "
        f"unrel={belief_dict['unreliable_handler']:.2f}, risk={belief_dict['high_risk_action']:.2f} "
        f"[conformal_size={conformal_set_size}, posterior_regime={posterior.regime}, "
        f"mean_rel={posterior.mean_reliability:.2f}, ci90={posterior.ci90_width:.2f}]"
    )

    return EFEDecision(
        recommended_action=best_act,
        epistemic_advisory=advisory,
        belief_state=belief_dict,
        action_efe=action_efe,
        rationale=rationale,
    )
