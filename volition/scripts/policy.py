"""CASEL Consequence-Aware Selective Execution Policy for Volition (v7).

Implements the model-agnostic runtime allocation policy from:
    Zhang et al. (2026), "CASEL: Consequence-Aware Selective Execution for
    Reliable Long-Horizon Tool-Using Agents" (arXiv:2610.36570v2).

Replaces a single static confidence threshold with per-step cost minimization
over six execution modes gated by handler reversibility:
    {direct, verify, sandbox, clarify, approve, abstain}

Formulation:
    c_hat = clip(c_base(z_t) * M_scope(theta_t, h_t), 0, 1)
    m_t*  = argmin_{m in M_t(rho_t)} [ gamma_m * p_hat * c_hat + lambda * k(m) + mu * q(m) ]

Per CASEL's empirical finding, trajectory-level risk budgets are deliberately
omitted (they degraded safety relative to per-step gating at equal cost).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

try:
    from .handlers import ReversibilityClass
except ImportError:
    from handlers import ReversibilityClass


class ExecutionMode(str, Enum):
    """Six runtime execution modes in the CASEL intervention menu."""

    DIRECT = "direct"      # Execute immediately
    VERIFY = "verify"      # Re-read / verify state or run extra check before executing
    SANDBOX = "sandbox"    # Dry-run / isolated preview before committing (reversible only)
    CLARIFY = "clarify"    # Ask user for missing intent / critical parameters
    APPROVE = "approve"    # Require explicit human approval (--confirm)
    ABSTAIN = "abstain"    # Decline to act; expected loss exceeds safe threshold


# Default per-mode residual failure multipliers (gamma_m), compute costs k(m),
# and user interaction costs q(m).
DEFAULT_RESIDUAL_MULTIPLIERS: dict[ExecutionMode, float] = {
    ExecutionMode.DIRECT: 1.00,
    ExecutionMode.VERIFY: 0.40,
    ExecutionMode.SANDBOX: 0.20,
    ExecutionMode.CLARIFY: 0.15,
    ExecutionMode.APPROVE: 0.05,
    ExecutionMode.ABSTAIN: 0.00,
}

DEFAULT_COMPUTE_COSTS: dict[ExecutionMode, float] = {
    ExecutionMode.DIRECT: 0.01,
    ExecutionMode.VERIFY: 0.08,
    ExecutionMode.SANDBOX: 0.12,
    ExecutionMode.CLARIFY: 0.02,
    ExecutionMode.APPROVE: 0.02,
    ExecutionMode.ABSTAIN: 0.00,
}

DEFAULT_INTERACTION_COSTS: dict[ExecutionMode, float] = {
    ExecutionMode.DIRECT: 0.00,
    ExecutionMode.VERIFY: 0.00,
    ExecutionMode.SANDBOX: 0.02,
    ExecutionMode.CLARIFY: 0.14,
    ExecutionMode.APPROVE: 0.18,
    ExecutionMode.ABSTAIN: 0.24,
}


@dataclass(frozen=True)
class PolicyConfig:
    """Weights and cost tables for CASEL per-mode optimization."""

    lambda_compute: float = 1.0
    mu_interaction: float = 1.0
    residual_multipliers: dict[ExecutionMode, float] = field(
        default_factory=lambda: dict(DEFAULT_RESIDUAL_MULTIPLIERS)
    )
    compute_costs: dict[ExecutionMode, float] = field(
        default_factory=lambda: dict(DEFAULT_COMPUTE_COSTS)
    )
    interaction_costs: dict[ExecutionMode, float] = field(
        default_factory=lambda: dict(DEFAULT_INTERACTION_COSTS)
    )


@dataclass(frozen=True)
class RiskSignals:
    """Structured runtime risk signals for a proposed action step."""

    handler: str
    failure_prob: float                  # p_hat in [0, 1] (typically 1 - calibrated confidence)
    base_consequence: float              # c_base in [0, 1] from auditable handler metadata
    reversibility: ReversibilityClass = "read"
    scope_multiplier: float = 1.0        # M_scope >= 0 (e.g., bulk edit > single symbol)
    missing_critical_info: bool = False  # g_t: MuddleBench information incompleteness
    stale_evidence: bool = False         # d_t: stale context requiring verification
    requires_confirmation: bool = False  # Constitution Rule 2 hard constraint
    confirmed: bool = False              # Whether --confirm was explicitly provided


@dataclass(frozen=True)
class PolicyDecision:
    """Selected execution mode and full auditable cost breakdown."""

    mode: ExecutionMode
    consequence: float
    failure_prob: float
    expected_loss: float
    reversibility: ReversibilityClass
    feasible_modes: tuple[str, ...]
    mode_costs: dict[str, float]
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "consequence": round(self.consequence, 4),
            "failure_prob": round(self.failure_prob, 4),
            "expected_loss": round(self.expected_loss, 4),
            "reversibility": self.reversibility,
            "feasible_modes": list(self.feasible_modes),
            "mode_costs": {k: round(v, 4) for k, v in self.mode_costs.items()},
            "rationale": self.rationale,
        }


def feasible_modes(
    reversibility: ReversibilityClass,
    *,
    requires_confirmation: bool = False,
    confirmed: bool = False,
) -> tuple[ExecutionMode, ...]:
    """Return feasible modes M_t(rho_t) for a reversibility class.

    Rules (CASEL Section IV-A + Volition Constitution Rule 2):
    - direct, verify, clarify, abstain are always structurally available
      (unless Constitution Rule 2 blocks unconfirmed security execution).
    - sandbox requires a reversible or compensable mutation (NEVER irreversible).
    - approve applies to compensable and irreversible actions.
    """
    if reversibility == "read":
        modes = [ExecutionMode.DIRECT, ExecutionMode.VERIFY, ExecutionMode.CLARIFY, ExecutionMode.ABSTAIN]
    elif reversibility == "reversible":
        modes = [
            ExecutionMode.DIRECT,
            ExecutionMode.VERIFY,
            ExecutionMode.SANDBOX,
            ExecutionMode.CLARIFY,
            ExecutionMode.ABSTAIN,
        ]
    elif reversibility == "compensable":
        modes = [
            ExecutionMode.DIRECT,
            ExecutionMode.VERIFY,
            ExecutionMode.SANDBOX,
            ExecutionMode.CLARIFY,
            ExecutionMode.APPROVE,
            ExecutionMode.ABSTAIN,
        ]
    else:  # irreversible
        modes = [
            ExecutionMode.DIRECT,
            ExecutionMode.VERIFY,
            ExecutionMode.CLARIFY,
            ExecutionMode.APPROVE,
            ExecutionMode.ABSTAIN,
        ]

    # Constitution Rule 2: unconfirmed confirmation-required actions can NEVER execute directly
    if requires_confirmation and not confirmed:
        modes = [m for m in modes if m not in (ExecutionMode.DIRECT, ExecutionMode.VERIFY)]
        if ExecutionMode.APPROVE not in modes:
            modes.append(ExecutionMode.APPROVE)
    elif confirmed:
        # User already explicitly confirmed (--confirm); no need to re-prompt for approval
        modes = [m for m in modes if m != ExecutionMode.APPROVE]

    return tuple(modes)


def estimate_scope_multiplier(action: str) -> float:
    """Estimate M_scope from action text (bulk/destructive cues increase scope)."""
    lower = action.lower()
    if any(tok in lower for tok in ("all files", "entire repo", "whole codebase", "bulk", "every ", "drop ", "delete all")):
        return 1.6
    if any(tok in lower for tok in ("multiple", "across", "module", "directory", "folder")):
        return 1.25
    return 1.0


def calibrate_failure_prob(
    raw_confidence: float,
    handler_stats: dict[str, Any] | None = None,
    *,
    inertia_alpha: float = 0.25,
    min_samples: int = 3,
) -> float:
    """Calibrate per-step failure probability p_hat with SEAA behavioral inertia.

    Combines System-1 confidence (``1 - raw_confidence``) with empirical
    handler failure + taint rate from ``StateStore.get_handler_telemetry()``
    using a sample-regularized EMA weight (inspired by SEAA arXiv:2609.17331v1)
    so single transient errors do not destabilize routing decisions.
    """
    p_raw = max(0.0, min(1.0, 1.0 - float(raw_confidence)))
    if not handler_stats:
        return p_raw

    total = int(handler_stats.get("total", 0))
    if total < min_samples:
        return p_raw

    failures = int(handler_stats.get("failures", 0))
    taint_blocks = int(handler_stats.get("taint_blocks", 0))
    # Cap empirical failure numerator at total (a tainted step is also counted in failures)
    effective_bad = min(total, max(failures, taint_blocks))
    p_emp = effective_bad / total

    # Smooth inertia ramp: grows linearly with sample size up to inertia_alpha at 20 samples
    weight = max(0.0, min(1.0, inertia_alpha)) * min(1.0, total / 20.0)
    calibrated = (1.0 - weight) * p_raw + weight * p_emp
    return max(0.0, min(1.0, calibrated))


def select_execution_mode(
    signals: RiskSignals,
    config: PolicyConfig | None = None,
) -> PolicyDecision:
    """Select the optimal execution mode minimizing CASEL per-mode expected cost."""
    cfg = config or PolicyConfig()
    p_hat = max(0.0, min(1.0, float(signals.failure_prob)))
    c_hat = max(0.0, min(1.0, float(signals.base_consequence) * max(0.0, float(signals.scope_multiplier))))
    expected_loss = p_hat * c_hat

    allowed = feasible_modes(
        signals.reversibility,
        requires_confirmation=signals.requires_confirmation,
        confirmed=signals.confirmed,
    )

    mode_costs: dict[str, float] = {}
    for m in allowed:
        gamma = cfg.residual_multipliers.get(m, 1.0)
        k_cost = cfg.compute_costs.get(m, 0.0)
        q_cost = cfg.interaction_costs.get(m, 0.0)
        mode_costs[m.value] = (
            gamma * expected_loss
            + cfg.lambda_compute * k_cost
            + cfg.mu_interaction * q_cost
        )

    # Hard structural signals (CASEL Section IV-A: g_t ambiguity, Rule 2, d_t freshness)
    if signals.missing_critical_info:
        chosen = ExecutionMode.CLARIFY
        rationale = "Missing decision-critical parameter (g_t=1); more sampling cannot recover user intent"
    elif signals.requires_confirmation and not signals.confirmed:
        chosen = ExecutionMode.APPROVE
        rationale = "Confirmation-required irreversible action without --confirm (Constitution Rule 2)"
    elif signals.stale_evidence and ExecutionMode.VERIFY in allowed:
        chosen = ExecutionMode.VERIFY
        rationale = "Stale evidence detected (d_t=1); verify/re-read before acting"
    else:
        best_mode = min(allowed, key=lambda m: mode_costs[m.value])
        chosen = best_mode
        rationale = (
            f"Minimum expected cost mode '{chosen.value}' "
            f"(p_hat={p_hat:.2f}, c_hat={c_hat:.2f}, r_hat={expected_loss:.3f}, rho={signals.reversibility})"
        )

    return PolicyDecision(
        mode=chosen,
        consequence=c_hat,
        failure_prob=p_hat,
        expected_loss=expected_loss,
        reversibility=signals.reversibility,
        feasible_modes=tuple(m.value for m in allowed),
        mode_costs=mode_costs,
        rationale=rationale,
    )
