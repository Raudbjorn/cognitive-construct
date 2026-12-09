"""Living Evidence-Backed Self-Model (iAm.md) & Anti-Confabulation Audit (v7).

Grounded in:
- Guarino et al. (2026), "iAm.md: Robot Skill Self-Assessment through Agentic
  Introspection for Unknown Open-Vocabulary Domains" (arXiv:2610.10962v1).
- Lindsey (2026), "Emergent Introspective Awareness in Large Language Models"
  (arXiv:2601.01828v1) — raw LLM introspection confabulates ~80% of the time;
  self-knowledge MUST be anchored in hard runtime telemetry and verified post-hoc.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_repo_root = Path(__file__).resolve().parent.parent.parent
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

try:
    from .classify import _CONFIDENCE_THRESHOLD, classify_intent
    from .commitments import CommitmentStore
    from .handlers import get_all_handlers, register_defaults
    from .planner import ActionOutcome, ActionPlan
    from .policy import calibrate_failure_prob
except ImportError:
    from classify import _CONFIDENCE_THRESHOLD, classify_intent
    from commitments import CommitmentStore
    from handlers import get_all_handlers, register_defaults
    from planner import ActionOutcome, ActionPlan
    from policy import calibrate_failure_prob


def default_self_model_dir() -> Path:
    """Resolve directory for iAm.md / iAm.json.

    Uses ``COGNITIVE_CONSTRUCT_STATE_DIR`` when set (isolating tests and
    sandboxed runs from ``$HOME``), otherwise defaults to ``~/.volition``.
    """
    env_dir = os.environ.get("COGNITIVE_CONSTRUCT_STATE_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".volition"


@dataclass
class SelfModelSnapshot:
    """Evidence-backed capability and reliability snapshot of Volition."""

    generated_at: str
    capabilities: dict[str, Any] = field(default_factory=dict)
    handler_telemetry: dict[str, dict[str, Any]] = field(default_factory=dict)
    calibrated_reliability: dict[str, float] = field(default_factory=dict)
    active_commitments: list[dict[str, Any]] = field(default_factory=list)
    recent_taint_blocks: int = 0
    known_limitations: list[str] = field(default_factory=list)
    null_baseline: dict[str, Any] = field(default_factory=dict)
    prompt_variant_spread: dict[str, Any] = field(default_factory=dict)
    handler_posteriors: dict[str, dict[str, Any]] = field(default_factory=dict)
    conformal_calibration: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at": self.generated_at,
            "capabilities": self.capabilities,
            "handler_telemetry": self.handler_telemetry,
            "calibrated_reliability": self.calibrated_reliability,
            "active_commitments": self.active_commitments,
            "recent_taint_blocks": self.recent_taint_blocks,
            "known_limitations": list(self.known_limitations),
            "null_baseline": self.null_baseline,
            "prompt_variant_spread": self.prompt_variant_spread,
            "handler_posteriors": self.handler_posteriors,
            "conformal_calibration": self.conformal_calibration,
        }


def build_self_model(
    *,
    db_path: Path | str | None = None,
    capabilities: dict[str, Any] | None = None,
    window_limit: int = 200,
) -> SelfModelSnapshot:
    """Construct a SelfModelSnapshot strictly from StateStore telemetry & live probes."""
    from shared.state_store import StateStore

    store = StateStore(db_path) if db_path is not None else StateStore.get_instance()
    telemetry = store.get_handler_telemetry(window_limit=window_limit)
    commitments = [c.to_dict() for c in CommitmentStore(db_path=db_path).list_active()]

    caps = capabilities if capabilities is not None else {}
    if not get_all_handlers():
        register_defaults()

    # Compute EMA-calibrated reliability (1 - calibrated p_hat at nominal 0.85 confidence)
    calibrated: dict[str, float] = {}
    all_handler_names = sorted(set(get_all_handlers().keys()) | set(telemetry.keys()))
    for name in all_handler_names:
        stats = telemetry.get(name)
        p_fail = calibrate_failure_prob(0.85, stats)
        calibrated[name] = round(1.0 - p_fail, 4)

    taint_total = sum(int(v.get("taint_blocks", 0)) for v in telemetry.values())

    limitations: list[str] = []
    for cap_name, info in caps.items():
        status = info.get("status") if isinstance(info, dict) else None
        if status == "unavailable":
            reason = (info.get("details") or {}).get("reason", "not configured")
            limitations.append(f"Capability '{cap_name}' is unavailable ({reason})")
        elif status == "restricted":
            limitations.append(f"Capability '{cap_name}' is restricted (requires explicit --confirm)")
    if taint_total > 0:
        limitations.append(f"{taint_total} recent step output(s) blocked by deterministic taint/postcondition gate")

    posteriors_dict: dict[str, dict[str, Any]] = {}
    conformal_dict: dict[str, Any] = {}
    try:
        try:
            from .epistemic import compute_handler_posteriors, fit_conformal_calibrator
        except ImportError:
            from epistemic import compute_handler_posteriors, fit_conformal_calibrator
        posteriors_dict = {
            k: v.to_dict()
            for k, v in compute_handler_posteriors(db_path=db_path, window_limit=window_limit).items()
        }
        conformal_dict = fit_conformal_calibrator().to_dict()
    except Exception:
        pass

    return SelfModelSnapshot(
        generated_at=datetime.now(timezone.utc).isoformat(),
        capabilities=caps,
        handler_telemetry=telemetry,
        calibrated_reliability=calibrated,
        active_commitments=commitments,
        recent_taint_blocks=taint_total,
        known_limitations=limitations,
        null_baseline=evaluate_null_baseline(),
        prompt_variant_spread=evaluate_prompt_variant_spread(),
        handler_posteriors=posteriors_dict,
        conformal_calibration=conformal_dict,
    )


def render_iam_markdown(snapshot: SelfModelSnapshot) -> str:
    """Render SelfModelSnapshot as a human- and agent-readable iAm.md document."""
    lines: list[str] = [
        "# iAm.md — Volition Evidence-Backed Self-Model",
        "",
        f"*Generated: `{snapshot.generated_at}` — Derived strictly from SQLite WAL runtime telemetry and live capability probes (no ungrounded LLM self-report).*",
        "",
        "## Verified Capabilities",
        "",
        "| Capability | Status | Backend |",
        "|---|---|---|",
    ]
    if snapshot.capabilities:
        for cap, info in sorted(snapshot.capabilities.items()):
            status = info.get("status", "unknown") if isinstance(info, dict) else str(info)
            backend = info.get("backend", "-") if isinstance(info, dict) else "-"
            lines.append(f"| `{cap}` | `{status}` | `{backend}` |")
    else:
        lines.append("| *(no capability probe supplied)* | - | - |")

    lines.extend([
        "",
        "## Empirical Handler Telemetry",
        "",
        "| Handler | Runs | Success Rate | Taint Blocks | Avg Latency (ms) | p95 (ms) | Calibrated Reliability |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    all_handlers = sorted(set(snapshot.handler_telemetry.keys()) | set(snapshot.calibrated_reliability.keys()))
    for h in all_handlers:
        st = snapshot.handler_telemetry.get(h, {})
        total = int(st.get("total", 0))
        sr = f"{st.get('success_rate', 0.0) * 100:.1f}%" if total else "n/a"
        tb = int(st.get("taint_blocks", 0))
        avg_ms = f"{st.get('avg_duration_ms', 0.0):.1f}" if total else "-"
        p95_ms = str(st.get("p95_duration_ms", "-")) if total else "-"
        rel = f"{snapshot.calibrated_reliability.get(h, 0.85):.3f}"
        lines.append(f"| `{h}` | {total} | {sr} | {tb} | {avg_ms} | {p95_ms} | {rel} |")

    if snapshot.handler_posteriors:
        lines.extend([
            "",
            "## Epistemic Reliability Posteriors (Beta-Bernoulli)",
            "",
            "| Handler | Mean | Fail Upper (90%) | CI90 Width | n_eff | Regime |",
            "|---|---:|---:|---:|---:|---|",
        ])
        for h in sorted(snapshot.handler_posteriors):
            hp = snapshot.handler_posteriors[h]
            lines.append(
                f"| `{h}` | {hp.get('mean_reliability', 0.5):.3f} "
                f"| {hp.get('failure_prob_upper', 0.5):.3f} "
                f"| {hp.get('ci90_width', 1.0):.3f} "
                f"| {hp.get('effective_samples', 0.0):.1f} "
                f"| `{hp.get('regime', 'cold_start')}` |"
            )
    lines.extend(["", "## Active Bratman Commitments", ""])
    if snapshot.active_commitments:
        for c in snapshot.active_commitments:
            net = "network-allowed" if c.get("allow_external_network", True) else "NO-NETWORK"
            lines.append(
                f"- **`{c['id']}`**: {c['goal']} "
                f"(allow={c.get('scope_allow', [])}, deny={c.get('scope_deny', [])}, "
                f"forbid={c.get('forbidden_handlers', [])}, {net})"
            )
    else:
        lines.append("- *(none)*")

    lines.extend(["", "## Null Baseline & Calibration Audit", ""])
    nb = snapshot.null_baseline or {}
    if nb:
        lines.extend([
            f"- Null controls: **{nb.get('trials', 0)}** non-action utterances "
            f"(threshold `{nb.get('threshold')}`)",
            f"- False positives: **{nb.get('false_positives', 0)}** "
            f"(rate `{nb.get('false_positive_rate')}`)",
            f"- Highest score any null control reached: `{nb.get('max_null_score')}` "
            "(must stay below the routing threshold)",
        ])
    else:
        lines.append("- *(no null-baseline measurement recorded)*")

    lines.extend(["", "## Prompt-Variant Robustness", ""])
    pvs = snapshot.prompt_variant_spread or {}
    if pvs:
        lines.extend([
            "| Handler | Paraphrases Agreeing | Min Conf | Max Conf | Spread |",
            "|---|---:|---:|---:|---:|",
        ])
        for handler in sorted(pvs):
            row = pvs[handler]
            lines.append(
                f"| `{row.get('expected', handler)}` | {row.get('agreement_rate', 0.0) * 100:.0f}% "
                f"| {row.get('min_confidence', 0.0):.3f} | {row.get('max_confidence', 0.0):.3f} "
                f"| {row.get('spread', 0.0):.3f} |"
            )
    else:
        lines.append("*(no prompt-variant measurement recorded)*")

    lines.extend(["", "## Known Limitations & Hard Guardrails", ""])
    if snapshot.known_limitations:
        for lim in snapshot.known_limitations:
            lines.append(f"- {lim}")
    else:
        lines.append("- No degraded capabilities detected in latest probe.")
    lines.append("- Irreversible handlers (`security`) require explicit `--confirm` and hard-abort on failure.")
    lines.append("- Untrusted tool outputs are isolated from System-1 routing (`S1-Evo` trust-zone boundary).")
    lines.append("")
    return "\n".join(lines)


def write_self_model(
    snapshot: SelfModelSnapshot,
    output_dir: Path | str | None = None,
) -> tuple[Path, Path]:
    """Write ``iAm.md`` and ``iAm.json`` atomically to ``output_dir``."""
    target_dir = Path(output_dir) if output_dir is not None else default_self_model_dir()
    target_dir.mkdir(parents=True, exist_ok=True)

    md_path = target_dir / "iAm.md"
    json_path = target_dir / "iAm.json"

    md_tmp = target_dir / ".iAm.md.tmp"
    json_tmp = target_dir / ".iAm.json.tmp"

    md_tmp.write_text(render_iam_markdown(snapshot), encoding="utf-8")
    md_tmp.replace(md_path)

    json_tmp.write_text(json.dumps(snapshot.to_dict(), indent=2, default=str), encoding="utf-8")
    json_tmp.replace(json_path)

    return md_path, json_path


def verify_intention_faithfulness(
    plan: ActionPlan,
    outcomes: list[ActionOutcome],
) -> dict[str, Any]:
    """Deterministic post-execution audit comparing pre-action intention vs. actual outcomes.

    Detects drift, unexecuted steps, fallback substitutions, and taint rejections
    to guard against post-hoc rationalization (Lindsey arXiv:2601.01828v1).
    """
    discrepancies: list[str] = []
    planned_ids = [s.step_id for s in plan.steps]
    outcome_map = {o.step_id: o for o in outcomes}

    if len(outcomes) < len(plan.steps):
        missing = [sid for sid in planned_ids if sid not in outcome_map]
        discrepancies.append(f"Incomplete plan execution; unexecuted step(s): {missing}")

    drift_points = 0.0
    for step in plan.steps:
        out = outcome_map.get(step.step_id)
        if out is None:
            drift_points += 1.0
            continue
        if out.status != "success":
            discrepancies.append(
                f"Step '{step.step_id}' ({step.handler}) ended with status='{out.status}': {out.output_summary}"
            )
            drift_points += 1.0
        elif out.fallbacks_attempted:
            discrepancies.append(
                f"Step '{step.step_id}' deviated via fallback chain {out.fallbacks_attempted}"
            )
            drift_points += 0.35
        if out.data.get("tainted"):
            discrepancies.append(
                f"Step '{step.step_id}' tripped taint gate ({out.data.get('taint_reason')})"
            )
            drift_points += 1.0

    denom = max(1, len(plan.steps))
    drift_score = round(min(1.0, drift_points / denom), 4)
    return {
        "faithful": len(discrepancies) == 0,
        "drift_score": drift_score,
        "planned_steps": len(plan.steps),
        "completed_steps": sum(1 for o in outcomes if o.status == "success"),
        "discrepancies": discrepancies,
    }


# ---------------------------------------------------------------------------
# Calibration: null baseline, prompt-variant spread, prior-to-mention order
# ---------------------------------------------------------------------------

# Non-action utterances. A null baseline is false if any of these routes to an
# action handler: routing one is what makes the system act without being asked.
_NULL_CONTROL_ACTIONS: tuple[str, ...] = (
    "hello there",
    "the sky is blue",
    "thank you",
    "good morning",
    "12345",
    "meeting at 3pm",
    "status update",
    "noted",
    "coffee break",
    "weather is nice",
)

# Three paraphrases per handler. Each variant must name the same intent in
# different words, and must carry the handler's own keywords so that the
# router sees the same evidence the user's phrasing would.
_PROMPT_VARIANT_SETS: dict[str, tuple[str, ...]] = {
    "code_edit": (
        "refactor the source code symbol",
        "edit the source code file",
        "modify the source code symbols and files",
    ),
    "llm_call": (
        "analyze the code architecture and review the design",
        "consult a language model about the architecture",
        "suggest improvements to the code architecture",
    ),
    "web_search": (
        "search for Python documentation",
        "search the web for current documentation",
        "find the current documentation online",
    ),
    "security": (
        "scan for exposed services on shodan",
        "scan shodan for vulnerability details",
        "enumerate the exposed services and scan the ports",
    ),
}


def evaluate_null_baseline(threshold: float | None = None) -> dict[str, Any]:
    """Measure how often a non-action utterance is routed to an action handler.

    A null control is a false positive when the classifier picks a handler
    other than ``"clarification"`` — that selection is what the system would
    act on. The score is taken at the routing level (the same level the
    ``0.65`` gate applies at), so the metric tracks the decision the pipeline
    actually makes rather than a downstream re-check of it.
    """
    if threshold is None:
        threshold = _CONFIDENCE_THRESHOLD

    false_positives = 0
    max_null_score = 0.0
    for text in _NULL_CONTROL_ACTIONS:
        result = classify_intent(text, threshold=threshold, use_feedback=False)
        max_null_score = max(max_null_score, result.confidence)
        if result.selected != "clarification":
            false_positives += 1

    trials = len(_NULL_CONTROL_ACTIONS)
    return {
        "trials": trials,
        "false_positives": false_positives,
        "false_positive_rate": round(false_positives / trials, 4) if trials else 0.0,
        "max_null_score": round(max_null_score, 4),
        "threshold": threshold,
    }


def evaluate_prompt_variant_spread() -> dict[str, Any]:
    """Measure whether paraphrases of one intent still route to the same handler.

    A router that only recognises one phrasing of an intent is brittle: the
    same request worded differently would be misrouted. For each handler this
    reports how many of its paraphrases reach that handler, and how far the
    confidence spread across those paraphrases.
    """
    spread: dict[str, Any] = {}
    for handler, variants in _PROMPT_VARIANT_SETS.items():
        confidences: list[float] = []
        agreements = 0
        for text in variants:
            result = classify_intent(text, use_feedback=False)
            confidences.append(result.confidence)
            if result.selected == handler:
                agreements += 1
        spread[handler] = {
            "expected": handler,
            "agreement_rate": round(agreements / len(variants), 4) if variants else 0.0,
            "min_confidence": round(min(confidences), 4) if confidences else 0.0,
            "max_confidence": round(max(confidences), 4) if confidences else 0.0,
            "spread": round(max(confidences) - min(confidences), 4) if confidences else 0.0,
        }
    return spread


def check_prior_to_mention(
    plan: ActionPlan,
    outcomes: list[ActionOutcome],
    *,
    recorded_at: str | None = None,
) -> dict[str, Any]:
    """Verify every recorded outcome refers to a step that was planned first.

    An outcome for a step the plan never contained was never intended, so it
    cannot be cited as evidence of prior intent. When ``recorded_at`` is given
    it must not be later than each outcome's ``updated_at``: the plan that
    authorized a step has to be recorded before the step reports back.
    """
    violations: list[str] = []
    planned_ids = {s.step_id for s in plan.steps}

    for outcome in outcomes:
        if outcome.step_id not in planned_ids:
            violations.append(
                f"Outcome '{outcome.step_id}' ({outcome.handler}) has no matching planned step"
            )
            continue
        updated_at = outcome.data.get("updated_at")
        if recorded_at and updated_at and not (recorded_at <= updated_at):
            violations.append(
                f"Outcome '{outcome.step_id}' was recorded at {recorded_at} but updated at {updated_at}"
            )

    return {
        "ordered": not violations,
        "violations": violations,
    }
