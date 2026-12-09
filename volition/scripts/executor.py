"""Execution Engine for Volition.

Processes validated ActionPlans step-by-step in topological order,
with fallback chain recovery and outcome logging.

See SPEC.md Sections 3.5, 3.6 and Phase 4-5.
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import os
import sqlite3
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

try:
    from .handlers import get_handler
    from .planner import ActionOutcome, ActionPlan, PlanStep, resolve_inputs, topological_sort
    from .recovery import FactLedger, RecoveryController, RecoveryMode
except ImportError:
    from handlers import get_handler
    from planner import ActionOutcome, ActionPlan, PlanStep, resolve_inputs, topological_sort
    from recovery import FactLedger, RecoveryController, RecoveryMode

logger = logging.getLogger(__name__)

# Event emission outcomes
EVENT_PUBLISHED = "published"
EVENT_MEMBRANE_REJECTED = "membrane_rejected"
EVENT_PUBLISH_FAILED = "publish_failed"
EVENT_UNAVAILABLE = "unavailable"

# Ensure shared is importable
_repo_root = Path(__file__).resolve().parent.parent.parent
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

_DEFAULT_VOLITION_DIR = Path.home() / ".volition"
VOLITION_DIR = _DEFAULT_VOLITION_DIR
AUDIT_LOG = VOLITION_DIR / "audit.log"


# ---------------------------------------------------------------------------
# Audit logging (Constitution Rule 7: log before acting)
# ---------------------------------------------------------------------------

def _resolve_volition_dir() -> Path:
    """Resolve the Volition state directory.

    Honors an explicitly overridden ``VOLITION_DIR`` (tests), then
    ``COGNITIVE_CONSTRUCT_STATE_DIR`` (sandboxed runs), then ``~/.volition``.
    """
    if VOLITION_DIR != _DEFAULT_VOLITION_DIR:
        return VOLITION_DIR
    env_dir = os.environ.get("COGNITIVE_CONSTRUCT_STATE_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    return VOLITION_DIR


def _audit_log_path() -> Path:
    """Resolve the audit log path (patched ``AUDIT_LOG`` wins)."""
    if AUDIT_LOG != _DEFAULT_VOLITION_DIR / "audit.log":
        return AUDIT_LOG
    return _resolve_volition_dir() / "audit.log"


def _ensure_dir() -> None:
    """Create the Volition state directory if needed."""
    _resolve_volition_dir().mkdir(parents=True, exist_ok=True)


def _audit_plan(plan: ActionPlan, status: str = "started") -> None:
    """Write plan to audit log."""
    _ensure_dir()
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "plan_id": plan.plan_id,
        "status": status,
        "action": plan.original_action,
        "steps": [
            {"step_id": s.step_id, "handler": s.handler, "action": s.action}
            for s in plan.steps
        ],
    }
    with open(_audit_log_path(), "a") as f:
        f.write(json.dumps(entry, default=str) + "\n")


def _audit_outcome(outcome: ActionOutcome) -> None:
    """Write step outcome to audit log."""
    _ensure_dir()
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "plan_id": outcome.plan_id,
        "step_id": outcome.step_id,
        "handler": outcome.handler,
        "status": outcome.status,
        "duration_ms": outcome.duration_ms,
        "fallbacks_attempted": outcome.fallbacks_attempted,
    }
    with open(_audit_log_path(), "a") as f:
        f.write(json.dumps(entry, default=str) + "\n")


def _gate_refusal_outcome(
    plan: ActionPlan,
    step: PlanStep | None,
    gate: str,
) -> ActionOutcome:
    """Build the fail-closed outcome for a refused execution event.

    A refusal blocks the step; the cause is kept distinguishable so a
    transient storage failure is not reported as a policy block.
    """
    rejected = gate == EVENT_MEMBRANE_REJECTED
    return ActionOutcome(
        plan_id=plan.plan_id,
        step_id=step.step_id if step else "plan",
        handler=step.handler if step else "unknown",
        status="error",
        duration_ms=0,
        output_summary=(
            "Blocked by volition membrane policy"
            if rejected
            else "Event publication failed"
        ),
        data={
            "status": "error",
            "membrane_rejected": rejected,
            "event_refusal_reason": "membrane" if rejected else "storage",
            "event_publish_failed": not rejected,
        },
    )


# ---------------------------------------------------------------------------
# Event emission
# ---------------------------------------------------------------------------

def _emit_event(event_type_name: str, payload: dict[str, Any]) -> str:
    """Emit and persist an event via shared.events + shared.state_store.

    Returns one of:
      "published"         - event persisted
      "membrane_rejected" - the volition membrane refused this event type
      "publish_failed"    - persistence failed (storage error, not a policy block)
      "unavailable"       - the shared event subsystem is absent (ImportError)

    ``publish_event`` collapses membrane rejection and storage failure into
    ``False``, so the membrane is re-checked here to keep a policy block
    distinguishable from a transient database error.
    """
    try:
        from shared.events import EventType, create_event
        from shared.membrane import get_membrane
        from shared.state_store import publish_event

        event_type = EventType(event_type_name)
        event = create_event(
            event_type=event_type,
            source_skill="volition",
            payload=payload,
        )
        membrane = get_membrane("volition")
        if publish_event(event, membrane=membrane):
            return EVENT_PUBLISHED
        if membrane is not None and not membrane.validate_emission(event):
            logger.warning("Membrane %s rejected event %s", membrane.name, event_type_name)
            return EVENT_MEMBRANE_REJECTED
        logger.warning("Failed to persist event %s", event_type_name)
        return EVENT_PUBLISH_FAILED
    except ImportError:
        return EVENT_UNAVAILABLE
    except Exception:
        logger.debug("Event emission failed: %s", event_type_name, exc_info=True)
        return EVENT_PUBLISH_FAILED


def _record_feedback(
    handler: str,
    status: str,
    context: dict[str, Any] | None = None,
) -> None:
    """Record implicit feedback signal (best-effort).

    Success → useful, error → not_useful, fallback → partial.
    """
    try:
        from shared.feedback import FeedbackSignal, SignalType, FeedbackCollector

        signal_map = {
            "success": SignalType.USEFUL,
            "error": SignalType.NOT_USEFUL,
            "fallback_used": SignalType.PARTIAL,
        }
        signal_type = signal_map.get(status, SignalType.PARTIAL)

        signal = FeedbackSignal(
            event_id=uuid4(),
            signal_type=signal_type,
            source=handler,
            context=context or {},
        )
        collector = FeedbackCollector.get_instance()
        if hasattr(collector, "record_sync"):
            collector.record_sync(signal)
        else:
            collector._update_scores(signal)
    except ImportError:
        pass
    except Exception:
        logger.debug("Feedback recording failed for handler '%s'", handler, exc_info=True)


def _log_to_inland_empire(plan: ActionPlan, outcomes: list[ActionOutcome]) -> None:
    """Log completed action to Inland Empire via synergy bus (fire-and-forget)."""
    try:
        from shared.synergies import volition_log_action

        success_count = sum(1 for o in outcomes if o.status == "success")
        volition_log_action(
            action_type="plan_execution",
            description=plan.original_action,
            metadata={
                "plan_id": plan.plan_id,
                "steps": len(plan.steps),
                "successes": success_count,
                "failures": len(outcomes) - success_count,
            },
        )
    except ImportError:
        pass
    except Exception:
        logger.debug("Inland Empire logging failed", exc_info=True)


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

async def _dispatch_handler(
    handler_name: str,
    action: str,
    inputs: dict[str, Any],
) -> dict[str, Any]:
    """Dispatch to a registered handler function.

    Returns a dict with at minimum {"status": "success"|"error", ...}.
    """
    handler_config = get_handler(handler_name)
    if handler_config is None or handler_config.dispatch_fn is None:
        return {
            "status": "error",
            "message": f"Handler '{handler_name}' not registered or has no dispatch function",
        }

    try:
        return await handler_config.dispatch_fn(action, inputs)
    except Exception as e:
        logger.error("Handler '%s' raised: %s", handler_name, e)
        return {"status": "error", "message": str(e)}


# ---------------------------------------------------------------------------
# Safe-Continuation Contracts & Knowledge-Action Taint Gate
# (arXiv:2612.02524v1 + arXiv:2612.04866v1)
# ---------------------------------------------------------------------------

def compute_effect_id(
    plan_id: str,
    step: PlanStep,
    inputs: dict[str, Any] | None = None,
    *,
    dep_effect_ids: dict[str, str] | None = None,
) -> str:
    """Compute a deterministic effect identity for idempotent step tracking.

    Includes canonicalized step inputs (excluding volatile recovery metadata)
    and, for downstream steps, the effect identities of upstream dependencies
    so changing an upstream producer invalidates persisted consumer replays
    without being perturbed by replay metadata.
    """
    effective_inputs = step.inputs if inputs is None else inputs
    clean_inputs = {
        k: v
        for k, v in (effective_inputs or {}).items()
        if k not in ("recovery_diagnosis", "preserved_facts")
    }
    inputs_json = json.dumps(clean_inputs, sort_keys=True, default=str) if clean_inputs else ""
    deps_json = json.dumps(dep_effect_ids, sort_keys=True) if dep_effect_ids else ""
    raw = (
        f"{plan_id}:{step.step_id}:{step.handler}:{step.action}:{inputs_json}:{deps_json}"
        if deps_json
        else f"{plan_id}:{step.step_id}:{step.handler}:{step.action}:{inputs_json}"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
def _hash_file(path_str: str | None) -> str | None:
    """Compute SHA-256 hash of a target file for optimistic concurrency."""
    if not path_str:
        return None
    p = Path(path_str)
    if not p.is_file():
        return None
    try:
        return hashlib.sha256(p.read_bytes()).hexdigest()[:16]
    except OSError:
        return None


def verify_step_postcondition(
    step: PlanStep,
    result: dict[str, Any],
    *,
    pre_hash: str | None = None,
    post_hash: str | None = None,
    target_path: str | None = None,
) -> tuple[bool, str | None]:
    """Deterministic postcondition & corruption check (closes knowledge-action gap).

    Catches explicit corruption/stale markers, fabricated_success payloads,
    and handler-specific structural invariants (syntax validity on edited
    Python files; non-empty content on web_search) so runtime code hard-blocks
    tainted outputs from flowing downstream.
    """
    if result.get("status") != "success":
        return False, result.get("message") or "step_failed"

    data = result.get("data") if isinstance(result.get("data"), dict) else {}

    # Explicit corruption / staleness flags (from tools or verifiers)
    if result.get("corrupted") is True or data.get("corrupted") is True:
        return False, "corrupted_tool_output"
    if result.get("stale") is True or data.get("stale") is True:
        return False, "stale_tool_output"

    # Fabricated success: status says 'success' but an explicit error key is populated
    if result.get("error") or data.get("error"):
        return False, f"fabricated_success: {result.get('error') or data.get('error')}"

    # Handler-specific deterministic invariants
    if step.handler in ("code_edit", "text_edit"):
        edited_path = target_path or data.get("file") or data.get("target_path")
        if edited_path and str(edited_path).endswith(".py"):
            p = Path(str(edited_path))
            # Check syntax when file changed (or when explicitly returned as modified)
            if p.is_file() and (post_hash != pre_hash or data.get("applied") is True):
                try:
                    ast.parse(p.read_text(encoding="utf-8"))
                except SyntaxError as exc:
                    return False, f"syntax_error_postcondition: {exc.msg} (line {exc.lineno})"
                except OSError:
                    pass

    if step.handler == "web_search":
        has_summary = bool(str(result.get("summary") or "").strip())
        has_data = bool(data)
        if not has_summary and not has_data:
            return False, "empty_search_result"

    return True, None


# ---------------------------------------------------------------------------
# Plan executor
# ---------------------------------------------------------------------------

async def _run_single_step(
    plan: ActionPlan,
    step: PlanStep,
    resolved: dict[str, Any],
    *,
    state_store: Any | None,
    effect_id: str,
    override_handler: str | None = None,
    skip_idempotency: bool = False,
    expected_live_post_hash: str | None = None,
) -> tuple[dict[str, Any], list[str], bool, str | None, str | None, str | None, int]:
    """Execute one step attempt with optimistic concurrency, fallback, and postcondition checks."""
    t0 = time.perf_counter()
    active_handler = override_handler or step.handler

    target_path = resolved.get("target_path") or resolved.get("file")
    pre_hash = _hash_file(str(target_path)) if target_path else None
    expected_pre = resolved.get("expected_pre_hash")

    # Safe Continuation: atomic claim / idempotency / pending-effect check against durable ledger.
    # Only claim a new pending row when optimistic concurrency (expected_pre_hash) is satisfied.
    expected_pre_ok = not (expected_pre and pre_hash != expected_pre)
    pending_record = {
        "effect_id": effect_id,
        "plan_id": plan.plan_id,
        "step_id": step.step_id,
        "handler": active_handler,
        "action": step.action,
        "pre_state_hash": pre_hash,
        "status": "pending",
        "committed": False,
        "postcondition_ok": False,
        "taint_flagged": False,
        "duration_ms": 0,
        "output_summary": "",
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }

    def _ledger_error_result(exc: sqlite3.OperationalError) -> tuple[dict[str, Any], str]:
        low = str(exc).lower()
        if "locked" in low or "busy" in low:
            return (
                {
                    "status": "error",
                    "message": f"Execution ledger lock contention on '{effect_id}': {exc}",
                    "code": "LEDGER_CONTENTION",
                    "effect_id": effect_id,
                },
                "ledger_contention",
            )
        return (
            {
                "status": "error",
                "message": f"Execution ledger error on '{effect_id}': {exc}",
                "code": "LEDGER_ERROR",
                "effect_id": effect_id,
            },
            "ledger_error",
        )

    if state_store is not None and not skip_idempotency:
        h_cfg = get_handler(active_handler)
        is_irreversible = h_cfg is not None and h_cfg.reversibility == "irreversible"
        try:
            claimed, prior_exec = state_store.claim_step_execution(
                pending_record,
                allow_claim=expected_pre_ok,
                block_pending=is_irreversible,
            )
        except sqlite3.OperationalError as exc:
            err_res, err_reason = _ledger_error_result(exc)
            return (
                err_res,
                [],
                False,
                err_reason,
                pre_hash,
                pre_hash,
                int((time.perf_counter() - t0) * 1000),
            )
        if not claimed and prior_exec is not None:
            if prior_exec.get("committed") and prior_exec.get("postcondition_ok"):
                # Verify live target matches the latest committed post-state for this
                # target in the plan (accounting for later committed edits to the same file).
                recorded_post = prior_exec.get("post_state_hash")
                expected_post = (
                    expected_live_post_hash
                    if expected_live_post_hash is not None
                    else recorded_post
                )
                if expected_post is not None and target_path and pre_hash != expected_post:
                    conflict_result: dict[str, Any] = {
                        "status": "error",
                        "message": (
                            f"Persisted post-state mismatch on '{target_path}': "
                            f"expected hash {expected_post}, found {pre_hash}"
                        ),
                        "code": "STALE_STATE_CONFLICT",
                        "effect_id": effect_id,
                    }
                    return (
                        conflict_result,
                        [],
                        False,
                        "stale_state_conflict",
                        pre_hash,
                        pre_hash,
                        int((time.perf_counter() - t0) * 1000),
                    )
                prior_data = prior_exec.get("output_data")
                if isinstance(prior_data, dict):
                    replay_result: dict[str, Any] = {
                        **prior_data,
                        "status": "success",
                        "summary": prior_data.get(
                            "summary", prior_exec.get("output_summary", "idempotent replay")
                        ),
                        "idempotent_replay": True,
                        "effect_id": effect_id,
                    }
                else:
                    replay_result = {
                        "status": "success",
                        "summary": prior_exec.get("output_summary", "idempotent replay"),
                        "idempotent_replay": True,
                        "effect_id": effect_id,
                    }
                return replay_result, [], True, None, prior_exec.get("pre_state_hash"), recorded_post, 0

            if prior_exec.get("status") == "pending" and is_irreversible:
                pending_result: dict[str, Any] = {
                    "status": "error",
                    "message": (
                        f"Pending irreversible effect '{effect_id}' for step '{step.step_id}' "
                        f"({active_handler}) is already claimed or awaiting reconciliation"
                    ),
                    "code": "PENDING_IRREVERSIBLE_EFFECT",
                    "effect_id": effect_id,
                }
                return (
                    pending_result,
                    [],
                    False,
                    "pending_irreversible_effect",
                    pre_hash,
                    pre_hash,
                    int((time.perf_counter() - t0) * 1000),
                )

    # Safe Continuation: optimistic concurrency check if expected_pre_hash given
    # Reject missing/unreadable targets (pre_hash is None) when an explicit hash was expected.
    if not expected_pre_ok:
        result: dict[str, Any] = {
            "status": "error",
            "message": (
                f"Optimistic concurrency conflict on '{target_path}': "
                f"expected hash {expected_pre}, found {pre_hash}"
            ),
            "code": "STALE_STATE_CONFLICT",
        }
        return result, [], False, "stale_state_conflict", pre_hash, pre_hash, int((time.perf_counter() - t0) * 1000)

    if state_store is not None and skip_idempotency:
        try:
            state_store.record_step_execution(pending_record)
        except sqlite3.OperationalError as exc:
            err_res, err_reason = _ledger_error_result(exc)
            return (
                err_res,
                [],
                False,
                err_reason,
                pre_hash,
                pre_hash,
                int((time.perf_counter() - t0) * 1000),
            )
    # Attempt primary (or override) handler
    result = await _dispatch_handler(active_handler, step.action, resolved)

    # Fallback chain on failure (only when not already executing an explicit fallback override)
    attempted_fallbacks: list[str] = []
    if override_handler is None and result.get("status") == "error" and step.fallback_chain:
        for fallback_name in step.fallback_chain:
            attempted_fallbacks.append(fallback_name)
            result = await _dispatch_handler(fallback_name, step.action, resolved)
            if result.get("status") == "success":
                break

    post_hash = _hash_file(str(target_path)) if target_path else None

    # Hard Knowledge-Action Taint Gate + Handler-specific Postcondition verification
    post_ok, taint_reason = verify_step_postcondition(
        step,
        result,
        pre_hash=pre_hash,
        post_hash=post_hash,
        target_path=str(target_path) if target_path else None,
    )
    if not post_ok and result.get("status") == "success":
        result = {
            "status": "error",
            "message": f"Postcondition/taint gate blocked step output: {taint_reason}",
            "tainted": True,
            "taint_reason": taint_reason,
        }

    duration_ms = int((time.perf_counter() - t0) * 1000)
    return result, attempted_fallbacks, post_ok, taint_reason, pre_hash, post_hash, duration_ms


async def execute_plan(
    plan: ActionPlan,
    *,
    persist_effects: bool = False,
    db_path: Path | str | None = None,
    recovery_budget: int = 0,
) -> list[ActionOutcome]:
    """Execute a validated plan step-by-step in topological order.

    Constitution Rule 6: Abort on step failure (strict floor for irreversible steps
    and when ``recovery_budget == 0``).
    Constitution Rule 7: Audit log written before execution begins.
    Safe Continuation (2612.02524v1): Effect IDs, optimistic concurrency,
    and postcondition verification prevent duplicate/stale/tainted continuations.
    EDGAR (2612.05065v1): When ``recovery_budget > 0``, reversible/read step
    failures invoke bounded, fact-ledger-preserving recovery.
    """
    state_store: Any = None
    if persist_effects or db_path is not None:
        try:
            from shared.state_store import StateStore
            state_store = StateStore(db_path) if db_path is not None else StateStore.get_instance()
        except Exception as exc:
            first_step = plan.steps[0] if plan.steps else None
            err_outcome = ActionOutcome(
                plan_id=plan.plan_id,
                step_id=first_step.step_id if first_step is not None else "plan",
                handler=first_step.handler if first_step is not None else "plan",
                status="error",
                duration_ms=0,
                output_summary=f"Execution ledger unavailable: {exc}",
                data={
                    "status": "error",
                    "code": "LEDGER_UNAVAILABLE",
                    "message": str(exc),
                },
            )
            _audit_plan(plan, status="started")
            _audit_outcome(err_outcome)
            _audit_plan(plan, status="failed")
            return [err_outcome]

    # Rule 7: Log before acting
    _audit_plan(plan, status="started")

    outcomes: list[ActionOutcome] = []

    # Execution gate: the membrane allows only the five action.* event types,
    # so publishing "action.started" is the policy check for the whole plan.
    # A refusal (or a persistence failure) must never be swallowed: no step
    # runs and the plan is reported as blocked. The membrane is static for the
    # duration of a plan, so one check up front covers every step.
    gate = _emit_event("action.started", {
        "plan_id": plan.plan_id,
        "action": plan.original_action,
        "step_count": len(plan.steps),
    })
    if gate not in (EVENT_PUBLISHED, EVENT_UNAVAILABLE):
        outcome = _gate_refusal_outcome(plan, plan.steps[0] if plan.steps else None, gate)
        outcomes.append(outcome)
        _audit_outcome(outcome)
        _audit_plan(plan, status="failed")
        return outcomes

    ordered_steps = topological_sort(plan.steps)
    step_by_id = {s.step_id: s for s in ordered_steps}
    step_outputs: dict[str, Any] = {}
    fact_ledger = FactLedger(plan.plan_id, state_store=state_store)
    recovery_ctrl = RecoveryController(max_budget=max(0, int(recovery_budget)))
    step_effect_ids: dict[str, str] = {}
    for s in ordered_steps:
        dep_ids: dict[str, str] = {}
        for dep in s.depends_on:
            if dep in step_effect_ids:
                dep_ids[dep] = step_effect_ids[dep]
        for val in (s.inputs or {}).values():
            if isinstance(val, str) and "." in val:
                ref = val.split(".", 1)[0]
                if ref in step_effect_ids:
                    dep_ids[ref] = step_effect_ids[ref]
        step_effect_ids[s.step_id] = compute_effect_id(
            plan.plan_id,
            s,
            dep_effect_ids=dep_ids or None,
        )

    latest_committed_post: dict[str, str] = {}
    if state_store is not None:
        try:
            for s in ordered_steps:
                tp = s.inputs.get("target_path") or s.inputs.get("file")
                if not tp:
                    continue
                rec = state_store.get_step_execution(step_effect_ids[s.step_id])
                if (
                    rec
                    and rec.get("committed")
                    and rec.get("postcondition_ok")
                    and rec.get("post_state_hash") is not None
                ):
                    latest_committed_post[str(Path(str(tp)).resolve())] = rec["post_state_hash"]
        except sqlite3.OperationalError as exc:
            first_step = ordered_steps[0] if ordered_steps else None
            low = str(exc).lower()
            code = "LEDGER_CONTENTION" if ("locked" in low or "busy" in low) else "LEDGER_ERROR"
            err_outcome = ActionOutcome(
                plan_id=plan.plan_id,
                step_id=first_step.step_id if first_step is not None else "plan",
                handler=first_step.handler if first_step is not None else "plan",
                status="error",
                duration_ms=0,
                output_summary=f"Execution ledger read failed: {exc}",
                data={"status": "error", "code": code, "message": str(exc)},
            )
            _audit_outcome(err_outcome)
            _audit_plan(plan, status="failed")
            return [err_outcome]
    for step in ordered_steps:
        resolved = resolve_inputs(step.inputs, step_outputs)
        effect_id = step_effect_ids[step.step_id]
        step_tp = resolved.get("target_path") or resolved.get("file")
        expected_live_post = (
            latest_committed_post.get(str(Path(str(step_tp)).resolve()))
            if step_tp
            else None
        )

        result, attempted_fallbacks, post_ok, taint_reason, pre_hash, post_hash, duration_ms = (
            await _run_single_step(
                plan,
                step,
                resolved,
                state_store=state_store,
                effect_id=effect_id,
                expected_live_post_hash=expected_live_post,
            )
        )

        # Short-circuit on idempotent replay, preserving the original step output
        if result.get("idempotent_replay"):
            outcome = ActionOutcome(
                plan_id=plan.plan_id,
                step_id=step.step_id,
                handler=step.handler,
                status="success",
                duration_ms=0,
                output_summary=result.get("summary", "idempotent replay"),
                data=result,
            )
            outcomes.append(outcome)
            step_outputs[step.step_id] = result
            continue
        is_success = result.get("status") == "success" and post_ok
        taint_flagged = bool(result.get("tainted") or result.get("code") == "STALE_STATE_CONFLICT")
        recovery_trace: list[dict[str, Any]] = []

        # EDGAR bounded recovery loop for read/reversible failures when recovery_budget > 0
        while not is_success and recovery_budget > 0:
            h_cfg = get_handler(step.handler)
            reversibility = h_cfg.reversibility if h_cfg is not None else "read"
            untried = [fb for fb in step.fallback_chain if fb not in attempted_fallbacks]

            decision = recovery_ctrl.decide(
                steps=ordered_steps,
                failed_step=step,
                reversibility=reversibility,
                error_code=result.get("code"),
                error_message=str(result.get("message", "")),
                taint_flagged=taint_flagged,
                resolved_inputs=resolved,
                untried_fallbacks=untried,
                preserved_facts_count=len(fact_ledger),
            )
            recovery_trace.append(decision.to_dict())

            if decision.mode == RecoveryMode.HARD_ABORT:
                break

            retry_inputs = {
                **resolved,
                "recovery_diagnosis": decision.diagnosis,
                "preserved_facts": fact_ledger.facts_for_summary(),
            }

            if decision.mode == RecoveryMode.DEPENDENCY_ROLLBACK:
                # Re-execute reversible/read ancestor dependencies in order before retrying failed step.
                # Never replay irreversible ancestors, and recompute any already-completed descendants
                # whose upstream inputs were invalidated by the rollback.
                rollback_ok = True
                replayed_ancestors: set[str] = set()
                for anc_id in decision.target_step_ids:
                    if anc_id == step.step_id:
                        continue
                    anc_step = step_by_id.get(anc_id)
                    if anc_step is None:
                        continue
                    anc_cfg = get_handler(anc_step.handler)
                    if anc_cfg is not None and anc_cfg.reversibility == "irreversible":
                        continue
                    anc_resolved = resolve_inputs(anc_step.inputs, step_outputs)
                    anc_inputs = {
                        **anc_resolved,
                        "recovery_diagnosis": decision.diagnosis,
                        "preserved_facts": fact_ledger.facts_for_summary(),
                    }
                    anc_eff_id = step_effect_ids[anc_step.step_id]
                    anc_res, _, anc_ok, _, anc_pre, anc_post, anc_ms = await _run_single_step(
                        plan,
                        anc_step,
                        anc_inputs,
                        state_store=state_store,
                        effect_id=anc_eff_id,
                        skip_idempotency=True,
                    )
                    if anc_res.get("status") == "success" and anc_ok:
                        replayed_ancestors.add(anc_step.step_id)
                        step_outputs[anc_step.step_id] = anc_res
                        if state_store is not None:
                            state_store.record_step_execution({
                                "effect_id": anc_eff_id,
                                "plan_id": plan.plan_id,
                                "step_id": anc_step.step_id,
                                "handler": anc_step.handler,
                                "action": anc_step.action,
                                "pre_state_hash": anc_pre,
                                "post_state_hash": anc_post,
                                "status": "success",
                                "committed": True,
                                "postcondition_ok": True,
                                "taint_flagged": False,
                                "duration_ms": anc_ms,
                                "output_summary": anc_res.get("summary", anc_res.get("message", ""))[:500],
                                "output_data": anc_res,
                                "updated_at": datetime.now(timezone.utc).isoformat(),
                            })
                        fact_ledger.record(
                            anc_step.step_id,
                            anc_step.handler,
                            "rollback_observation",
                            anc_res.get("summary", anc_res.get("data", "")),
                        )
                    else:
                        rollback_ok = False
                        break

                # Invalidate and recompute already-completed descendants of any replayed ancestor
                # so downstream consumers never mix outputs from two different ancestor executions.
                if rollback_ok and replayed_ancestors:
                    invalidated: set[str] = set()
                    completed_ids = {o.step_id for o in outcomes}
                    for cand in ordered_steps:
                        if cand.step_id == step.step_id or cand.step_id in replayed_ancestors:
                            continue
                        if cand.step_id not in completed_ids:
                            continue
                        if any(dep in replayed_ancestors or dep in invalidated for dep in cand.depends_on):
                            invalidated.add(cand.step_id)
                    for cand in ordered_steps:
                        if cand.step_id not in invalidated:
                            continue
                        cand_cfg = get_handler(cand.handler)
                        if cand_cfg is not None and cand_cfg.reversibility == "irreversible":
                            rollback_ok = False
                            break
                        cand_resolved = resolve_inputs(cand.inputs, step_outputs)
                        cand_eff_id = step_effect_ids[cand.step_id]
                        cand_res, _, cand_ok, _, cand_pre, cand_post, cand_ms = await _run_single_step(
                            plan,
                            cand,
                            cand_resolved,
                            state_store=state_store,
                            effect_id=cand_eff_id,
                            skip_idempotency=True,
                        )
                        if cand_res.get("status") == "success" and cand_ok:
                            step_outputs[cand.step_id] = cand_res
                            if state_store is not None:
                                state_store.record_step_execution({
                                    "effect_id": cand_eff_id,
                                    "plan_id": plan.plan_id,
                                    "step_id": cand.step_id,
                                    "handler": cand.handler,
                                    "action": cand.action,
                                    "pre_state_hash": cand_pre,
                                    "post_state_hash": cand_post,
                                    "status": "success",
                                    "committed": True,
                                    "postcondition_ok": True,
                                    "taint_flagged": False,
                                    "duration_ms": cand_ms,
                                    "output_summary": cand_res.get("summary", cand_res.get("message", ""))[:500],
                                    "output_data": cand_res,
                                    "updated_at": datetime.now(timezone.utc).isoformat(),
                                })
                            for idx_out, prev_out in enumerate(outcomes):
                                if prev_out.step_id == cand.step_id:
                                    outcomes[idx_out] = ActionOutcome(
                                        plan_id=plan.plan_id,
                                        step_id=cand.step_id,
                                        handler=cand.handler,
                                        status="success",
                                        duration_ms=cand_ms,
                                        output_summary=cand_res.get("summary", cand_res.get("message", ""))[:500],
                                        data={
                                            **cand_res,
                                            "effect_id": cand_eff_id,
                                            "postcondition_ok": True,
                                            "replayed_after_rollback": True,
                                            "updated_at": datetime.now(timezone.utc).isoformat(),
                                        },
                                    )
                                    break
                        else:
                            rollback_ok = False
                            break

                if not rollback_ok:
                    break
                retry_inputs = {
                    **resolve_inputs(step.inputs, step_outputs),
                    "recovery_diagnosis": decision.diagnosis,
                    "preserved_facts": fact_ledger.facts_for_summary(),
                }

            override_h = decision.fallback_handler if decision.mode == RecoveryMode.GUIDED_CONTINUATION else None
            if override_h:
                attempted_fallbacks.append(override_h)

            result, extra_fb, post_ok, taint_reason, pre_hash, post_hash, retry_ms = (
                await _run_single_step(
                    plan,
                    step,
                    retry_inputs,
                    state_store=state_store,
                    effect_id=effect_id,
                    override_handler=override_h,
                    skip_idempotency=True,
                )
            )
            attempted_fallbacks.extend(extra_fb)
            duration_ms += retry_ms
            is_success = result.get("status") == "success" and post_ok
            taint_flagged = bool(result.get("tainted") or result.get("code") == "STALE_STATE_CONFLICT")

        # Preserve existing ledger state when refusing before dispatch (pending irreversible
        # effect or stale-state conflict) so repeated resumes cannot bypass the guard.
        if state_store is not None and result.get("code") not in (
            "PENDING_IRREVERSIBLE_EFFECT",
            "STALE_STATE_CONFLICT",
            "LEDGER_CONTENTION",
            "LEDGER_ERROR",
        ):
            try:
                state_store.record_step_execution({
                    "effect_id": effect_id,
                    "plan_id": plan.plan_id,
                    "step_id": step.step_id,
                    "handler": step.handler,
                    "action": step.action,
                    "pre_state_hash": pre_hash,
                    "post_state_hash": post_hash,
                    "status": "success" if is_success else "error",
                    "committed": is_success,
                    "postcondition_ok": post_ok,
                    "taint_flagged": taint_flagged,
                    "duration_ms": duration_ms,
                    "output_summary": result.get("summary", result.get("message", ""))[:500],
                    "output_data": result,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                })
            except sqlite3.OperationalError as exc:
                low = str(exc).lower()
                err_code = "LEDGER_CONTENTION" if ("locked" in low or "busy" in low) else "LEDGER_ERROR"
                is_success = False
                post_ok = False
                result = {
                    "status": "error",
                    "code": err_code,
                    "message": f"Failed to persist step execution for '{effect_id}': {exc}",
                    "effect_id": effect_id,
                }

        # Persist verified read-step facts into EDGAR FactLedger
        if is_success:
            h_cfg = get_handler(step.handler)
            if h_cfg is None or h_cfg.reversibility == "read":
                fact_ledger.record(
                    step.step_id,
                    step.handler,
                    "step_observation",
                    result.get("summary", result.get("data", "")),
                )

        outcome_data = {
            **result,
            "effect_id": effect_id,
            "postcondition_ok": post_ok,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        if recovery_trace:
            outcome_data["recovery"] = recovery_trace

        outcome = ActionOutcome(
            plan_id=plan.plan_id,
            step_id=step.step_id,
            handler=step.handler,
            status="success" if is_success else "error",
            duration_ms=duration_ms,
            output_summary=result.get("summary", result.get("message", ""))[:500],
            fallbacks_attempted=attempted_fallbacks,
            data=outcome_data,
        )
        outcomes.append(outcome)

        # Audit the outcome
        _audit_outcome(outcome)

        # Record implicit feedback
        if attempted_fallbacks and is_success:
            feedback_status = "fallback_used"
        elif is_success:
            feedback_status = "success"
        else:
            feedback_status = "error"
        _record_feedback(step.handler, feedback_status, {
            "plan_id": plan.plan_id,
            "step_id": step.step_id,
            "action": step.action,
            "taint_flagged": taint_flagged,
        })
        outcome.feedback_recorded = True

        # Only expose verified, untainted outputs to downstream steps
        if is_success:
            step_outputs[step.step_id] = result

        # Constitution Rule 6: Abort on failure (or hard taint block)
        if not is_success:
            _emit_event("action.failed", {
                "plan_id": plan.plan_id,
                "step_id": step.step_id,
                "handler": step.handler,
                "error": result.get("message", "Unknown error"),
                "taint_flagged": taint_flagged,
            })
            break

    # Completion event
    all_ok = all(o.status == "success" for o in outcomes)
    if all_ok:
        _emit_event("action.completed", {
            "plan_id": plan.plan_id,
            "action": plan.original_action,
            "outcomes": len(outcomes),
        })

    # Final audit entry
    _audit_plan(plan, status="completed" if all_ok else "failed")

    # Log to Inland Empire
    _log_to_inland_empire(plan, outcomes)

    return outcomes
