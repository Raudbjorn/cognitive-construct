"""EDGAR Experience- and Graph-Guided Recovery Controller for Volition (v7).

Implements structured, budget-gated DAG recovery inspired by:
    Yang et al. (2026), "EDGAR: Experience- and Graph-Guided Recovery for
    Agentic Reasoning" (arXiv:2612.05065v1).

Key components:
- ``TabuList``: Prevents identical failing ``(handler, action, inputs)`` retries.
- ``FactLedger``: Persists verified read observations across rollbacks/restarts.
- ``RecoveryController``: Selects among four bounded recovery modes while
  enforcing Constitution Rule 6 hard-abort for ``irreversible`` steps and
  ``STALE_STATE_CONFLICT`` failures.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

try:
    from .handlers import ReversibilityClass, get_handler
    from .planner import PlanStep, ancestor_subgraph
except ImportError:
    from handlers import ReversibilityClass, get_handler
    from planner import PlanStep, ancestor_subgraph


class RecoveryMode(str, Enum):
    """Recovery strategies ordered from narrowest to broadest scope."""

    GUIDED_CONTINUATION = "guided_continuation"
    DEPENDENCY_ROLLBACK = "dependency_rollback"
    CLEAN_RESTART = "clean_restart"
    REFLECTIVE_RESTART = "reflective_restart"
    HARD_ABORT = "hard_abort"


@dataclass(frozen=True)
class RecoveryDecision:
    """Actionable recovery directive produced by RecoveryController."""

    mode: RecoveryMode
    target_step_ids: tuple[str, ...] = ()
    fallback_handler: str | None = None
    diagnosis: str = ""
    preserved_facts_count: int = 0
    remaining_budget: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "target_step_ids": list(self.target_step_ids),
            "fallback_handler": self.fallback_handler,
            "diagnosis": self.diagnosis,
            "preserved_facts_count": self.preserved_facts_count,
            "remaining_budget": self.remaining_budget,
        }


class TabuList:
    """Blocks identical (handler, action, inputs) invocations that already failed."""

    def __init__(self) -> None:
        self._entries: dict[str, str] = {}  # fingerprint -> failure reason

    @staticmethod
    def fingerprint(handler: str, action: str, inputs: dict[str, Any] | None = None) -> str:
        # Exclude volatile diagnostic keys injected during reflective recovery
        clean_inputs = {
            k: v
            for k, v in (inputs or {}).items()
            if k not in ("recovery_diagnosis", "preserved_facts")
        }
        payload = json.dumps(
            {"handler": handler, "action": action, "inputs": clean_inputs},
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def add(self, handler: str, action: str, inputs: dict[str, Any] | None = None, reason: str = "") -> str:
        fp = self.fingerprint(handler, action, inputs)
        self._entries[fp] = reason
        return fp

    def is_tabu(self, handler: str, action: str, inputs: dict[str, Any] | None = None) -> bool:
        return self.fingerprint(handler, action, inputs) in self._entries

    def reason_for(self, handler: str, action: str, inputs: dict[str, Any] | None = None) -> str | None:
        return self._entries.get(self.fingerprint(handler, action, inputs))

    def __len__(self) -> int:
        return len(self._entries)


class FactLedger:
    """Persistent ledger of verified observations preserved across recovery attempts."""

    def __init__(self, plan_id: str, state_store: Any | None = None) -> None:
        self.plan_id = plan_id
        self._store = state_store
        self._facts: list[dict[str, Any]] = []
        if self._store is not None:
            try:
                self._facts = list(self._store.load_facts(plan_id=plan_id))
            except Exception:
                self._facts = []

    def record(
        self,
        step_id: str,
        handler: str,
        fact_key: str,
        fact: Any,
        *,
        verified: bool = True,
    ) -> dict[str, Any]:
        entry = {
            "plan_id": self.plan_id,
            "step_id": step_id,
            "handler": handler,
            "fact_key": fact_key,
            "fact": fact,
            "verified": verified,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        self._facts.append(entry)
        if self._store is not None:
            try:
                self._store.record_fact(
                    self.plan_id,
                    step_id,
                    handler,
                    fact_key,
                    fact,
                    verified=verified,
                    created_at=entry["created_at"],
                )
            except Exception:
                pass
        return entry

    def all_facts(self) -> list[dict[str, Any]]:
        return list(self._facts)

    def facts_for_summary(self, limit: int = 10) -> list[dict[str, Any]]:
        return [
            {"step_id": f["step_id"], "handler": f["handler"], "key": f["fact_key"], "fact": f["fact"]}
            for f in self._facts[-limit:]
        ]

    def __len__(self) -> int:
        return len(self._facts)


@dataclass
class RecoveryController:
    """Budget-gated EDGAR recovery decision controller."""

    max_budget: int = 2
    used_budget: int = 0
    tabu: TabuList = field(default_factory=TabuList)

    @property
    def remaining_budget(self) -> int:
        return max(0, self.max_budget - self.used_budget)

    def decide(
        self,
        *,
        steps: list[PlanStep],
        failed_step: PlanStep,
        reversibility: ReversibilityClass,
        error_code: str | None = None,
        error_message: str = "",
        taint_flagged: bool = False,
        resolved_inputs: dict[str, Any] | None = None,
        untried_fallbacks: list[str] | None = None,
        preserved_facts_count: int = 0,
    ) -> RecoveryDecision:
        """Choose the narrowest safe recovery strategy within budget.

        Hard safety invariants (Constitution Rule 6 + Safe Continuation):
        1. ``irreversible`` steps ALWAYS trigger ``HARD_ABORT``.
        2. ``STALE_STATE_CONFLICT``, ``LEDGER_CONTENTION``, and ``LEDGER_ERROR``
           ALWAYS trigger ``HARD_ABORT`` (caller must re-read state or resolve
           ledger contention before retrying).
        3. Exhausted budget ALWAYS triggers ``HARD_ABORT``.
        """
        # Record failing tuple in TabuList so we never blindly repeat it
        self.tabu.add(failed_step.handler, failed_step.action, resolved_inputs, reason=error_message)

        if reversibility == "irreversible":
            return RecoveryDecision(
                mode=RecoveryMode.HARD_ABORT,
                target_step_ids=(failed_step.step_id,),
                diagnosis="Irreversible step failed; Constitution Rule 6 mandates hard abort",
                preserved_facts_count=preserved_facts_count,
                remaining_budget=self.remaining_budget,
            )

        if error_code in ("STALE_STATE_CONFLICT", "LEDGER_CONTENTION", "LEDGER_ERROR"):
            diag_map = {
                "STALE_STATE_CONFLICT": "Optimistic concurrency conflict; re-read authoritative target state before retrying",
                "LEDGER_CONTENTION": "Execution ledger lock contention; aborting recovery instead of retrying against locked ledger",
                "LEDGER_ERROR": "Execution ledger persistence error; aborting recovery until ledger health is restored",
            }
            return RecoveryDecision(
                mode=RecoveryMode.HARD_ABORT,
                target_step_ids=(failed_step.step_id,),
                diagnosis=diag_map[error_code],
                preserved_facts_count=preserved_facts_count,
                remaining_budget=self.remaining_budget,
            )
        if self.remaining_budget <= 0:
            return RecoveryDecision(
                mode=RecoveryMode.HARD_ABORT,
                target_step_ids=(failed_step.step_id,),
                diagnosis="Recovery budget exhausted; aborting safely",
                preserved_facts_count=preserved_facts_count,
                remaining_budget=0,
            )

        self.used_budget += 1
        rem = self.remaining_budget

        # 1. Guided continuation: try an untried, non-tabu fallback handler
        for fb in untried_fallbacks or []:
            if not self.tabu.is_tabu(fb, failed_step.action, resolved_inputs):
                return RecoveryDecision(
                    mode=RecoveryMode.GUIDED_CONTINUATION,
                    target_step_ids=(failed_step.step_id,),
                    fallback_handler=fb,
                    diagnosis=f"Primary '{failed_step.handler}' failed ({error_message}); continuing with fallback '{fb}'",
                    preserved_facts_count=preserved_facts_count,
                    remaining_budget=rem,
                )

        # 2. Reflective restart on taint-gate rejection (inject diagnosis into retry)
        if taint_flagged:
            return RecoveryDecision(
                mode=RecoveryMode.REFLECTIVE_RESTART,
                target_step_ids=(failed_step.step_id,),
                diagnosis=f"Taint/postcondition violation ({error_message}); retrying step with explicit constraint diagnosis",
                preserved_facts_count=preserved_facts_count,
                remaining_budget=rem,
            )

        # 3. Dependency-scoped rollback if step has replayable (non-irreversible)
        #    upstream ancestors in a multi-step DAG. Never include irreversible
        #    ancestors in rollback targets (Constitution Rule 6).
        ancestors = ancestor_subgraph(steps, failed_step.step_id)
        if len(ancestors) > 1:
            replayable_ancestors: list[str] = []
            for s in steps:
                if s.step_id not in ancestors or s.step_id == failed_step.step_id:
                    continue
                h_cfg = get_handler(s.handler)
                if h_cfg is not None and h_cfg.reversibility == "irreversible":
                    continue
                replayable_ancestors.append(s.step_id)
            if replayable_ancestors:
                ordered_targets = tuple(replayable_ancestors + [failed_step.step_id])
                return RecoveryDecision(
                    mode=RecoveryMode.DEPENDENCY_ROLLBACK,
                    target_step_ids=ordered_targets,
                    diagnosis=(
                        f"Rewinding dependency subgraph {list(ordered_targets)} for failed step "
                        f"'{failed_step.step_id}' while preserving {preserved_facts_count} ledger facts"
                    ),
                    preserved_facts_count=preserved_facts_count,
                    remaining_budget=rem,
                )
        # 4. Clean restart for standalone reversible/read step with diagnosis
        return RecoveryDecision(
            mode=RecoveryMode.CLEAN_RESTART,
            target_step_ids=(failed_step.step_id,),
            diagnosis=f"Clean restart of reversible/read step '{failed_step.step_id}' after error: {error_message}",
            preserved_facts_count=preserved_facts_count,
            remaining_budget=rem,
        )
