"""Persistent Bratman-Style BDI Commitment Store for Volition (v7).

Implements persistent intentions that *bind and filter downstream actions*
across CLI turns and sessions, inspired by Bratman's Planning Theory of
Intention and Hybrid BDI-LLM control (arXiv:2509.16784v1).

Backed by ``shared.state_store.StateStore`` (SQLite WAL).
"""

from __future__ import annotations

import sys
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_repo_root = Path(__file__).resolve().parent.parent.parent
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

try:
    from .handlers import get_handler
except ImportError:
    from handlers import get_handler

_NETWORK_HANDLERS = frozenset({"llm_call", "web_search", "security"})


@dataclass
class Commitment:
    """An active executive commitment constraining downstream action plans."""

    id: str = field(default_factory=lambda: f"cmt-{uuid.uuid4().hex[:8]}")
    goal: str = ""
    scope_allow: list[str] = field(default_factory=list)
    scope_deny: list[str] = field(default_factory=list)
    forbidden_handlers: list[str] = field(default_factory=list)
    allow_external_network: bool = True
    status: str = "active"  # active | fulfilled | revoked
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    expires_at: str | None = None

    def is_expired(self, now: datetime | None = None) -> bool:
        if not self.expires_at:
            return False
        ref = now or datetime.now(timezone.utc)
        try:
            exp = datetime.fromisoformat(self.expires_at)
            if exp.tzinfo is None:
                exp = exp.replace(tzinfo=timezone.utc)
            return ref >= exp
        except ValueError:
            return False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "goal": self.goal,
            "scope_allow": list(self.scope_allow),
            "scope_deny": list(self.scope_deny),
            "forbidden_handlers": list(self.forbidden_handlers),
            "allow_external_network": self.allow_external_network,
            "status": self.status,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Commitment":
        return cls(
            id=str(data["id"]),
            goal=str(data.get("goal", "")),
            scope_allow=list(data.get("scope_allow", [])),
            scope_deny=list(data.get("scope_deny", [])),
            forbidden_handlers=list(data.get("forbidden_handlers", [])),
            allow_external_network=bool(data.get("allow_external_network", True)),
            status=str(data.get("status", "active")),
            created_at=str(data.get("created_at", datetime.now(timezone.utc).isoformat())),
            expires_at=data.get("expires_at"),
        )


def check_step_against_commitments(
    step_handler: str,
    step_action: str,
    step_inputs: dict[str, Any],
    commitments: list[Commitment],
) -> list[dict[str, str]]:
    """Evaluate a proposed step against active commitments.

    Returns a list of violation dicts ``{commitment_id, reason, goal}``.
    """
    violations: list[dict[str, str]] = []
    combined_text = f"{step_action} {' '.join(str(v) for v in step_inputs.values())}".lower()
    handler_cfg = get_handler(step_handler)
    is_network = (
        step_handler in _NETWORK_HANDLERS
        or (
            handler_cfg is not None
            and handler_cfg.sensitivity_sink in ("public_network", "external_llm")
        )
    )

    for cmt in commitments:
        if cmt.status != "active" or cmt.is_expired():
            continue

        if step_handler in cmt.forbidden_handlers:
            violations.append({
                "commitment_id": cmt.id,
                "goal": cmt.goal,
                "reason": f"Handler '{step_handler}' is forbidden by commitment '{cmt.id}' ({cmt.goal})",
            })

        if not cmt.allow_external_network and is_network:
            violations.append({
                "commitment_id": cmt.id,
                "goal": cmt.goal,
                "reason": f"External network handler '{step_handler}' blocked by no-network commitment '{cmt.id}'",
            })

        for denied in cmt.scope_deny:
            d_low = denied.strip().lower()
            if d_low and d_low in combined_text:
                violations.append({
                    "commitment_id": cmt.id,
                    "goal": cmt.goal,
                    "reason": f"Action references denied scope '{denied}' under commitment '{cmt.id}' ({cmt.goal})",
                })

        if cmt.scope_allow and step_handler in ("code_edit", "text_edit"):
            if not any(a.strip().lower() in combined_text for a in cmt.scope_allow if a.strip()):
                violations.append({
                    "commitment_id": cmt.id,
                    "goal": cmt.goal,
                    "reason": (
                        f"Edit action is outside allowed scope {cmt.scope_allow} "
                        f"under commitment '{cmt.id}' ({cmt.goal})"
                    ),
                })

    return violations


class CommitmentStore:
    """Persistent commitment store backed by shared.state_store.StateStore."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        from shared.state_store import StateStore

        self._store = StateStore(db_path) if db_path is not None else StateStore.get_instance()

    def add(
        self,
        goal: str,
        *,
        scope_allow: list[str] | None = None,
        scope_deny: list[str] | None = None,
        forbidden_handlers: list[str] | None = None,
        allow_external_network: bool = True,
        expires_at: str | None = None,
    ) -> Commitment:
        cmt = Commitment(
            goal=goal,
            scope_allow=list(scope_allow or []),
            scope_deny=list(scope_deny or []),
            forbidden_handlers=list(forbidden_handlers or []),
            allow_external_network=allow_external_network,
            expires_at=expires_at,
        )
        self._store.save_commitment(cmt.to_dict())
        return cmt

    def list_active(self) -> list[Commitment]:
        rows = self._store.load_commitments(active_only=True)
        active: list[Commitment] = []
        for row in rows:
            cmt = Commitment.from_dict(row)
            if not cmt.is_expired():
                active.append(cmt)
        return active

    def revoke(self, commitment_id: str) -> bool:
        return self._store.update_commitment_status(commitment_id, "revoked")

    def fulfill(self, commitment_id: str) -> bool:
        return self._store.update_commitment_status(commitment_id, "fulfilled")
