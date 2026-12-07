"""Action Plan Construction for Volition.

Builds single-step and multi-step DAGs from classified intents.
Steps have explicit handlers, input bindings, and fallback chains.

See SPEC.md Section 3.2.3 for ActionPlan structure and Section 5 Phase 2.
"""

from __future__ import annotations

import re
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

try:
    from .classify import ClassificationResult, DEFAULT_PROTOTYPES, IntentPrototype, classify_intent
except ImportError:
    from classify import ClassificationResult, DEFAULT_PROTOTYPES, IntentPrototype, classify_intent


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class PlanStep:
    """A single step in an action plan."""

    step_id: str
    handler: str
    action: str
    inputs: dict[str, str] = field(default_factory=dict)
    depends_on: list[str] = field(default_factory=list)
    risk_level: str = "LOW"
    fallback_chain: list[str] = field(default_factory=list)


@dataclass
class ActionPlan:
    """Directed acyclic graph of execution steps."""

    plan_id: str = field(default_factory=lambda: f"plan-{uuid.uuid4().hex[:8]}")
    created: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
    )
    original_action: str = ""
    steps: list[PlanStep] = field(default_factory=list)
    classification: ClassificationResult | None = None


@dataclass
class ActionOutcome:
    """Result of executing a single step."""

    plan_id: str
    step_id: str
    handler: str
    status: str  # "success", "error", "skipped"
    duration_ms: int = 0
    output_summary: str = ""
    fallbacks_attempted: list[str] = field(default_factory=list)
    feedback_recorded: bool = False
    data: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Conjunction splitting
# ---------------------------------------------------------------------------

_SEQUENCE_CONJUNCTION_PATTERN = re.compile(
    r"\b(?:and then|then|after that|followed by)\b",
    re.IGNORECASE,
)

# Action verbs that signal a new clause after "and" (prevents splitting noun
# phrases like "refactor auth and logging" or "explain async and await").
_ACTION_VERBS = (
    "refactor", "edit", "modify", "add", "remove", "fix", "update", "change",
    "rename", "extract", "implement", "rewrite", "improve", "secure", "apply",
    "explain", "analyze", "review", "suggest", "consult", "summarize", "describe",
    "search", "find", "lookup", "check", "verify", "test", "run", "scan",
    "enumerate", "audit", "write", "create", "delete", "clean", "deploy",
)
_AND_VERB_PATTERN = re.compile(
    r"\band\s+(?=(?:" + "|".join(_ACTION_VERBS) + r")\b)",
    re.IGNORECASE,
)


def split_compound_action(action: str) -> list[str]:
    """Split a compound action into sub-actions using conjunction detection.

    Splits unconditionally on explicit sequencing markers ('and then', 'then',
    'after that', 'followed by') and splits on 'and' only when followed by an
    action verb, preserving noun phrases like 'refactor auth and logging'.
    """
    if not action or not action.strip():
        return [action]

    segments = _SEQUENCE_CONJUNCTION_PATTERN.split(action)
    parts: list[str] = []
    for seg in segments:
        parts.extend(_AND_VERB_PATTERN.split(seg))

    cleaned = [p.strip(" ,;") for p in parts if p.strip(" ,;")]
    return cleaned if cleaned else [action]


# ---------------------------------------------------------------------------
# Topological sort
# ---------------------------------------------------------------------------

class CyclicDependencyError(ValueError):
    """Raised when an ActionPlan contains circular dependencies."""


def topological_sort(steps: list[PlanStep]) -> list[PlanStep]:
    """Sort steps in dependency order (Kahn's algorithm).

    Raises:
        CyclicDependencyError: If the DAG contains a cycle.
    """
    step_map = {s.step_id: s for s in steps}
    in_degree: dict[str, int] = {s.step_id: 0 for s in steps}
    adjacency: dict[str, list[str]] = {s.step_id: [] for s in steps}

    for step in steps:
        for dep in step.depends_on:
            if dep not in step_map:
                continue
            adjacency[dep].append(step.step_id)
            in_degree[step.step_id] += 1

    queue: deque[str] = deque(
        sid for sid, deg in in_degree.items() if deg == 0
    )
    result: list[PlanStep] = []

    while queue:
        sid = queue.popleft()
        result.append(step_map[sid])
        for neighbor in adjacency[sid]:
            in_degree[neighbor] -= 1
            if in_degree[neighbor] == 0:
                queue.append(neighbor)

    if len(result) != len(steps):
        raise CyclicDependencyError(
            f"Circular dependency detected among steps: "
            f"{[s.step_id for s in steps if s.step_id not in {r.step_id for r in result}]}"
        )

    return result


def ancestor_subgraph(steps: list[PlanStep], target_step_id: str) -> set[str]:
    """Return target_step_id plus all transitive upstream dependency step IDs.

    Used by EDGAR dependency-scoped rollback so unaffected completed branches
    and their verified facts are preserved.
    """
    step_map = {s.step_id: s for s in steps}
    if target_step_id not in step_map:
        return set()

    visited: set[str] = {target_step_id}
    queue: deque[str] = deque([target_step_id])
    while queue:
        sid = queue.popleft()
        step = step_map.get(sid)
        if step is None:
            continue
        for dep in step.depends_on:
            if dep in step_map and dep not in visited:
                visited.add(dep)
                queue.append(dep)
    return visited


def descendant_subgraph(steps: list[PlanStep], source_step_id: str) -> set[str]:
    """Return all downstream step IDs transitively depending on source_step_id."""
    children: dict[str, list[str]] = {s.step_id: [] for s in steps}
    for s in steps:
        for dep in s.depends_on:
            if dep in children:
                children[dep].append(s.step_id)

    if source_step_id not in children:
        return set()

    visited: set[str] = set()
    queue: deque[str] = deque(children[source_step_id])
    while queue:
        sid = queue.popleft()
        if sid not in visited:
            visited.add(sid)
            queue.extend(children.get(sid, []))
    return visited


# ---------------------------------------------------------------------------
# Input resolution
# ---------------------------------------------------------------------------

def resolve_inputs(
    inputs: dict[str, str],
    step_outputs: dict[str, Any],
) -> dict[str, Any]:
    """Replace step references (e.g. "step-1.output") with actual values."""
    resolved: dict[str, Any] = {}
    for key, value in inputs.items():
        if isinstance(value, str) and "." in value:
            parts = value.split(".", 1)
            ref_step = parts[0]
            if ref_step in step_outputs:
                resolved[key] = step_outputs[ref_step]
            else:
                resolved[key] = value
        else:
            resolved[key] = value
    return resolved


# ---------------------------------------------------------------------------
# Plan builders
# ---------------------------------------------------------------------------

def _prototype_for_handler(
    handler: str,
    prototypes: tuple[IntentPrototype, ...],
) -> IntentPrototype | None:
    """Find prototype by handler name."""
    for p in prototypes:
        if p.handler == handler:
            return p
    return None


def build_single_step_plan(
    action: str,
    classification: ClassificationResult,
    prototypes: tuple[IntentPrototype, ...] | None = None,
) -> ActionPlan:
    """Build a single-step plan wrapping the classified handler."""
    if prototypes is None:
        prototypes = DEFAULT_PROTOTYPES

    proto = _prototype_for_handler(classification.selected, prototypes)
    risk = proto.risk_level if proto else "LOW"
    fallbacks = list(proto.fallback_chain) if proto else []

    step = PlanStep(
        step_id="step-1",
        handler=classification.selected,
        action=action,
        risk_level=risk,
        fallback_chain=fallbacks,
    )

    return ActionPlan(
        original_action=action,
        steps=[step],
        classification=classification,
    )


def build_multi_step_plan(
    action: str,
    prototypes: tuple[IntentPrototype, ...] | None = None,
    threshold: float | None = None,
) -> ActionPlan:
    """Build a multi-step plan by splitting compound actions.

    Each sub-action is independently classified and chained with
    data dependencies. Callers should use build_plan() which auto-detects
    single vs multi-step.
    """
    if prototypes is None:
        prototypes = DEFAULT_PROTOTYPES

    sub_actions = split_compound_action(action)
    steps: list[PlanStep] = []
    full_classification: ClassificationResult | None = None

    for i, sub_action in enumerate(sub_actions, start=1):
        classification = classify_intent(sub_action, prototypes, threshold)
        if i == 1:
            full_classification = classification

        proto = _prototype_for_handler(classification.selected, prototypes)
        risk = proto.risk_level if proto else "LOW"
        fallbacks = list(proto.fallback_chain) if proto else []

        step = PlanStep(
            step_id=f"step-{i}",
            handler=classification.selected,
            action=sub_action,
            depends_on=[f"step-{i - 1}"] if i > 1 else [],
            inputs=(
                {f"prior_output": f"step-{i - 1}.output"} if i > 1 else {}
            ),
            risk_level=risk,
            fallback_chain=fallbacks,
        )
        steps.append(step)

    return ActionPlan(
        original_action=action,
        steps=steps,
        classification=full_classification,
    )


def build_plan(
    action: str,
    prototypes: tuple[IntentPrototype, ...] | None = None,
    threshold: float | None = None,
    *,
    classification: ClassificationResult | None = None,
) -> ActionPlan:
    """Top-level plan builder: auto-detects single vs multi-step.

    If the action contains conjunctions ("and then", "then", etc.),
    builds a multi-step plan. Otherwise, builds a single-step plan.

    Pass ``classification`` to reuse an existing classification result
    instead of classifying the action a second time.
    """
    sub_actions = split_compound_action(action)
    if len(sub_actions) > 1:
        return build_multi_step_plan(action, prototypes, threshold)

    if prototypes is None:
        prototypes = DEFAULT_PROTOTYPES

    if classification is None:
        classification = classify_intent(action, prototypes, threshold)
    return build_single_step_plan(action, classification, prototypes)
