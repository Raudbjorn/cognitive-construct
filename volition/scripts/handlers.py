"""Handler Registry, Reversibility, and Risk Metadata for Volition.

Maps handler names to dispatcher functions, fallback chains, CASEL consequence
severity, reversibility class (arXiv:2610.36570v2), and PrivacyFlow egress sink
classification (arXiv:2610.40714v1).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Literal

# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

# A handler function takes (action: str, inputs: dict) -> dict with status/data
HandlerFn = Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]]

ReversibilityClass = Literal["read", "reversible", "compensable", "irreversible"]
SensitivitySink = Literal["internal", "external_llm", "public_network"]


@dataclass
class HandlerConfig:
    """Configuration and operational risk contract for a registered handler."""

    name: str
    dispatch_fn: HandlerFn | None = None
    fallback_chain: list[str] = field(default_factory=list)
    requires_confirmation: bool = False
    risk_level: str = "LOW"
    # CASEL (2610.36570v2) per-tool auditable risk metadata
    base_consequence: float = 0.1
    reversibility: ReversibilityClass = "read"
    # PrivacyFlow (2610.40714v1) egress sink classification
    sensitivity_sink: SensitivitySink = "internal"


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_REGISTRY: dict[str, HandlerConfig] = {}


def register_handler(config: HandlerConfig) -> None:
    """Register a handler configuration."""
    _REGISTRY[config.name] = config


def get_handler(name: str) -> HandlerConfig | None:
    """Get handler config by name."""
    return _REGISTRY.get(name)


def get_all_handlers() -> dict[str, HandlerConfig]:
    """Get all registered handlers."""
    return dict(_REGISTRY)


def clear_registry() -> None:
    """Clear all registrations (for testing)."""
    _REGISTRY.clear()


# ---------------------------------------------------------------------------
# Default registrations
# ---------------------------------------------------------------------------

def register_defaults() -> None:
    """Register the default handler configurations with CASEL & PrivacyFlow metadata."""
    register_handler(HandlerConfig(
        name="code_edit",
        fallback_chain=[],
        risk_level="MEDIUM",
        base_consequence=0.55,
        reversibility="reversible",
        sensitivity_sink="internal",
    ))
    register_handler(HandlerConfig(
        name="llm_call",
        fallback_chain=[],
        risk_level="LOW",
        base_consequence=0.12,
        reversibility="read",
        sensitivity_sink="external_llm",
    ))
    register_handler(HandlerConfig(
        name="web_search",
        fallback_chain=[],
        risk_level="LOW",
        base_consequence=0.08,
        reversibility="read",
        sensitivity_sink="public_network",
    ))
    register_handler(HandlerConfig(
        name="security",
        fallback_chain=[],
        requires_confirmation=True,
        risk_level="HIGH",
        base_consequence=0.88,
        reversibility="irreversible",
        sensitivity_sink="public_network",
    ))
