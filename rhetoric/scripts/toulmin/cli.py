"""Toulmin validation engine — exported functions for rhetoric.py integration.

Standalone usage (dev):
    cd rhetoric/scripts && PYTHONPATH=. python -m toulmin.cli

Integrated usage (via rhetoric.py):
    python3 rhetoric/scripts/rhetoric.py plan "Microservices are better than monoliths"
    python3 rhetoric/scripts/rhetoric.py validate examples/graph.json
    python3 rhetoric/scripts/rhetoric.py demo
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys

from pathlib import Path
from typing import Any, NoReturn

# Ensure both rhetoric/scripts (for `toulmin.*` when invoked directly as a
# script) and repo root (for optional `shared.*` imports) are on sys.path.
_SCRIPTS_DIR = Path(__file__).resolve().parent.parent
_REPO_ROOT = _SCRIPTS_DIR.parent.parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from toulmin.decompose import resolve_provider  # noqa: E402
from toulmin.engine import EngineError, RhetoricEngine, RhetoricPlan  # noqa: E402
from toulmin.models import (  # noqa: E402
    ArgumentGraph,
    AudienceModel,
    AudiencePosition,
    Backing,
    BackingSource,
    Claim,
    ClaimScope,
    Confidence,
    ConversationSignals,
    DataSource,
    DataStrength,
    Datum,
    EpistemicState,
    InferenceType,
    KnowledgeLevel,
    Qualifier,
    Rebuttal,
    RebuttalSeverity,
    Warrant,
)
from toulmin.validate import validate  # noqa: E402

_EX_CONFIG = 78


def _emit_error(
    command: str,
    code: int,
    message: str,
    *,
    extra: dict[str, Any] | None = None,
) -> NoReturn:
    """Emit a uniform JSON error payload on stdout and exit with `code`.

    Matches the cross-skill error contract used by volition, encyclopedia, and
    shared.config_check (JSON on stdout, exit code matching payload `code`).
    """
    payload: dict[str, Any] = {
        "status": "error",
        "command": command,
        "code": code,
        "message": message,
    }
    if extra:
        payload.update(extra)
    print(json.dumps(payload, indent=2))
    sys.exit(code)

def _build_audience_from_args(args: argparse.Namespace) -> AudienceModel:
    """Build an AudienceModel from CLI arguments."""
    pos_raw = getattr(args, "audience_position", "unknown") or "unknown"
    kl_raw = getattr(args, "knowledge_level", "unknown") or "unknown"
    return AudienceModel(
        epistemic=EpistemicState(
            position=AudiencePosition(pos_raw),
            knowledge_level=KnowledgeLevel(kl_raw),
        ),
        signals=ConversationSignals(
            pushbacks=getattr(args, "pushbacks", 0) or 0,
            agreements=getattr(args, "agreements", 0) or 0,
            questions_asked=getattr(args, "questions", 0) or 0,
        ),
    )


def _plan_to_dict(plan: RhetoricPlan, provider_name: str) -> dict[str, object]:
    """Serialize a RhetoricPlan into the Cognitive Construct JSON contract."""
    return {
        "status": "success",
        "command": "plan",
        "provider": provider_name,
        "result": {
            "is_sound": plan.is_sound,
            "iterations": plan.iterations,
            "strategy": plan.strategy.value,
            "strategy_description": plan.strategy_description,
            "graph": plan.graph.model_dump(mode="json"),
            "validation": plan.validation.model_dump(mode="json"),
            "analogy": plan.analogy.model_dump(mode="json") if plan.analogy else None,
        },
    }


async def run_plan(args: argparse.Namespace) -> None:
    """Run the full Toulmin pipeline: decompose → validate → strategize → bridge."""
    as_json = bool(getattr(args, "json", False))
    provider_cfg = resolve_provider(
        provider=getattr(args, "provider", None),
        model_override=getattr(args, "model", None),
    )
    if provider_cfg is None:
        msg = (
            "No LLM provider configured. Set one of: "
            "OPENAI_API_KEY, OPENROUTER_API_KEY, DEEPSEEK_API_KEY, OLLAMA_URL, or INCEPTION_API_KEY."
        )
        _emit_error(
            "plan",
            _EX_CONFIG,
            msg,
            extra={
                "error": "configuration_required",
                "skill": "rhetoric",
                "missing": [
                    "(need at least one of: OPENAI_API_KEY, OPENROUTER_API_KEY, "
                    "DEEPSEEK_API_KEY, OLLAMA_URL, INCEPTION_API_KEY)"
                ],
                "setup_command": "uv run scripts/setup.py --get-keys rhetoric",
            },
        )
    # Prefer Mercury for analogy bridge when INCEPTION_API_KEY is available
    bridge_cfg = resolve_provider(provider="inception") or provider_cfg

    engine = RhetoricEngine(
        api_base=provider_cfg.api_base,
        api_key=provider_cfg.api_key,
        model=provider_cfg.model,
        audience=_build_audience_from_args(args),
        enable_bridge=not args.no_bridge,
        bridge_api_base=bridge_cfg.api_base,
        bridge_api_key=bridge_cfg.api_key,
        bridge_model=bridge_cfg.model,
    )

    contradictions: list[str] = list(args.contradict or [])
    support: list[str] = list(getattr(args, "support", None) or [])

    if getattr(args, "auto_crossref", False):
        try:
            from shared.synergies import rhetoric_request_context

            ctx = rhetoric_request_context(args.intent)
            if ctx and ctx.results:
                for item in ctx.results:
                    snippet = item.get("content") or item.get("title") or ""
                    if snippet:
                        support.append(str(snippet)[:240])
        except Exception:
            pass

    result = await engine.plan(
        args.intent,
        known_contradictions=contradictions if contradictions else None,
        known_support=support if support else None,
    )

    if isinstance(result, EngineError):
        _emit_error(
            "plan",
            2,
            result.message,
            extra={
                "stage": result.stage,
                "details": result.details[:200] if result.details else None,
            },
        )
    if as_json:
        print(json.dumps(_plan_to_dict(result, provider_cfg.name), indent=2))
    else:
        print_plan(result)


def run_validate(args: argparse.Namespace) -> None:
    """Validate a Toulmin argument graph from a JSON file."""
    as_json = bool(getattr(args, "json", False))
    try:
        with open(args.file) as f:
            data = json.load(f)
        graph = ArgumentGraph.model_validate(data)
    except FileNotFoundError:
        _emit_error("validate", 2, f"File not found: {args.file}")
    except (json.JSONDecodeError, Exception) as e:
        _emit_error("validate", 1, f"Invalid graph file: {e}")
    contradictions = list(getattr(args, "contradict", None) or [])
    result = validate(graph, known_contradictions=contradictions or None)

    if as_json:
        print(
            json.dumps(
                {
                    "status": "success",
                    "command": "validate",
                    "result": result.model_dump(mode="json"),
                },
                indent=2,
            )
        )
        return

    print(f"\nValidation: {result.status.value}")
    print(f"Flags: {len(result.flags)} ({len(result.critical_flags)} critical)\n")

    for flag in result.flags:
        severity_icon = {"critical": "🔴", "warning": "🟡", "info": "🔵"}
        icon = severity_icon.get(flag.severity.value, "⚪")
        print(f"  {icon} [{flag.type}] @ {flag.location}")
        print(f"    {flag.description}")
        print(f"    → {flag.remediation}\n")


def run_demo(as_json: bool = False) -> None:
    """Run built-in demonstration cases showing the engine catching bad arguments."""
    cases = build_demo_cases()
    if as_json:
        out = []
        for name, graph, contradictions, description in cases:
            res = validate(graph, known_contradictions=contradictions)
            out.append(
                {
                    "case": name,
                    "description": description,
                    "validation": res.model_dump(mode="json"),
                }
            )
        print(json.dumps({"status": "success", "command": "demo", "results": out}, indent=2))
        return

    print("=" * 70)
    print("RHETORIC ENGINE — DEMONSTRATION")
    print("Formal verification of informal discourse")
    print("=" * 70)

    for i, (name, graph, contradictions, description) in enumerate(cases, 1):
        print(f"\n{'─' * 70}")
        print(f"CASE {i}: {name}")
        print(f"{'─' * 70}")
        print(f"  {description}\n")
        print(f"  Claim: \"{graph.claim.text}\"")
        print(f"  Scope: {graph.claim.scope.value} | Confidence: {graph.claim.confidence.value}")
        print(f"  Evidence: {len(graph.data)} pieces")
        print(f"  Warrant: \"{graph.warrant.text}\"")
        print(f"  Inference type: {graph.warrant.inference_type.value}")
        if graph.qualifier:
            print(f"  Qualifier: {graph.qualifier.strength.value}")
        print()

        result = validate(
            graph,
            known_contradictions=contradictions,
        )

        status_icon = {
            "valid": "✅",
            "flagged": "⚠️ ",
            "invalid": "❌",
            "pending": "⏳",
        }
        print(f"  Result: {status_icon.get(result.status.value, '?')} {result.status.value.upper()}")
        print(f"  Flags: {len(result.flags)} total, {len(result.critical_flags)} critical")

        if result.qualifier_calibration:
            cal = result.qualifier_calibration
            if not cal.calibrated:
                print(f"  Qualifier adjustment: {cal.current.value} → {cal.recommended.value}")

        for flag in result.flags:
            severity_icon = {"critical": "🔴", "warning": "🟡", "info": "🔵"}
            icon = severity_icon.get(flag.severity.value, "⚪")
            print(f"\n    {icon} {flag.type}")
            print(f"      {flag.description}")
            print(f"      Fix: {flag.remediation}")

    print(f"\n{'=' * 70}")
    print("END OF DEMONSTRATION")
    print(f"{'=' * 70}")


def build_demo_cases() -> list[tuple[str, ArgumentGraph, list[str] | None, str]]:
    """Build the demonstration cases.

    Each case is a (name, graph, contradictions, description) tuple.
    The cases are designed to showcase specific validation capabilities.
    """
    return [
        # Case 1: Valid induction
        (
            "Valid Induction (should PASS)",
            ArgumentGraph(
                claim=Claim(
                    text="PostgreSQL 16 likely improves query performance for most workloads",
                    scope=ClaimScope.GENERAL,
                    confidence=Confidence.PROBABLE,
                ),
                data=[
                    Datum(
                        text="Performance benchmarks across n=2400 production databases showed 87% experienced faster queries after upgrading to PostgreSQL 16",
                        source=DataSource.ENCYCLOPEDIA,
                        strength=DataStrength.STRONG,
                    ),
                ],
                warrant=Warrant(
                    text="Large-scale benchmarks on production systems generalize to typical production workloads",
                    inference_type=InferenceType.INDUCTIVE,
                ),
                backing=Backing(
                    text="The benchmarks were conducted by the PostgreSQL Performance Team using representative workload profiles",
                    source=BackingSource.EMPIRICAL_RESEARCH,
                ),
                qualifier=Qualifier(
                    text="in most cases",
                    strength=Confidence.PROBABLE,
                ),
                rebuttals=[
                    Rebuttal(
                        text="Workloads with heavy write contention may not see improvement",
                        severity=RebuttalSeverity.SIGNIFICANT,
                        addressed=True,
                        response="The benchmarks included write-heavy profiles; improvement was smaller (62%) but still present",
                    ),
                ],
            ),
            None,
            "Well-structured inductive argument with strong evidence, calibrated qualifier, and addressed rebuttal.",
        ),

        # Case 2: Hasty generalization
        (
            "Hasty Generalization (should FLAG)",
            ArgumentGraph(
                claim=Claim(
                    text="Upgrading to PostgreSQL 16 always improves performance",
                    scope=ClaimScope.UNIVERSAL,
                    confidence=Confidence.CERTAIN,
                ),
                data=[
                    Datum(
                        text="3 blog posts reported improved performance after upgrading to PostgreSQL 16",
                        source=DataSource.INFERRED,
                        strength=DataStrength.ANECDOTAL,
                    ),
                ],
                warrant=Warrant(
                    text="Blog reports of performance improvements indicate universal improvement",
                    inference_type=InferenceType.INDUCTIVE,
                ),
                qualifier=Qualifier(
                    text="always",
                    strength=Confidence.CERTAIN,
                ),
            ),
            None,
            "Same topic as Case 1, but with anecdotal evidence overclaimed as universal truth.\n  The engine should catch: hasty generalization, overclaim, missing backing, missing rebuttals.",
        ),

        # Case 3: Formal fallacy (affirming the consequent)
        (
            "Formal Fallacy — Affirming the Consequent (should INVALIDATE)",
            ArgumentGraph(
                claim=Claim(
                    text="The server must be running Linux",
                    scope=ClaimScope.PARTICULAR,
                    confidence=Confidence.CERTAIN,
                ),
                data=[
                    Datum(
                        text="The server responds to SSH connections on port 22",
                        source=DataSource.USER_STATED,
                        strength=DataStrength.STRONG,
                    ),
                ],
                warrant=Warrant(
                    text="Linux servers run SSH, and this server runs SSH, so it must be Linux",
                    inference_type=InferenceType.DEDUCTIVE,
                    formalization="B, A→B ⊢ A",
                ),
                backing=Backing(
                    text="Most Linux distributions include OpenSSH by default",
                    source=BackingSource.DOMAIN_EXPERTISE,
                ),
                qualifier=Qualifier(
                    text="necessarily",
                    strength=Confidence.CERTAIN,
                ),
            ),
            None,
            "Classic formal fallacy: 'If Linux then SSH; SSH observed; therefore Linux.'\n  Ignores that BSD, macOS, and Windows also run SSH.",
        ),

        # Case 4: Cross-reference integrity failure
        (
            "Cherry-Picking (should FLAG integrity)",
            ArgumentGraph(
                claim=Claim(
                    text="Rust is the best language for all backend services",
                    scope=ClaimScope.UNIVERSAL,
                    confidence=Confidence.PROBABLE,
                ),
                data=[
                    Datum(
                        text="Rust has zero-cost abstractions and memory safety without garbage collection",
                        source=DataSource.ENCYCLOPEDIA,
                        strength=DataStrength.STRONG,
                    ),
                    Datum(
                        text="Discord rewrote their Read States service from Go to Rust with significant latency improvements",
                        source=DataSource.ENCYCLOPEDIA,
                        strength=DataStrength.MODERATE,
                    ),
                ],
                warrant=Warrant(
                    text="Performance and safety advantages make Rust superior for all backend use cases",
                    inference_type=InferenceType.INDUCTIVE,
                ),
                backing=Backing(
                    text="Systems programming languages with memory safety provide the best foundation",
                    source=BackingSource.DOMAIN_EXPERTISE,
                ),
                qualifier=Qualifier(
                    text="in most cases",
                    strength=Confidence.PROBABLE,
                ),
                rebuttals=[
                    Rebuttal(
                        text="Rust has a steep learning curve",
                        severity=RebuttalSeverity.SIGNIFICANT,
                        addressed=True,
                        response="The long-term productivity gains outweigh initial learning costs",
                    ),
                ],
            ),
            [
                "Rust compile times are significantly longer than Go or Java, impacting development velocity",
                "Python and TypeScript dominate in rapid prototyping and have larger ecosystems for web services",
            ],
            "The argument ignores known evidence from the Encyclopedia that complicates the claim.\n  The engine should catch: incomplete rebuttal (contradicting evidence not addressed).",
        ),

        # Case 5: Surface analogy
        (
            "Surface Analogy (should FLAG)",
            ArgumentGraph(
                claim=Claim(
                    text="Microservices improve system reliability",
                    scope=ClaimScope.GENERAL,
                    confidence=Confidence.PLAUSIBLE,
                ),
                data=[
                    Datum(
                        text="Netflix successfully uses microservices at scale",
                        source=DataSource.ENCYCLOPEDIA,
                        strength=DataStrength.MODERATE,
                    ),
                ],
                warrant=Warrant(
                    text="Microservices look like biological cells — independent units that together form a resilient organism",
                    inference_type=InferenceType.ANALOGICAL,
                ),
                qualifier=Qualifier(
                    text="plausibly",
                    strength=Confidence.PLAUSIBLE,
                ),
            ),
            None,
            "The warrant uses a biological analogy, but it's surface-level (looks like)\n  rather than structural (functions as). Cells and microservices share appearance\n  but not the same failure/recovery mechanisms.",
        ),
    ]


def print_plan(plan: RhetoricPlan) -> None:
    """Pretty-print a RhetoricPlan."""
    print(f"\n{'=' * 70}")
    print("RHETORIC PLAN")
    print(f"{'=' * 70}\n")
    print(plan.summary())

    if plan.analogy:
        print(f"\n{'─' * 40}")
        print("STRUCTURAL ANALOGY (via Mercury diffusion)")
        print(f"{'─' * 40}")
        print(f"  {plan.analogy.source_domain} → {plan.analogy.target_domain}")
        print(f"\n  \"{plan.analogy.analogy_text}\"")
        if plan.analogy.mapping:
            print("\n  Mapping:")
            for src, tgt in plan.analogy.mapping.items():
                print(f"    {src} ↔ {tgt}")

    print(f"\n{'─' * 40}")
    print(f"DELIVERY: {plan.strategy.value}")
    print(f"{'─' * 40}")
    print(f"  {plan.strategy_description}")

    print()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        prog="toulmin",
        description="Formal verification of informal discourse (standalone)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")

    sub = parser.add_subparsers(dest="command")
    plan_cmd = sub.add_parser("plan", help="Run full rhetoric pipeline on an argument")
    plan_cmd.add_argument("intent", help="The argument to analyze")
    plan_cmd.add_argument("--no-bridge", action="store_true", help="Skip analogy bridge")
    plan_cmd.add_argument("--contradict", nargs="*", default=[], help="Known contradicting evidence")
    plan_cmd.add_argument("--json", action="store_true", help="Emit structured JSON output")

    val_cmd = sub.add_parser("validate", help="Validate a Toulmin graph from JSON file")
    val_cmd.add_argument("file", help="Path to JSON file containing an ArgumentGraph")
    val_cmd.add_argument("--contradict", nargs="*", default=[], help="Known contradicting evidence")
    val_cmd.add_argument("--json", action="store_true", help="Emit structured JSON output")

    demo_cmd = sub.add_parser("demo", help="Run demo with built-in test cases (no API needed)")
    demo_cmd.add_argument("--json", action="store_true", help="Emit structured JSON output")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    if args.command == "plan":
        asyncio.run(run_plan(args))
    elif args.command == "validate":
        run_validate(args)
    elif args.command == "demo":
        run_demo(as_json=args.json)
    else:
        parser.print_help()
        sys.exit(1)
