#!/usr/bin/env python3
"""
Rhetoric: Toulmin Argumentation Engine
CLI entrypoint for symbolic argument validation and delivery strategy.
"""

import argparse
import asyncio
import sys
from pathlib import Path

# Add scripts dir and repo root to path for local & shared imports
_scripts_dir = Path(__file__).parent
_repo_root = _scripts_dir.parent.parent
sys.path.insert(0, str(_scripts_dir))
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))


def main() -> None:
    parser = argparse.ArgumentParser(description="Rhetoric: Toulmin Argumentation Engine")
    subparsers = parser.add_subparsers(dest="command", help="Command to execute")

    plan_parser = subparsers.add_parser("plan", help="Analyze argument structure (Toulmin)")
    plan_parser.add_argument("intent", help="The argument to analyze")
    plan_parser.add_argument("--no-bridge", action="store_true", help="Skip analogy bridge")
    plan_parser.add_argument("--contradict", nargs="*", default=[], help="Known contradicting evidence")
    plan_parser.add_argument("--support", nargs="*", default=[], help="Known supporting evidence")
    plan_parser.add_argument("--auto-crossref", action="store_true", help="Pull cached Encyclopedia context for Pass 3")
    plan_parser.add_argument(
        "--provider",
        choices=["inception", "openai", "openrouter", "deepseek", "ollama"],
        default=None,
        help="Override LLM provider (default: auto-detect from environment)",
    )
    plan_parser.add_argument("--model", default=None, help="Override LLM model name")
    plan_parser.add_argument(
        "--audience-position",
        choices=["agrees", "neutral", "skeptical", "opposed", "unknown"],
        default="unknown",
        help="Audience stance for delivery strategy selection",
    )
    plan_parser.add_argument(
        "--knowledge-level",
        choices=["novice", "intermediate", "expert", "unknown"],
        default="unknown",
        help="Audience domain expertise level",
    )
    plan_parser.add_argument("--pushbacks", type=int, default=0, help="Prior pushback count")
    plan_parser.add_argument("--agreements", type=int, default=0, help="Prior agreement count")
    plan_parser.add_argument("--questions", type=int, default=0, help="Prior question count")
    plan_parser.add_argument("--json", action="store_true", help="Emit structured JSON output")

    validate_parser = subparsers.add_parser("validate", help="Validate a Toulmin graph from JSON")
    validate_parser.add_argument("file", help="Path to JSON ArgumentGraph file")
    validate_parser.add_argument("--contradict", nargs="*", default=[], help="Known contradicting evidence")
    validate_parser.add_argument("--json", action="store_true", help="Emit structured JSON output")

    demo_parser = subparsers.add_parser("demo", help="Run Toulmin validation demos (no API needed)")
    demo_parser.add_argument("--json", action="store_true", help="Emit structured JSON output")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    if args.command == "plan":
        from toulmin.cli import run_plan
        asyncio.run(run_plan(args))
    elif args.command == "validate":
        from toulmin.cli import run_validate
        run_validate(args)
    elif args.command == "demo":
        from toulmin.cli import run_demo
        run_demo(as_json=args.json)


if __name__ == "__main__":
    main()
