"""Configuration check for skill activation.

Verifies skill configuration before activation and provides helpful
guidance when setup is incomplete.

Usage:
    from shared.config_check import check_skill_config, require_skill_config

    # Check without blocking
    status = check_skill_config("encyclopedia")
    if not status.ready:
        print(status.message)

    # Check and exit if not ready (for CLI entry points)
    require_skill_config("encyclopedia")  # Exits with code 78 if not configured
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Literal

# Exit code for "configuration error" (BSD sysexits.h EX_CONFIG)
EX_CONFIG = 78

# Project root (cognitive-construct/)
PROJECT_ROOT = Path(__file__).parent.parent

# Per-skill, per-capability provider environment variables.
# Each capability lists the env vars that satisfy it; a capability with an
# empty tuple needs no credentials (pure local / stdlib path).
# A capability is satisfied when AT LEAST ONE of its vars is configured.
SKILL_PROVIDER_VARS: dict[str, dict[str, tuple[str, ...]]] = {
    "volition": {
        "code_edit": (),  # local stdlib AST, zero keys
        "llm_call": (
            "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "DEEPSEEK_API_KEY",
            "GEMINI_API_KEY", "XAI_API_KEY", "MISTRAL_API_KEY",
        ),
        "web_search": ("OPENAI_API_KEY",),
        "security": ("SHODAN_API_KEY",),
    },
    "encyclopedia": {
        "local_corpus": (),  # local SQLite FTS5, zero keys
        "search": ("EXA_API_KEY", "PERPLEXITY_API_KEY", "KAGI_API_KEY", "SEARXNG_URL"),
        "context7": ("CONTEXT7_API_KEY",),
    },
    "rhetoric": {
        "validate": (),
        "demo": (),
        "plan": (
            "OPENAI_API_KEY", "OPENROUTER_API_KEY",
            "DEEPSEEK_API_KEY", "OLLAMA_URL", "INCEPTION_API_KEY",
        ),
    },
    "inland-empire": {
        "default": (),
    },
}

# Capability used when a caller does not name one.
DEFAULT_CAPABILITY: dict[str, str] = {
    "volition": "llm_call",
    "encyclopedia": "search",
    "rhetoric": "plan",
    "inland-empire": "default",
}


@dataclass
class ConfigStatus:
    """Configuration status for a skill."""

    skill: str
    ready: bool
    configured: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    message: str = ""
    setup_command: str = ""

    def to_dict(self) -> dict:
        """Convert to dict for JSON serialization."""
        return {
            "skill": self.skill,
            "ready": self.ready,
            "configured": self.configured,
            "missing": self.missing,
            "message": self.message,
            "setup_command": self.setup_command,
        }


@lru_cache(maxsize=16)
def load_env_file(path: Path) -> dict[str, str]:
    """Load environment variables from a .env file (cached)."""
    env: dict[str, str] = {}
    if not path.exists():
        return env
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" in line:
                    key, _, value = line.partition("=")
                    key = key.strip()
                    value = value.strip().strip('"').strip("'")
                    if value:
                        env[key] = value
    except OSError:
        pass
    return env


def get_env_value(var_name: str, skill_name: str) -> str | None:
    """Get environment variable value from various sources."""
    # 1. Check current environment
    if var_name in os.environ:
        return os.environ[var_name]

    # 2. Check skill-specific .env.local
    skill_env = PROJECT_ROOT / skill_name / ".env.local"
    env = load_env_file(skill_env)
    if var_name in env:
        return env[var_name]

    # 3. Check project root .env.local
    root_env = PROJECT_ROOT / ".env.local"
    env = load_env_file(root_env)
    if var_name in env:
        return env[var_name]

    return None


def check_skill_config(
    skill_name: str,
    *,
    capability: str | None = None,
    required_any: tuple[str, ...] | None = None,
) -> ConfigStatus:
    """Check if a skill is properly configured.

    Parameters
    ----------
    skill_name : str
        Name of the skill to check (e.g., "encyclopedia", "rhetoric").
    capability : str | None
        Capability within the skill (e.g., "llm_call", "local_corpus").
        Resolves to that capability's provider variables.
    required_any : tuple[str, ...] | None
        Explicit provider variables; at least one must be configured.
        Overrides ``capability``.

    Returns
    -------
    ConfigStatus
        Status object with ready flag, configured vars, and guidance.
    """
    if skill_name not in SKILL_PROVIDER_VARS:
        return ConfigStatus(
            skill=skill_name,
            ready=False,
            message=f"Unknown skill: {skill_name}",
        )

    if required_any is None:
        if capability is None:
            capability = DEFAULT_CAPABILITY.get(skill_name, "")
        required_any = SKILL_PROVIDER_VARS[skill_name].get(capability, ())

    setup_cmd = f"uv run scripts/setup.py --get-keys {skill_name}"

    # Capability needs no external provider (pure local path).
    if not required_any:
        return ConfigStatus(
            skill=skill_name,
            ready=True,
            configured=[],
            missing=[],
            message="",
            setup_command=setup_cmd,
        )

    configured = [v for v in required_any if get_env_value(v, skill_name)]

    if configured:
        return ConfigStatus(
            skill=skill_name,
            ready=True,
            configured=configured,
            missing=[],
            message=f"{skill_name} is ready ({len(configured)} provider(s) configured)",
            setup_command=setup_cmd,
        )

    missing = [f"(need at least one of: {', '.join(required_any)})"]
    return ConfigStatus(
        skill=skill_name,
        ready=False,
        configured=[],
        missing=missing,
        message=(
            f"{skill_name} needs configuration.\n"
            f"Missing: {missing[0]}\n"
            f"Run: {setup_cmd}"
        ),
        setup_command=setup_cmd,
    )


def require_skill_config(
    skill_name: str,
    exit_on_error: bool = True,
    output_format: Literal["text", "json"] = "text",
    *,
    capability: str | None = None,
    required_any: tuple[str, ...] | None = None,
) -> ConfigStatus:
    """Check skill config and optionally exit if not ready.

    For use at the start of skill main() functions.

    Parameters
    ----------
    skill_name : str
        Name of the skill to check.
    exit_on_error : bool
        If True, exit with EX_CONFIG (78) when not configured.
    output_format : str
        Output format for error message ("text" or "json").
    capability : str | None
        Capability within the skill to check (see ``check_skill_config``).
    required_any : tuple[str, ...] | None
        Explicit provider variables; at least one must be configured.

    Returns
    -------
    ConfigStatus
        Status object (only returned if ready or exit_on_error=False).
    """
    status = check_skill_config(
        skill_name, capability=capability, required_any=required_any
    )

    if status.ready:
        return status

    if output_format == "json":
        import json
        print(json.dumps({
            "status": "error",
            "code": EX_CONFIG,
            "error": "configuration_required",
            "skill": skill_name,
            "missing": status.missing,
            "configured": status.configured,
            "setup_command": status.setup_command,
            "message": f"Run '{status.setup_command}' to configure API keys",
        }))
    else:
        # Rich output if available, plain text otherwise
        try:
            from rich.console import Console
            from rich.panel import Panel

            console = Console(stderr=True)
            console.print()
            console.print(Panel(
                f"[bold yellow]{skill_name.title()}[/] needs configuration\n\n"
                f"[dim]Missing:[/] {', '.join(status.missing)}\n\n"
                f"[bold]To configure, run:[/]\n"
                f"  [cyan]{status.setup_command}[/]\n\n"
                f"[dim]Or for interactive setup:[/]\n"
                f"  [cyan]uv run scripts/setup.py[/]",
                title="Configuration Required",
                border_style="yellow",
            ))
            console.print()
        except ImportError:
            print(f"\n{'='*60}", file=sys.stderr)
            print(f" {skill_name.title()} needs configuration", file=sys.stderr)
            print(f"{'='*60}", file=sys.stderr)
            print(f"\nMissing: {', '.join(status.missing)}", file=sys.stderr)
            print("\nTo configure, run:", file=sys.stderr)
            print(f"  {status.setup_command}", file=sys.stderr)
            print("\nOr for interactive setup:", file=sys.stderr)
            print("  uv run scripts/setup.py\n", file=sys.stderr)

    if exit_on_error:
        sys.exit(EX_CONFIG)

    return status


def get_all_skills_status() -> dict[str, ConfigStatus]:
    """Get configuration status for all skills."""
    return {
        skill: check_skill_config(skill)
        for skill in SKILL_PROVIDER_VARS
    }
