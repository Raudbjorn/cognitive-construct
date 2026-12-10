"""Single source of truth for the skill set.

Every machine-readable skill registry derives from this module. Prose surfaces
(README, index.html, docs/designs.md, marketplace descriptions) stay hand-written.

This module is stdlib-only and imports nothing from ``shared.*``: it is imported
by ``shared.validators``, ``shared.membrane``, ``shared.config_check`` and
``scripts/setup.py``.
"""

from __future__ import annotations

SKILLS: tuple[str, ...] = ("encyclopedia", "inland-empire", "rhetoric", "volition")
SYSTEM_SKILL: str = "system"

# The capability each skill can run with zero credentials. Since the standalone
# rework every skill has one; the API keys only unlock optional external
# adapters (web search, hosted LLMs, Shodan, hosted memory).
CORE_CAPABILITY: dict[str, str] = {
    "encyclopedia": "local_corpus",
    "rhetoric": "validate",
    "volition": "code_edit",
    "inland-empire": "default",
}

# Capability used when a caller does not name one.
DEFAULT_CAPABILITY: dict[str, str] = {
    "volition": "llm_call",
    "encyclopedia": "search",
    "rhetoric": "plan",
    "inland-empire": "default",
}

# Per-skill, per-capability provider environment variables.
# Each capability lists the env vars that satisfy it; a capability with an
# empty tuple needs no credentials (pure local / stdlib path).
# A capability is satisfied when AT LEAST ONE of its vars is configured.
PROVIDER_VARS: dict[str, dict[str, tuple[str, ...]]] = {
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

# Skill icons
ICONS: dict[str, str] = {
    "encyclopedia": "📚",
    "inland-empire": "🧠",
    "rhetoric": "💭",
    "volition": "⚡",
}

DISPLAY_NAMES: dict[str, str] = {
    "encyclopedia": "Encyclopedia",
    "inland-empire": "Inland Empire",
    "rhetoric": "Rhetoric",
    "volition": "Volition",
}
