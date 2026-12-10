#!/usr/bin/env python3
"""
Volition: The Will to Act

Executive skill entrypoint for semantic code editing, LLM consultation,
web search, and security reconnaissance.

Usage:
    python3 volition.py act "refactor authentication for security"
    python3 volition.py edit "UserAuth.validate" "add rate limiting"
    python3 volition.py query web "Python 3.13 features"
    python3 volition.py query llm "JWT rotation best practices" --tag coding
    python3 volition.py query security "exposed MongoDB" --confirm
    python3 volition.py capabilities
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import difflib
import json
import logging
import os
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from .classify import ClassificationResult

# Ensure sibling modules and repo root (shared/) are importable in CLI mode
_SCRIPTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPTS_DIR.parent.parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DEFAULT_VOLITION_DIR = Path.home() / ".volition"
VOLITION_DIR = _DEFAULT_VOLITION_DIR

SHODAN_RATE_LIMIT_PER_HOUR = 10
IP_REDACTION_PATTERN = re.compile(r"(\d{1,3}\.\d{1,3})\.\d{1,3}\.\d{1,3}")

# Intent classification keywords
INTENT_KEYWORDS: dict[str, list[str]] = {
    "code_edit": ["refactor", "edit", "modify", "add", "remove", "fix", "update", "change"],
    "llm_call": ["explain", "analyze", "review", "suggest", "consult", "help", "advise"],
    "web_search": ["search", "find", "lookup", "what is", "latest", "current", "news"],
    "security": ["scan", "expose", "vulnerability", "shodan", "security", "recon"],
}


class ExitCode:
    """Exit codes for CLI commands."""

    SUCCESS = 0
    INVALID_INPUT = 1
    RESOURCE_NOT_FOUND = 2
    BACKEND_UNAVAILABLE = 3
    PERMISSION_DENIED = 4


# ---------------------------------------------------------------------------
# Result Type (inline for standalone operation)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Ok[T]:
    """Success case."""

    value: T

    def is_ok(self) -> bool:
        return True

    def is_err(self) -> bool:
        return False


@dataclass(frozen=True, slots=True)
class Err[E]:
    """Error case."""

    error: E

    def is_ok(self) -> bool:
        return False

    def is_err(self) -> bool:
        return True


type Result[T, E] = Ok[T] | Err[E]


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class VolitionError:
    """Error from Volition operations."""

    message: str
    code: int = ExitCode.BACKEND_UNAVAILABLE
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ActionResult:
    """Result from an action."""

    status: Literal["success", "error", "confirmation_required"]
    handler: str | None = None
    summary: str | None = None
    data: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CapabilityStatus:
    """Status of a capability."""

    status: Literal["available", "unavailable", "restricted"]
    backend: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Environment & Configuration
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


def _ensure_volition_dir() -> None:
    """Ensure the Volition state directory exists."""
    _resolve_volition_dir().mkdir(parents=True, exist_ok=True)


def _load_env_local() -> None:
    """Load environment variables from volition/.env.local and repo root .env.local."""
    skill_dir = Path(__file__).resolve().parent.parent
    repo_root = skill_dir.parent
    for env_file in (skill_dir / ".env.local", repo_root / ".env.local"):
        if env_file.exists():
            with open(env_file) as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        key, _, value = line.partition("=")
                        value = value.strip().strip("\"'")
                        os.environ.setdefault(key.strip(), value)


def _is_shodan_disabled() -> bool:
    """Check if Shodan is disabled via environment."""
    return (
        os.environ.get("VOLITION_DISABLE_SHODAN", "").lower() == "true"
        or os.environ.get("NOCP_FLAG_SHODAN_ENABLED", "").lower() == "false"
    )


def _has_api_key(env_var: str) -> bool:
    """Check if an API key is set."""
    return bool(os.environ.get(env_var))


# ---------------------------------------------------------------------------
# Rate Limiting (R.23.1)
# ---------------------------------------------------------------------------


def _load_rate_limits() -> dict[str, Any]:
    """Load rate limit state."""
    rate_limits_file = _resolve_volition_dir() / "rate_limits.json"
    if rate_limits_file.exists():
        try:
            with open(rate_limits_file) as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            pass
    return {"shodan": {"count": 0, "window_start": 0}}


def _save_rate_limits(state: dict[str, Any]) -> None:
    """Save rate limit state."""
    _ensure_volition_dir()
    with open(_resolve_volition_dir() / "rate_limits.json", "w") as f:
        json.dump(state, f)


def _check_shodan_rate_limit() -> Result[None, VolitionError]:
    """Check and update Shodan rate limit."""
    state = _load_rate_limits()
    shodan = state.get("shodan", {"count": 0, "window_start": 0})

    now = time.time()
    window_start = shodan.get("window_start", 0)
    count = shodan.get("count", 0)

    # Reset window if hour has passed
    if now - window_start > 3600:
        shodan = {"count": 0, "window_start": now}
        count = 0
        state["shodan"] = shodan
        _save_rate_limits(state)

    if shodan["count"] >= SHODAN_RATE_LIMIT_PER_HOUR:
        remaining = int(3600 - (now - shodan["window_start"]))
        return Err(
            VolitionError(
                message=f"Shodan rate limit exceeded ({SHODAN_RATE_LIMIT_PER_HOUR}/hour). "
                f"Try again in {remaining}s.",
                code=ExitCode.PERMISSION_DENIED,
            )
        )

    # Increment counter
    shodan["count"] = count + 1
    state["shodan"] = shodan
    _save_rate_limits(state)
    return Ok(None)


# ---------------------------------------------------------------------------
# Audit Logging (R.22.4)
# ---------------------------------------------------------------------------


def _audit_log(entry: dict[str, Any]) -> None:
    """Append to general audit log."""
    _ensure_volition_dir()
    entry["timestamp"] = datetime.now().isoformat()
    with open(_resolve_volition_dir() / "audit.log", "a") as f:
        f.write(json.dumps(entry) + "\n")


def _shodan_audit_log(
    query: str,
    target: str | None,
    result_count: int,
    severity: str = "INFO",
) -> None:
    """Append to Shodan-specific audit log with severity (R.22.4)."""
    _ensure_volition_dir()
    entry = {
        "timestamp": datetime.now().isoformat(),
        "requester": os.environ.get("USER", "unknown"),
        "query": query,
        "target": target,
        "result_count": result_count,
        "severity": severity,
    }
    with open(_resolve_volition_dir() / "shodan_audit.jsonl", "a") as f:
        f.write(json.dumps(entry) + "\n")


# ---------------------------------------------------------------------------
# Data Redaction (R.22.3)
# ---------------------------------------------------------------------------


def _redact_ip(ip: str) -> str:
    """Partially redact IP address."""
    match = IP_REDACTION_PATTERN.match(ip)
    if match:
        return f"{match.group(1)}.xxx.xxx"
    return ip


def _redact_shodan_results(data: dict[str, Any]) -> dict[str, Any]:
    """Redact sensitive data from Shodan results."""
    if "matches" in data:
        for match in data["matches"]:
            if "ip_str" in match:
                match["ip"] = _redact_ip(match.pop("ip_str"))
    if "ip_str" in data:
        data["ip"] = _redact_ip(data.pop("ip_str"))
    return data


# ---------------------------------------------------------------------------
# Intent Classification
# ---------------------------------------------------------------------------


def _classify_intent(action: str) -> str:
    """Classify action intent based on keywords (legacy fallback)."""
    action_lower = action.lower()
    scores = {category: 0 for category in INTENT_KEYWORDS}

    for category, keywords in INTENT_KEYWORDS.items():
        for keyword in keywords:
            if keyword in action_lower:
                scores[category] += 1

    # Return category with highest score, default to llm_call
    best = max(scores, key=lambda k: scores[k])
    return best if scores[best] > 0 else "llm_call"


def _classify_intent_v2(action: str) -> "ClassificationResult":
    """Classify intent using the new embedding + keyword fusion engine.

    Falls back to legacy keyword classification if the engine fails.
    """
    try:
        from .classify import classify_intent, ClassificationResult, CandidateScore
    except ImportError:
        from classify import classify_intent, ClassificationResult, CandidateScore

    try:
        return classify_intent(action)
    except Exception:
        logger.warning("New classification engine failed, using legacy fallback", exc_info=True)
        handler = _classify_intent(action)
        return ClassificationResult(
            action=action,
            candidates=[CandidateScore(handler=handler, fused_score=1.0)],
            selected=handler,
            confidence=1.0,
            above_threshold=True,
        )


# ---------------------------------------------------------------------------
# Backend Handlers
# ---------------------------------------------------------------------------


def _locate_symbol_in_project(symbol: str, project: str) -> dict[str, Any] | None:
    """Locate a symbol definition (Class, Class.method, or function) in project files."""
    root = Path(project).resolve()
    if not root.exists():
        return None

    parts = [p for p in symbol.split(".") if p]
    target_class = parts[0] if len(parts) > 1 else None
    target_name = parts[-1] if parts else symbol
    skip_dirs = {".git", "node_modules", "__pycache__", ".venv", "venv", "target", "dist"}

    # 1. Exact Python AST symbol search
    for py_file in root.rglob("*.py"):
        if any(part in skip_dirs for part in py_file.parts):
            continue
        try:
            tree = ast.parse(py_file.read_text(encoding="utf-8", errors="ignore"))
        except (SyntaxError, OSError):
            continue
        for node in ast.walk(tree):
            if target_class:
                if isinstance(node, ast.ClassDef) and node.name == target_class:
                    for item in node.body:
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == target_name:
                            return {
                                "file": str(py_file.relative_to(root)),
                                "start_line": item.lineno,
                                "end_line": getattr(item, "end_lineno", item.lineno),
                                "kind": "method",
                            }
            elif isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == target_name:
                return {
                    "file": str(py_file.relative_to(root)),
                    "start_line": node.lineno,
                    "end_line": getattr(node, "end_lineno", node.lineno),
                    "kind": "class" if isinstance(node, ast.ClassDef) else "function",
                }

    # 2. Multi-language regex fallback (.ts, .tsx, .js, .rs, .go)
    def_re = re.compile(
        rf"\b(?:function|class|fn|struct|interface|type|const|let|func)\s+{re.escape(target_name)}\b"
    )
    for ext in ("*.ts", "*.tsx", "*.js", "*.rs", "*.go"):
        for src_file in root.rglob(ext):
            if any(part in skip_dirs for part in src_file.parts):
                continue
            try:
                for idx, line in enumerate(src_file.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                    if def_re.search(line):
                        return {
                            "file": str(src_file.relative_to(root)),
                            "start_line": idx,
                            "end_line": idx,
                            "kind": "symbol",
                        }
            except OSError:
                continue

    return None


def _extract_symbol_from_action(action: str, project: str = ".") -> str | None:
    """Extract a code symbol candidate from a natural-language action.

    Candidates are tried in order: backticked, dotted, snake_case, CamelCase.
    The first candidate that actually resolves to a definition in the
    project wins; ``None`` means nothing in the workspace matched.
    """
    patterns = (
        re.compile(r"`([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?)`"),
        re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*)\b"),
        re.compile(r"\b([a-z][a-z0-9]*(?:_[a-z0-9]+)+)\b"),
        re.compile(r"\b([A-Z][A-Za-z0-9]*)\b"),
        re.compile(r"\b([a-z][a-z0-9]{2,})\b"),
    )
    stopwords = frozenset({
        "the", "and", "for", "with", "from", "into", "that", "this", "add",
        "fix", "edit", "update", "refactor", "change", "modify", "docstring",
        "function", "method", "class", "file", "code", "replace", "remove",
        "delete", "rename", "make", "use", "using", "not", "all", "new",
    })
    seen: set[str] = set()
    for idx, pattern in enumerate(patterns):
        for match in pattern.finditer(action):
            candidate = match.group(1)
            if candidate in seen or (idx == 4 and candidate in stopwords):
                continue
            seen.add(candidate)
            if _locate_symbol_in_project(candidate, project) is not None:
                return candidate
    return None


def _symbol_node(lines: list[str], location: dict[str, Any]) -> ast.AST | None:
    """Return the AST node for the located symbol, or None."""
    try:
        tree = ast.parse("\n".join(lines))
    except SyntaxError:
        return None
    start = location.get("start_line")
    end = location.get("end_line")
    for node in ast.walk(tree):
        if not isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if node.lineno != start:
            continue
        if end is not None and getattr(node, "end_lineno", node.lineno) != end:
            continue
        return node
    return None


def _docstring_span(
    lines: list[str], location: dict[str, Any]
) -> tuple[int, int] | None:
    """Return the (start, end) 0-based line indices of the symbol's docstring."""
    node = _symbol_node(lines, location)
    if node is None or not getattr(node, "body", None):
        return None
    first = node.body[0]
    if not (
        isinstance(first, ast.Expr)
        and isinstance(first.value, ast.Constant)
        and isinstance(first.value.value, str)
    ):
        return None
    return (first.lineno - 1, first.end_lineno - 1)


def _docstring_new_lines(
    lines: list[str],
    location: dict[str, Any],
    replacement: str,
) -> list[str] | None:
    """Return the file's lines with the located symbol's docstring set.

    An existing docstring is replaced; a symbol without one gets one inserted
    at the top of its body.
    """
    node = _symbol_node(lines, location)
    if node is None or not getattr(node, "body", None):
        return None
    text = replacement.replace("\\", "\\\\")
    quote = next((q for q in ('"""', "'''") if q not in text), None)
    if quote is None:
        quote = '"""'
        text = text.replace('"""', r'\"\"\"')
    if text.endswith(quote[0]):
        prefix = text[:-1]
        if (len(prefix) - len(prefix.rstrip("\\"))) % 2 == 0:
            text = f"{prefix}\\{text[-1]}"
    def _format_doc_lines(head: str, tail: str, cont_indent: str) -> list[str]:
        parts = f"{quote}{text}{quote}".splitlines()
        if len(parts) == 1:
            return [f"{head}{parts[0]}{tail}"]
        out = [f"{head}{parts[0]}"]
        for mid in parts[1:-1]:
            out.append(f"{cont_indent}{mid}" if mid else "")
        last = parts[-1]
        out.append(f"{cont_indent}{last}{tail}" if last else tail)
        return out

    span = _docstring_span(lines, location)
    if span is None:
        first = node.body[0]
        # If the first body statement is a single-line inline suite (e.g. `def f(): return 1`),
        # bail out rather than splitting the `def` header line.
        if first.lineno == node.lineno:
            return None
        decorators = getattr(first, "decorator_list", None) or []
        anchor = decorators[0] if decorators else first
        body_idx = anchor.lineno - 1
        indent = " " * (len(lines[body_idx]) - len(lines[body_idx].lstrip()))
        doc_lines = _format_doc_lines(indent, "", indent)
        return lines[:body_idx] + doc_lines + lines[body_idx:]
    start, end = span
    first = node.body[0]
    if first.end_col_offset is None:
        return None
    head = lines[start].encode("utf-8")[: first.col_offset].decode("utf-8")
    tail = lines[end].encode("utf-8")[first.end_col_offset :].decode("utf-8")
    cont_indent = (
        head
        if not head.strip()
        else " " * (len(lines[start]) - len(lines[start].lstrip()) + 4)
    )
    updated_lines = _format_doc_lines(head, tail, cont_indent)
    return lines[:start] + updated_lines + lines[end + 1 :]

def _docstring_diff(
    lines: list[str],
    location: dict[str, Any],
    replacement: str,
    label: str,
) -> str | None:
    """Diff that sets a symbol's docstring to `replacement`.

    Diffs the whole file so the hunk header carries absolute line numbers and
    the surrounding context.
    """
    new_lines = _docstring_new_lines(lines, location, replacement)
    if new_lines is None:
        return None
    diff = difflib.unified_diff(
        lines,
        new_lines,
        fromfile=f"a/{label}",
        tofile=f"b/{label}",
        lineterm="",
    )
    return "\n".join(diff)


async def _handle_code_edit(
    symbol: str,
    change: str,
    project: str = ".",
    fallback: bool = False,
    *,
    replacement: str | None = None,
) -> Result[ActionResult, VolitionError]:
    """Locate a symbol and prepare a semantic code edit (or return NOT_FOUND)."""
    location = _locate_symbol_in_project(symbol, project)
    if location is None:
        return Err(
            VolitionError(
                message=f"Symbol not found: {symbol} in {Path(project).resolve()}",
                code=ExitCode.RESOURCE_NOT_FOUND,
            )
        )

    _audit_log({
        "action": "code_edit_locate",
        "symbol": symbol,
        "file": location["file"],
        "lines": [location["start_line"], location["end_line"]],
        "fallback": fallback,
    })

    # If an LLM provider is configured and fallback is requested, generate a concrete patch suggestion
    suggestion: str | None = None
    if replacement is not None:
        # Deterministic local preview: set the located symbol's docstring.
        file_path = Path(project).resolve() / location["file"]
        try:
            lines = file_path.read_text(encoding="utf-8").splitlines()
            suggestion = _docstring_diff(lines, location, replacement, location["file"])
        except OSError:
            suggestion = None
    elif fallback:
        file_path = Path(project).resolve() / location["file"]
        try:
            lines = file_path.read_text(encoding="utf-8").splitlines()
            snippet = "\n".join(lines[max(0, location["start_line"] - 1):location["end_line"]])
            llm_res = await _handle_llm_call(
                f"Generate a minimal unified diff to apply this change to `{symbol}` "
                f"in `{location['file']}`:\nChange: {change}\n\nCurrent code:\n```\n{snippet[:3000]}\n```",
                tag="coding",
            )
            if llm_res.is_ok():
                suggestion = llm_res.value.data.get("response")
        except OSError:
            pass

    return Ok(
        ActionResult(
            status="success",
            handler="code_edit",
            summary=(
                f"Located {location['kind']} '{symbol}' at "
                f"{location['file']}:{location['start_line']}-{location['end_line']}"
            ),
            data={
                "symbol": symbol,
                "file": location["file"],
                "start_line": location["start_line"],
                "end_line": location["end_line"],
                "kind": location["kind"],
                "change": change,
                "mode": "locate_only",
                "applied": False,
                "patch_suggestion": suggestion,
            },
        )
    )


async def _handle_llm_call(
    prompt: str,
    provider: str | None = None,
    tag: str = "general",
) -> Result[ActionResult, VolitionError]:
    """Handle LLM consultation via cross-llm-mcp."""
    try:
        # Attempt to import the client
        sys.path.insert(0, str(Path(__file__).parent / "cross-llm-mcp" / "src"))
        from cross_llm_mcp import CrossLLMClient

        client = CrossLLMClient()
        available = client.get_available_providers()

        if not available:
            return Err(
                VolitionError(
                    message="No LLM providers configured. Set OPENAI_API_KEY, ANTHROPIC_API_KEY, or DEEPSEEK_API_KEY.",
                    code=ExitCode.BACKEND_UNAVAILABLE,
                )
            )

        result = await client.call(prompt, provider=provider, tag=tag)  # type: ignore

        if result.is_err():
            return Err(
                VolitionError(
                    message=result.error.message,
                    code=ExitCode.BACKEND_UNAVAILABLE,
                )
            )

        _audit_log({"action": "llm_call", "tag": tag, "provider": result.value.provider})

        return Ok(
            ActionResult(
                status="success",
                handler="llm_call",
                summary=result.value.response[:200] + "..." if len(result.value.response) > 200 else result.value.response,
                data={
                    "provider": result.value.provider,
                    "model": result.value.model,
                    "response": result.value.response,
                },
            )
        )

    except ImportError:
        return Err(
            VolitionError(
                message="cross-llm-mcp backend not available",
                code=ExitCode.BACKEND_UNAVAILABLE,
            )
        )


async def _handle_web_search(query: str) -> Result[ActionResult, VolitionError]:
    """Handle web search via openai-websearch-mcp."""
    try:
        sys.path.insert(0, str(Path(__file__).parent / "openai-websearch-mcp" / "src"))
        from openai_websearch_mcp import OpenAIWebSearchClient

        client = OpenAIWebSearchClient()
        result = await client.search(query)

        if result.is_err():
            return Err(
                VolitionError(
                    message=result.error.message,
                    code=ExitCode.BACKEND_UNAVAILABLE,
                )
            )

        _audit_log({"action": "web_search", "query": query})

        return Ok(
            ActionResult(
                status="success",
                handler="web_search",
                summary=result.value.content[:200] + "..." if len(result.value.content) > 200 else result.value.content,
                data={"content": result.value.content},
            )
        )

    except ImportError:
        return Err(
            VolitionError(
                message="openai-websearch-mcp backend not available",
                code=ExitCode.BACKEND_UNAVAILABLE,
            )
        )


async def _handle_security_query(
    query: str,
    confirm: bool = False,
) -> Result[ActionResult, VolitionError]:
    """Handle security query via mcp-shodan with safety constraints (R.22-R.23)."""
    # R.22.2: Check if disabled
    if _is_shodan_disabled():
        return Err(
            VolitionError(
                message="Shodan queries disabled via VOLITION_DISABLE_SHODAN or NOCP_FLAG_SHODAN_ENABLED=false",
                code=ExitCode.PERMISSION_DENIED,
            )
        )

    # R.22.1: Require explicit confirmation
    if not confirm:
        return Ok(
            ActionResult(
                status="confirmation_required",
                handler="security",
                summary="Security queries require explicit confirmation. Use --confirm flag.",
                data={"query": query, "action_required": "--confirm"},
            )
        )

    # R.23.1: Rate limiting
    rate_check = _check_shodan_rate_limit()
    if rate_check.is_err():
        return Err(rate_check.error)

    try:
        sys.path.insert(0, str(Path(__file__).parent / "mcp-shodan" / "src"))
        from mcp_shodan import ShodanClient

        client = ShodanClient()
        result = await client.search(query, limit=10)

        if result.is_err():
            _shodan_audit_log(query, None, 0, severity="ERROR")
            return Err(
                VolitionError(
                    message=result.error.message,
                    code=ExitCode.BACKEND_UNAVAILABLE,
                )
            )

        # R.22.3: Redact results
        raw_data = asdict(result.value)
        redacted = _redact_shodan_results(raw_data)

        # R.22.4: Audit log
        _shodan_audit_log(query, None, result.value.total, severity="INFO")

        return Ok(
            ActionResult(
                status="success",
                handler="security",
                summary=f"Found {result.value.total} results",
                data=redacted,
            )
        )

    except ImportError:
        return Err(
            VolitionError(
                message="mcp-shodan backend not available",
                code=ExitCode.BACKEND_UNAVAILABLE,
            )
        )


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


async def cmd_act(
    action: str,
    handler: str | None = None,
    confirm: bool = False,
    verbose: bool = False,
    dry_run: bool = False,
    system2: bool = False,
    no_recovery: bool = False,
) -> dict[str, Any]:
    """Execute a general action with automatic routing.

    Uses the Volition v7 pipeline: classify (+ trust-zone & completeness) →
    optional System-2 deliberation → CASEL 6-mode policy (EMA-calibrated) →
    DAG plan → 6-pass pre-flight → Safe-Continuation + EDGAR execution →
    intention faithfulness check.
    """
    try:
        try:
            from .classify import (
                assess_information_completeness,
                classify_intent,
                escalate_to_system2,
                format_clarification,
            )
            from .planner import build_plan, build_single_step_plan
            from .preflight import preflight_validate
            from .executor import execute_plan
            from .handlers import get_handler, register_defaults, register_handler, HandlerConfig
            from .policy import (
                ExecutionMode,
                RiskSignals,
                calibrate_failure_prob,
                estimate_scope_multiplier,
                select_execution_mode,
            )
            from .self_model import check_prior_to_mention, verify_intention_faithfulness
            from .epistemic import (
                beta_posterior_from_params,
                compute_handler_posteriors,
                evaluate_epistemic_efe,
            )
        except ImportError:
            from classify import (
                assess_information_completeness,
                classify_intent,
                escalate_to_system2,
                format_clarification,
            )
            from planner import build_plan, build_single_step_plan
            from preflight import preflight_validate
            from executor import execute_plan
            from handlers import get_handler, register_defaults, register_handler, HandlerConfig
            from policy import (
                ExecutionMode,
                RiskSignals,
                calibrate_failure_prob,
                estimate_scope_multiplier,
                select_execution_mode,
            )
            from self_model import check_prior_to_mention, verify_intention_faithfulness
            from epistemic import (
                beta_posterior_from_params,
                compute_handler_posteriors,
                evaluate_epistemic_efe,
            )

        # Register default handlers and wire dispatch functions
        register_defaults()
        _wire_handler_dispatch()

        # Step 1: Classify intent (System 1) + MuddleBench 2x2 completeness check
        classification = classify_intent(action)
        if handler:
            classification.selected = handler
            classification.above_threshold = True
            if classification.confidence < 0.85:
                classification.confidence = 0.85

        # Optional AnyS1 System-2 deliberation on --system2 or low margin (<0.15)
        system2_deliberation: dict[str, Any] | None = None
        if system2 or (classification.above_threshold and classification.margin < 0.15 and not handler):
            system2_deliberation = escalate_to_system2(action, classification)
            rec_handler = system2_deliberation.get("recommended_handler")
            if rec_handler and rec_handler != "clarification" and not handler:
                classification.selected = rec_handler

        selected_handler = (
            classification.selected
            if classification.selected != "clarification"
            else (classification.candidates[0].handler if classification.candidates else "llm_call")
        )
        completeness = assess_information_completeness(selected_handler, action)

        # Load empirical per-handler telemetry for SEAA behavioral inertia calibration
        handler_stats: dict[str, Any] | None = None
        try:
            from shared.state_store import StateStore
            handler_stats = StateStore.get_instance().get_handler_telemetry().get(selected_handler)
        except Exception:
            handler_stats = None

        # Step 2: Epistemic uncertainty (Beta posterior + conformal set + EFE) & CASEL 6-mode policy
        h_cfg = get_handler(selected_handler)
        handler_posterior = compute_handler_posteriors().get(selected_handler) or beta_posterior_from_params(
            selected_handler, 1.0, 1.0, 0.0
        )
        calibrated_p_fail = calibrate_failure_prob(classification.confidence, handler_stats)
        # Constitution Rule 5: strictly monotonic tightening only when degraded with >=3 effective samples
        if handler_posterior.effective_samples >= 3.0 and handler_posterior.regime == "degraded":
            calibrated_p_fail = max(calibrated_p_fail, handler_posterior.failure_prob_upper)

        efe_decision = evaluate_epistemic_efe(
            confidence=classification.confidence,
            margin=classification.margin,
            conformal_set_size=len(classification.conformal_handler_set),
            posterior=handler_posterior,
            reversibility=h_cfg.reversibility if h_cfg else "read",
            base_consequence=h_cfg.base_consequence if h_cfg else 0.25,
            missing_critical_info=not completeness.info_complete,
        )
        epistemic_payload = {
            "conformal_handler_set": list(classification.conformal_handler_set),
            "handler_posterior": handler_posterior.to_dict(),
            "efe": efe_decision.to_dict(),
        }

        signals = RiskSignals(
            handler=selected_handler,
            failure_prob=calibrated_p_fail,
            base_consequence=h_cfg.base_consequence if h_cfg else 0.25,
            reversibility=h_cfg.reversibility if h_cfg else "read",
            scope_multiplier=estimate_scope_multiplier(action),
            missing_critical_info=not completeness.info_complete,
            requires_confirmation=bool(h_cfg.requires_confirmation) if h_cfg else False,
            confirmed=confirm,
        )
        policy_decision = select_execution_mode(signals)

        # Step 2b: Confidence gating (Rule 1) & CASEL non-direct modes
        if not classification.above_threshold or policy_decision.mode == ExecutionMode.CLARIFY:
            result = format_clarification(classification, completeness=completeness)
            result["policy"] = policy_decision.to_dict()
            result["epistemic"] = epistemic_payload
            if verbose:
                result["classification"] = {
                    "candidates": [
                        {
                            "handler": c.handler,
                            "embedding_score": round(c.embedding_score, 3),
                            "keyword_score": round(c.keyword_score, 3),
                            "fused_score": round(c.fused_score, 3),
                        }
                        for c in classification.candidates
                    ]
                }
            return result

        if policy_decision.mode == ExecutionMode.ABSTAIN:
            return {
                "status": "abstained",
                "handler": selected_handler,
                "message": "Expected risk exceeds safe autonomous threshold; abstaining.",
                "policy": policy_decision.to_dict(),
                "epistemic": epistemic_payload,
                "action": action,
            }

        if policy_decision.mode == ExecutionMode.APPROVE and not confirm and not dry_run:
            return {
                "status": "approval_required",
                "handler": selected_handler,
                "message": f"Action requires explicit approval (--confirm): {policy_decision.rationale}",
                "policy": policy_decision.to_dict(),
                "epistemic": epistemic_payload,
                "action": action,
            }

        # Step 3: Build plan
        # When user explicitly overrides handler, build a single-step plan
        # to honor the override instead of re-classifying via build_plan().
        if handler:
            plan = build_single_step_plan(action, classification)
        else:
            plan = build_plan(action, classification=classification)

        # Step 4: Pre-flight validation (Constitution Rule 3)
        preflight = preflight_validate(plan, confirm=confirm, epistemic_decision=efe_decision)
        if verbose:
            preflight_summary = {
                "plan_id": plan.plan_id,
                "status": preflight.status,
                "flags": [
                    {
                        "type": f.type,
                        "severity": f.severity,
                        "step_id": f.step_id,
                        "description": f.description,
                    }
                    for f in preflight.all_flags
                ],
            }

        if preflight.has_critical:
            result = {
                "status": "blocked",
                "message": "Pre-flight validation failed with CRITICAL flags",
                "flags": [
                    {
                        "type": f.type,
                        "severity": f.severity,
                        "step_id": f.step_id,
                        "description": f.description,
                        "remediation": f.remediation,
                    }
                    for f in preflight.all_flags
                    if f.severity == "CRITICAL"
                ],
            }
            result["epistemic"] = epistemic_payload
            if verbose:
                result["preflight"] = preflight_summary
            return result

        # Dry run (or CASEL sandbox preview without explicit --confirm): show plan without executing
        if dry_run or (policy_decision.mode == ExecutionMode.SANDBOX and not confirm):
            result = {
                "status": "dry_run" if dry_run else "sandbox_preview",
                "plan_id": plan.plan_id,
                "handler": classification.selected,
                "confidence": round(classification.confidence, 3),
                "policy": policy_decision.to_dict(),
                "completeness": completeness.to_dict(),
                "epistemic": epistemic_payload,
                "steps": [
                    {
                        "step_id": s.step_id,
                        "handler": s.handler,
                        "action": s.action,
                        "depends_on": s.depends_on,
                        "risk_level": s.risk_level,
                    }
                    for s in plan.steps
                ],
                "preflight": preflight.status,
            }
            if verbose:
                result["classification"] = {
                    "candidates": [
                        {
                            "handler": c.handler,
                            "fused_score": round(c.fused_score, 3),
                        }
                        for c in classification.candidates
                    ]
                }
            if system2_deliberation is not None:
                result["system2_deliberation"] = system2_deliberation
            return result

        # Propagate --confirm to security steps so execution dispatch
        # knows the user confirmed.
        if confirm:
            for step in plan.steps:
                if step.handler == "security":
                    step.inputs["confirm"] = True

        # CASEL VERIFY mode: explicit pre-execution capability & state freshness probe
        verification_trace: dict[str, Any] | None = None
        if policy_decision.mode == ExecutionMode.VERIFY:
            live_caps = cmd_capabilities()
            verification_trace = {
                "verified_at": datetime.now(timezone.utc).isoformat(),
                "handler": selected_handler,
                "capabilities_checked": sorted(live_caps.keys()),
                "preflight_status": preflight.status,
            }

        # Step 5: Check skill config right before live execution, then execute plan.
        # Gates are per handler: a plan made only of local handlers (code_edit)
        # needs zero API keys.
        try:
            from shared.config_check import check_skill_config
            for handler in dict.fromkeys(step.handler for step in plan.steps):
                cfg_status = check_skill_config("volition", capability=handler)
                if not cfg_status.ready:
                    return {
                        "status": "error",
                        "code": 78,
                        "message": cfg_status.message,
                        "handler": handler,
                    }
        except ImportError:
            pass

        outcomes = await execute_plan(
            plan,
            persist_effects=True,
            recovery_budget=0 if no_recovery else 2,
        )
        faithfulness = verify_intention_faithfulness(plan, outcomes)
        prior_to_mention = check_prior_to_mention(
            plan, outcomes, recorded_at=plan.created,
        )

        # Build response
        all_ok = all(o.status == "success" for o in outcomes)
        result = {
            "status": "success" if all_ok else "error",
            "handler": classification.selected,
            "confidence": round(classification.confidence, 3),
            "policy": policy_decision.to_dict(),
            "plan_id": plan.plan_id,
            "epistemic": epistemic_payload,
            "faithfulness": faithfulness,
            "prior_to_mention": prior_to_mention,
            "outcomes": [
                {
                    "step_id": o.step_id,
                    "handler": o.handler,
                    "status": o.status,
                    "summary": o.output_summary,
                    "duration_ms": o.duration_ms,
                    "fallbacks_attempted": o.fallbacks_attempted,
                    "data": o.data,
                }
                for o in outcomes
            ],
        }
        if verification_trace is not None:
            result["verification"] = verification_trace
        if system2_deliberation is not None:
            result["system2_deliberation"] = system2_deliberation
        if verbose:
            result["classification"] = {
                "candidates": [
                    {
                        "handler": c.handler,
                        "embedding_score": round(c.embedding_score, 3),
                        "keyword_score": round(c.keyword_score, 3),
                        "fused_score": round(c.fused_score, 3),
                    }
                    for c in classification.candidates
                ]
            }
            result["preflight"] = preflight_summary
        return result

    except ImportError:
        # Fall back to legacy behavior
        selected_handler = handler or _classify_intent(action)
        return await _cmd_act_legacy(selected_handler, action)


async def _cmd_act_legacy(selected_handler: str, action: str) -> dict[str, Any]:
    """Legacy cmd_act behavior when new modules aren't available."""
    if selected_handler == "code_edit":
        result = await _handle_llm_call(
            f"Analyze this request and suggest specific code changes: {action}",
            tag="coding",
        )
    elif selected_handler == "llm_call":
        result = await _handle_llm_call(action)
    elif selected_handler == "web_search":
        result = await _handle_web_search(action)
    elif selected_handler == "security":
        result = Ok(
            ActionResult(
                status="error",
                handler="security",
                summary="Security queries require explicit confirmation. Use: query security <query> --confirm",
            )
        )
    else:
        result = await _handle_llm_call(action)

    if result.is_err():
        return {"status": "error", "code": result.error.code, "message": result.error.message}

    return asdict(result.value)


def _wire_handler_dispatch() -> None:
    """Wire backend handler functions into the registry."""
    try:
        from .handlers import register_handler, HandlerConfig, get_handler
    except ImportError:
        from handlers import register_handler, HandlerConfig, get_handler

    def _with_prior_context(action: str, inputs: dict[str, Any]) -> str:
        prior = inputs.get("prior_output")
        if not prior:
            return action
        if isinstance(prior, dict):
            prior_text = prior.get("data", {}).get("response") or prior.get("summary") or json.dumps(prior, default=str)
        else:
            prior_text = str(prior)
        return f"{action}\n\nContext from previous step:\n{str(prior_text)[:2000]}"

    async def _dispatch_code_edit(action: str, inputs: dict[str, Any]) -> dict[str, Any]:
        project = inputs.get("project") or "."
        symbol = inputs.get("symbol") or _extract_symbol_from_action(action, project)
        if not symbol:
            return {
                "status": "error",
                "code": ExitCode.RESOURCE_NOT_FOUND,
                "message": f"No matching symbol located in workspace for: {action}",
                "mode": "locate_only",
                "applied": False,
            }
        result = await _handle_code_edit(symbol, action, project)
        if result.is_err():
            return {
                "status": "error",
                "code": result.error.code,
                "message": result.error.message,
                "mode": "locate_only",
                "applied": False,
            }
        return asdict(result.value)

    async def _dispatch_llm_call(action: str, inputs: dict[str, Any]) -> dict[str, Any]:
        result = await _handle_llm_call(_with_prior_context(action, inputs))
        if result.is_err():
            return {"status": "error", "message": result.error.message}
        return asdict(result.value)

    async def _dispatch_web_search(action: str, inputs: dict[str, Any]) -> dict[str, Any]:
        result = await _handle_web_search(action)
        if result.is_err():
            return {"status": "error", "message": result.error.message}
        return asdict(result.value)

    async def _dispatch_security(action: str, inputs: dict[str, Any]) -> dict[str, Any]:
        confirm = bool(inputs.get("confirm") or inputs.get("confirmed"))
        result = await _handle_security_query(action, confirm=confirm)
        if result.is_err():
            return {"status": "error", "message": result.error.message}
        return asdict(result.value)

    # Wire dispatch functions into existing handlers
    for name, fn in [
        ("code_edit", _dispatch_code_edit),
        ("llm_call", _dispatch_llm_call),
        ("web_search", _dispatch_web_search),
        ("security", _dispatch_security),
    ]:
        handler = get_handler(name)
        if handler:
            handler.dispatch_fn = fn


async def cmd_edit(
    symbol: str,
    change: str,
    project: str = ".",
    fallback: bool = False,
    replacement: str | None = None,
) -> dict[str, Any]:
    """Execute semantic code edit."""
    result = await _handle_code_edit(symbol, change, project, fallback, replacement=replacement)

    if result.is_err():
        return {"status": "error", "code": result.error.code, "message": result.error.message}

    return asdict(result.value)


async def cmd_query(service: str, query: str, **kwargs: Any) -> dict[str, Any]:
    """Query external services."""
    if service == "web":
        result = await _handle_web_search(query)
    elif service == "llm":
        result = await _handle_llm_call(
            query,
            provider=kwargs.get("provider"),
            tag=kwargs.get("tag", "general"),
        )
    elif service == "security":
        result = await _handle_security_query(query, confirm=kwargs.get("confirm", False))
    else:
        return {
            "status": "error",
            "code": ExitCode.INVALID_INPUT,
            "message": f"Unknown service: {service}. Valid: web, llm, security",
        }

    if result.is_err():
        return {"status": "error", "code": result.error.code, "message": result.error.message}

    return asdict(result.value)


def cmd_capabilities() -> dict[str, Any]:
    """List available capabilities and their status."""
    _load_env_local()

    capabilities: dict[str, CapabilityStatus] = {}

    # Code editing (AST symbol locator + optional LLM diff synthesis)
    capabilities["code_editing"] = CapabilityStatus(
        status="available",
        backend="ast_symbol_locator",
        details={
            "languages": ["python", "typescript", "javascript", "rust", "go"],
            "mode": "locate_and_plan",
        },
    )

    # LLM consultation
    llm_providers = []
    if _has_api_key("OPENAI_API_KEY"):
        llm_providers.append("openai")
    if _has_api_key("ANTHROPIC_API_KEY"):
        llm_providers.append("anthropic")
    if _has_api_key("DEEPSEEK_API_KEY"):
        llm_providers.append("deepseek")
    if _has_api_key("GEMINI_API_KEY"):
        llm_providers.append("gemini")
    if _has_api_key("XAI_API_KEY"):
        llm_providers.append("grok")
    if _has_api_key("MISTRAL_API_KEY"):
        llm_providers.append("mistral")

    capabilities["llm_consultation"] = CapabilityStatus(
        status="available" if llm_providers else "unavailable",
        backend="cross-llm-mcp",
        details={"providers": llm_providers},
    )

    # Web search
    capabilities["web_search"] = CapabilityStatus(
        status="available" if _has_api_key("OPENAI_API_KEY") else "unavailable",
        backend="openai-websearch",
        details={},
    )

    # Security queries
    if _is_shodan_disabled():
        sec_status: Literal["available", "unavailable", "restricted"] = "unavailable"
        sec_details: dict[str, Any] = {"reason": "disabled via environment"}
    elif _has_api_key("SHODAN_API_KEY"):
        sec_status = "restricted"
        sec_details = {"rate_limit": f"{SHODAN_RATE_LIMIT_PER_HOUR}/hour", "requires_confirmation": True}
    else:
        sec_status = "unavailable"
        sec_details = {"reason": "SHODAN_API_KEY not set"}

    capabilities["security_queries"] = CapabilityStatus(
        status=sec_status,
        backend="shodan",
        details=sec_details,
    )

    return {cap: asdict(status) for cap, status in capabilities.items()}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    """Build argument parser."""
    parser = argparse.ArgumentParser(
        description="Volition: The Will to Act - Executive skill for code editing, LLM consultation, and more.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # act command
    act_parser = subparsers.add_parser("act", help="Execute a general action")
    act_parser.add_argument("action", help="Action to perform (natural language)")
    act_parser.add_argument("--handler", choices=["code_edit", "llm_call", "web_search", "security"], help="Override automatic routing")
    act_parser.add_argument("--confirm", action="store_true", help="Confirm security actions")
    act_parser.add_argument("--verbose", action="store_true", help="Show full classification breakdown")
    act_parser.add_argument("--dry-run", action="store_true", help="Show plan without executing")
    act_parser.add_argument("--system2", action="store_true", help="Force System-2 Toulmin deliberation on routing")
    act_parser.add_argument("--no-recovery", action="store_true", help="Disable EDGAR bounded recovery (strict Rule 6 abort)")

    # edit command
    edit_parser = subparsers.add_parser("edit", help="Perform semantic code edit")
    edit_parser.add_argument("symbol", help="Symbol to edit (e.g., 'UserAuth.validate')")
    edit_parser.add_argument("change", help="Change to apply (natural language)")
    edit_parser.add_argument("--project", default=".", help="Project root directory")
    edit_parser.add_argument("--fallback", action="store_true", help="Ask the configured LLM for a unified-diff suggestion when no --replacement is given; the suggestion is never applied")
    edit_parser.add_argument("--replacement", default=None,
                             help="Docstring text for the located symbol (produces a local unified-diff preview; never writes)")

    # query command
    query_parser = subparsers.add_parser("query", help="Query external services")
    query_parser.add_argument("service", choices=["web", "llm", "security"], help="Service to query")
    query_parser.add_argument("query", help="Query string")
    query_parser.add_argument("--provider", help="Override LLM provider (for llm service)")
    query_parser.add_argument("--tag", default="general", help="Task tag for LLM routing")
    query_parser.add_argument("--confirm", action="store_true", help="Confirm security queries (use with caution)")

    # capabilities command
    subparsers.add_parser("capabilities", help="List available capabilities")

    # commit command (Bratman BDI persistent commitments)
    commit_parser = subparsers.add_parser("commit", help="Manage persistent BDI commitments")
    commit_sub = commit_parser.add_subparsers(dest="commit_action", required=True)

    c_add = commit_sub.add_parser("add", help="Add an active commitment constraining future actions")
    c_add.add_argument("goal", help="Commitment goal description")
    c_add.add_argument("--allow-scope", nargs="*", default=[], help="Allowed scope tokens/paths for edits")
    c_add.add_argument("--deny-scope", nargs="*", default=[], help="Denied scope tokens/paths")
    c_add.add_argument("--forbid-handler", nargs="*", default=[], help="Forbidden handlers (e.g. security web_search)")
    c_add.add_argument("--no-network", action="store_true", help="Block external network handlers")
    c_add.add_argument("--expires", default=None, help="Optional ISO-8601 expiry timestamp")

    commit_sub.add_parser("list", help="List active commitments")

    c_rev = commit_sub.add_parser("revoke", help="Revoke an active commitment by ID")
    c_rev.add_argument("commitment_id", help="Commitment ID (e.g. cmt-a1b2c3d4)")

    c_ful = commit_sub.add_parser("fulfill", help="Mark an active commitment as fulfilled")
    c_ful.add_argument("commitment_id", help="Commitment ID")

    # self-model command (iAm.md evidence-backed capability self-model)
    sm_parser = subparsers.add_parser("self-model", help="Inspect or refresh Volition's evidence-backed iAm.md self-model")
    sm_parser.add_argument("--refresh", action="store_true", help="Write fresh iAm.md and iAm.json to state directory")
    sm_parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON snapshot instead of Markdown")

    return parser


def _output_json(data: dict[str, Any], exit_code: int = 0) -> None:
    """Output JSON and exit."""
    print(json.dumps(data, indent=2, default=str))
    sys.exit(exit_code)


def main() -> None:
    """Main entry point."""
    _load_env_local()
    parser = _build_parser()
    args = parser.parse_args()

    # Check configuration upfront only for direct query commands;
    # `act` runs classify, CASEL policy, and pre-flight before checking backend keys.
    if args.command == "query" and args.service in ("llm", "web"):
        try:
            from shared.config_check import require_skill_config
            capability = "llm_call" if args.service == "llm" else "web_search"
            require_skill_config("volition", output_format="json", capability=capability)
        except ImportError:
            pass  # shared module not available, skip check

    try:
        if args.command == "act":
            result = asyncio.run(cmd_act(
                args.action,
                handler=args.handler,
                confirm=args.confirm,
                verbose=args.verbose,
                dry_run=getattr(args, "dry_run", False),
                system2=getattr(args, "system2", False),
                no_recovery=getattr(args, "no_recovery", False),
            ))
            code = result.get(
                "code",
                ExitCode.SUCCESS if result.get("status") in ("success", "dry_run", "sandbox_preview") else 1,
            )
            _output_json(result, code)

        elif args.command == "edit":
            result = asyncio.run(cmd_edit(
                args.symbol, args.change, args.project, args.fallback,
                replacement=getattr(args, "replacement", None),
            ))
            code = result.get("code", ExitCode.SUCCESS if result.get("status") == "success" else 1)
            _output_json(result, code)

        elif args.command == "query":
            result = asyncio.run(
                cmd_query(
                    args.service,
                    args.query,
                    provider=args.provider,
                    tag=args.tag,
                    confirm=args.confirm,
                )
            )
            code = result.get("code", ExitCode.SUCCESS if result.get("status") == "success" else 1)
            _output_json(result, code)

        elif args.command == "capabilities":
            result = cmd_capabilities()
            _output_json(result, ExitCode.SUCCESS)

        elif args.command == "commit":
            try:
                from .commitments import CommitmentStore
            except ImportError:
                from commitments import CommitmentStore

            store = CommitmentStore()
            if args.commit_action == "add":
                cmt = store.add(
                    args.goal,
                    scope_allow=args.allow_scope,
                    scope_deny=args.deny_scope,
                    forbidden_handlers=args.forbid_handler,
                    allow_external_network=not args.no_network,
                    expires_at=args.expires,
                )
                _output_json({"status": "success", "commitment": cmt.to_dict()}, ExitCode.SUCCESS)
            elif args.commit_action == "list":
                active = [c.to_dict() for c in store.list_active()]
                _output_json({"status": "success", "commitments": active}, ExitCode.SUCCESS)
            elif args.commit_action == "revoke":
                ok = store.revoke(args.commitment_id)
                _output_json(
                    {"status": "success" if ok else "error", "commitment_id": args.commitment_id, "revoked": ok},
                    ExitCode.SUCCESS if ok else ExitCode.RESOURCE_NOT_FOUND,
                )
            elif args.commit_action == "fulfill":
                ok = store.fulfill(args.commitment_id)
                _output_json(
                    {"status": "success" if ok else "error", "commitment_id": args.commitment_id, "fulfilled": ok},
                    ExitCode.SUCCESS if ok else ExitCode.RESOURCE_NOT_FOUND,
                )

        elif args.command == "self-model":
            try:
                from .self_model import build_self_model, render_iam_markdown, write_self_model
            except ImportError:
                from self_model import build_self_model, render_iam_markdown, write_self_model

            snapshot = build_self_model(capabilities=cmd_capabilities())
            paths: dict[str, str] = {}
            if args.refresh:
                md_path, json_path = write_self_model(snapshot)
                paths = {"markdown": str(md_path), "json": str(json_path)}

            if args.as_json:
                payload = {"status": "success", "self_model": snapshot.to_dict()}
                if paths:
                    payload["written"] = paths
                _output_json(payload, ExitCode.SUCCESS)
            else:
                print(render_iam_markdown(snapshot))
                sys.exit(ExitCode.SUCCESS)

    except KeyboardInterrupt:
        _output_json({"status": "error", "code": ExitCode.INVALID_INPUT, "message": "Interrupted"}, ExitCode.INVALID_INPUT)
    except Exception as e:
        _output_json({"status": "error", "code": ExitCode.BACKEND_UNAVAILABLE, "message": str(e)}, ExitCode.BACKEND_UNAVAILABLE)


if __name__ == "__main__":
    main()
