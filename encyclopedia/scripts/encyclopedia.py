#!/usr/bin/env python3
"""
Encyclopedia Skill - Knowledge retrieval for the Cognitive Construct.

Aggregates multiple knowledge sources (Context7, Exa, Perplexity, and an
offline local corpus) using native Python client libraries for backend queries.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import re
import sys
import urllib.parse
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Awaitable

# Import client libraries from sibling packages
sys.path.insert(0, str(Path(__file__).parent))
# Import shared utilities from project root
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

logger = logging.getLogger(__name__)

from context7client import Context7Client
from exaclient import ExaClient, WebSearchOptions, CodeSearchOptions
from kagiclient import KagiClient
from perplexity import PerplexityClient

# Import-guarded Phase 1-2 modules (query pipeline + RRF fusion)
try:
    from shared.query_pipeline import QueryPipeline

    _HAS_QUERY_PIPELINE = True
except ImportError:
    _HAS_QUERY_PIPELINE = False

try:
    from shared.fusion import RRFConfig, RRFEngine, get_source_weights

    _HAS_FUSION = True
except ImportError:
    _HAS_FUSION = False

# Import-guarded Phase 3-5 modules (graceful degradation)
try:
    from source_health import HealthRegistry, HealthState

    _HAS_HEALTH = True
except ImportError:
    _HAS_HEALTH = False

try:
    from semantic_cache import SemanticCache

    _HAS_SEMANTIC_CACHE = True
except ImportError:
    _HAS_SEMANTIC_CACHE = False

try:
    from source_profiler import SourceProfiler

    _HAS_PROFILER = True
except ImportError:
    _HAS_PROFILER = False

# Module-level singletons (lazy-initialized in execute_search)
_query_pipeline: "QueryPipeline | None" = None
_health_registry: "HealthRegistry | None" = None
_semantic_cache: "SemanticCache | None" = None
_source_profiler: "SourceProfiler | None" = None


def _get_query_pipeline() -> "QueryPipeline | None":
    global _query_pipeline
    if not _HAS_QUERY_PIPELINE:
        return None
    if _query_pipeline is None:
        _query_pipeline = QueryPipeline.default()
    return _query_pipeline


def _get_health_registry() -> "HealthRegistry | None":
    global _health_registry
    if not _HAS_HEALTH:
        return None
    if _health_registry is None:
        _health_registry = HealthRegistry(persist=True)
    return _health_registry


def _get_semantic_cache() -> "SemanticCache | None":
    global _semantic_cache
    if not _HAS_SEMANTIC_CACHE:
        return None
    if _semantic_cache is None:
        _semantic_cache = SemanticCache()
        _semantic_cache.load()
    return _semantic_cache


def _get_source_profiler() -> "SourceProfiler | None":
    global _source_profiler
    if not _HAS_PROFILER:
        return None
    if _source_profiler is None:
        _source_profiler = SourceProfiler(persist=True)
    return _source_profiler

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SKILL_DIR = Path(__file__).parent
PROJECT_ROOT = SKILL_DIR.parent
REPO_ROOT = PROJECT_ROOT.parent
ENV_FILE = PROJECT_ROOT / ".env.local"
ENCYCLOPEDIA_DIR = Path.home() / ".encyclopedia"
CACHE_DIR = ENCYCLOPEDIA_DIR / "cache"
SESSIONS_DIR = ENCYCLOPEDIA_DIR / "sessions"
SOURCE_CONFIG_FILE = PROJECT_ROOT / "resources" / "source_config.json"


def load_source_config() -> dict[str, Any]:
    """Load routing and source priority config."""
    default_config = {
        "sources": {
            "context7": {"priority": 100},
            "local_corpus": {"priority": 95},
            "exa": {"priority": 80},
            "perplexity": {"priority": 70},
            "kagi": {"priority": 50},
            "searxng": {"priority": 40},
        },
        "routing": {
            "library_docs": ["context7", "exa"],
            "general_search": ["exa", "perplexity"],
            "code_context": ["local_corpus", "exa"],
            "repository": ["local_corpus"],
        },
        "deduplication": {"similarity_threshold": 0.85, "content_preview_length": 200},
        "timeouts": {"query_timeout_seconds": 10.0, "total_timeout_seconds": 30.0},
    }

    if not SOURCE_CONFIG_FILE.exists():
        return default_config

    try:
        with open(SOURCE_CONFIG_FILE) as f:
            config = json.load(f)
    except (json.JSONDecodeError, OSError):
        return default_config

    return config


SOURCE_CONFIG = load_source_config()

SOURCE_PRIORITY = {
    name: details.get("priority", 0) for name, details in SOURCE_CONFIG.get("sources", {}).items()
}
KNOWN_SOURCES = set(SOURCE_PRIORITY.keys())

SOURCE_ROUTING = SOURCE_CONFIG.get("routing", {})
# Similarity threshold for deduplication. 0.85 provides good balance:
# - High enough to avoid false positives (distinct results marked as duplicates)
# - Low enough to catch paraphrased/reformatted duplicates from different sources
# Derived empirically from testing across Wikipedia, Arxiv, and web sources.
SIMILARITY_THRESHOLD = SOURCE_CONFIG.get("deduplication", {}).get("similarity_threshold", 0.85)
QUERY_TIMEOUT = SOURCE_CONFIG.get("timeouts", {}).get("query_timeout_seconds", 10.0)
TOTAL_TIMEOUT = SOURCE_CONFIG.get("timeouts", {}).get("total_timeout_seconds", 30.0)
OPTIONAL_SOURCES = {"kagi", "searxng"}


class ErrorCode(Enum):
    CONFIG_ERROR = 1
    NOT_FOUND = 2
    BACKEND_UNAVAILABLE = 3
    INTERNAL_ERROR = 4


REPO_HINT_PATTERN = re.compile(
    r"(?:^|(?<=\s))repo:([a-zA-Z_][a-zA-Z0-9_.\-]*(?:/[a-zA-Z0-9_.\-]+)?)(?=$|\s)"
)
TRUTHY = {"1", "true", "yes", "on"}

# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def ensure_dirs() -> None:
    """Ensure config directories exist."""
    ENCYCLOPEDIA_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)


def load_env_local() -> dict[str, str]:
    """Load environment variables from encyclopedia/.env.local and repo root .env.local.

    Uses setdefault so explicit caller environment variables always take precedence.
    """
    env_vars: dict[str, str] = {}
    for env_path in (ENV_FILE, REPO_ROOT / ".env.local"):
        if env_path.exists():
            with open(env_path) as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        key, _, value = line.partition("=")
                        key = key.strip()
                        value = value.strip().strip("\"'")
                        env_vars.setdefault(key, value)
                        os.environ.setdefault(key, value)
    return env_vars


def sanitize_input(text: str) -> str:
    """Sanitize user input."""
    sanitized = re.sub(r'[<>]', '', text)
    return sanitized[:2000]


def parse_bool_env(key: str, default: bool) -> bool:
    """Parse boolean environment variables."""
    value = os.environ.get(key)
    if value is None:
        return default
    return value.strip().lower() in TRUTHY


def output_json(data: dict[str, Any], exit_code: int = 0) -> None:
    """Output JSON response and exit with code."""
    print(json.dumps(data, indent=2, default=str))
    sys.exit(exit_code)


def output_error(code: ErrorCode, message: str) -> None:
    """Output error response and exit."""
    output_json({"status": "error", "code": code.value, "message": message}, code.value)


def get_cache_key(query: str, source: str, query_type: str = "") -> str:
    """Generate cache key for a query isolated by source and query_type (Rule 4)."""
    content = f"{source}:{query_type}:{query}" if query_type else f"{source}:{query}"
    return hashlib.sha256(content.encode()).hexdigest()[:16]


def get_cached(
    query: str,
    source: str,
    max_age: timedelta = timedelta(hours=1),
    query_type: str = "",
) -> dict | None:
    """Get cached response if available and not expired."""
    cache_key = get_cache_key(query, source, query_type)
    cache_file = CACHE_DIR / f"{cache_key}.json"

    if cache_file.exists():
        try:
            with open(cache_file) as f:
                cached = json.load(f)
            cached_time = datetime.fromisoformat(cached.get("timestamp", "2000-01-01"))
            if datetime.now() - cached_time < max_age:
                return cached.get("data")
        except (json.JSONDecodeError, KeyError, ValueError):
            pass
    return None


def set_cache(query: str, source: str, data: dict, query_type: str = "") -> None:
    """Cache a response."""
    ensure_dirs()
    cache_key = get_cache_key(query, source, query_type)
    cache_file = CACHE_DIR / f"{cache_key}.json"

    with open(cache_file, "w") as f:
        json.dump({"timestamp": datetime.now().isoformat(), "data": data}, f)


# ---------------------------------------------------------------------------
# Credentials
# ---------------------------------------------------------------------------

class FeatureFlags:
    """Feature toggles for optional sources."""

    def __init__(self) -> None:
        self._flags = {
            "context7": parse_bool_env("ENCYCLOPEDIA_ENABLE_CONTEXT7", True),
            "kagi": parse_bool_env("ENCYCLOPEDIA_ENABLE_KAGI", False),
            "searxng": parse_bool_env("ENCYCLOPEDIA_ENABLE_SEARXNG", False),
        }

    def enabled(self, source: str) -> bool:
        return self._flags.get(source, True)


@dataclass
class Credentials:
    """Manages API credentials with validation."""
    exa_key: str | None = None
    perplexity_key: str | None = None
    context7_key: str | None = None
    kagi_key: str | None = None
    searxng_url: str | None = None

    @classmethod
    def load(cls) -> "Credentials":
        """Load credentials from environment."""
        load_env_local()
        return cls(
            exa_key=os.environ.get("EXA_API_KEY"),
            perplexity_key=os.environ.get("PERPLEXITY_API_KEY"),
            context7_key=os.environ.get("CONTEXT7_API_KEY"),
            kagi_key=os.environ.get("KAGI_API_KEY"),
            searxng_url=os.environ.get("SEARXNG_URL"),
        )

    def has_any_search(self) -> bool:
        """Check if any search provider is configured."""
        return bool(self.exa_key or self.perplexity_key or self.kagi_key or self.searxng_url)

    def is_source_available(
        self,
        source: str,
        feature_flags: FeatureFlags | None = None,
    ) -> tuple[bool, str | None]:
        """Check if a specific source can be used."""
        if feature_flags and not feature_flags.enabled(source):
            return False, "feature_disabled"

        if source == "context7":
            # context7client hard-requires CONTEXT7_API_KEY
            return bool(self.context7_key), None if self.context7_key else "missing_credentials"
        if source == "exa":
            return bool(self.exa_key), "missing_credentials"
        if source == "perplexity":
            return bool(self.perplexity_key), "missing_credentials"
        if source == "kagi":
            return bool(self.kagi_key), "missing_credentials"
        if source == "searxng":
            return bool(self.searxng_url), "missing_credentials"
        if source == "local_corpus":
            # Local SQLite FTS5 index — no external credentials needed
            return True, None
        return False, "unknown_source"

    def get_available_sources(self, feature_flags: FeatureFlags | None = None) -> list[str]:
        """Get list of sources with valid credentials and enabled flags."""
        available = []
        for source in KNOWN_SOURCES:
            ok, _ = self.is_source_available(source, feature_flags)
            if ok:
                available.append(source)
        return available

    def validate(self) -> tuple[bool, str]:
        """Validate that at least one search provider is available."""
        if not self.has_any_search():
            missing = []
            if not self.exa_key:
                missing.append("EXA_API_KEY")
            if not self.perplexity_key:
                missing.append("PERPLEXITY_API_KEY")
            return False, f"No search providers configured. Set at least one of: {', '.join(sorted(set(missing)))}"
        return True, ""


# ---------------------------------------------------------------------------
# Query Classification
# ---------------------------------------------------------------------------

def classify_query(query: str) -> str:
    """Classify query into a type for routing."""
    query_lower = query.lower()

    # Explicit type hints
    if query_lower.startswith("doc:") or query_lower.startswith("docs:"):
        return "library_docs"
    if query_lower.startswith("code:"):
        return "code_context"
    if query_lower.startswith("web:"):
        return "general_search"

    # URL patterns -> general search
    if re.search(r'https?://', query):
        return "general_search"

    # Code patterns -> code context
    code_patterns = [r'\bdef\s+\w+', r'\bclass\s+\w+', r'\bfunction\s+\w+',
                     r'\bimport\s+', r'\bfrom\s+\w+\s+import']
    if any(re.search(p, query) for p in code_patterns):
        return "code_context"

    # Repository hint -> code context
    if REPO_HINT_PATTERN.search(query_lower):
        return "code_context"

    # Time-sensitive keywords -> general search
    time_keywords = ["latest", "current", "2024", "2025", "recent", "news", "update"]
    if any(kw in query_lower for kw in time_keywords):
        return "general_search"

    # Library/framework keywords -> library docs
    library_keywords = ["how to use", "api", "documentation", "example", "tutorial",
                        "react", "vue", "angular", "django", "flask", "fastapi",
                        "express", "nextjs", "typescript", "python", "rust", "go"]
    if any(kw in query_lower for kw in library_keywords):
        return "library_docs"

    # Default to library docs
    return "library_docs"


# ---------------------------------------------------------------------------
# Result Models
# ---------------------------------------------------------------------------

@dataclass
class SearchResult:
    """Individual search result."""
    title: str
    content: str
    url: str | None = None
    source: str = ""
    relevance: float = 0.0
    timestamp: datetime | None = None
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        data: dict[str, Any] = {
            "title": self.title,
            "content": self.content[:500] if len(self.content) > 500 else self.content,
            "url": self.url,
            "source": self.source,
            "relevance": self.relevance,
        }
        if "fused_from" in self.metadata:
            data["metadata"] = {"fused_from": self.metadata["fused_from"]}
        return data


def deduplicate_results(results: list[SearchResult]) -> list[SearchResult]:
    """Deduplicate results using semantic embeddings.

    Uses Model2Vec for true semantic similarity instead of string matching.
    Falls back to stdlib SequenceMatcher if embeddings unavailable.
    """
    if not results:
        return []

    # Sort by source priority (higher priority first)
    sorted_results = sorted(
        results,
        key=lambda r: SOURCE_PRIORITY.get(r.source, 0),
        reverse=True
    )

    try:
        from shared.embeddings import deduplicate_by_similarity

        # Deduplicate using semantic embeddings
        deduplicated = deduplicate_by_similarity(
            sorted_results,
            threshold=SIMILARITY_THRESHOLD,
            key=lambda r: f"{r.title} {r.content[:500]}",
        )
        return deduplicated

    except ImportError:
        # Fallback: use stdlib SequenceMatcher for basic string-based deduplication
        from difflib import SequenceMatcher

        deduplicated = []
        for result in sorted_results:
            is_duplicate = False
            result_text = f"{result.title} {result.content[:500]}"
            for kept in deduplicated:
                kept_text = f"{kept.title} {kept.content[:500]}"
                ratio = SequenceMatcher(None, result_text, kept_text).ratio()
                if ratio > SIMILARITY_THRESHOLD:
                    is_duplicate = True
                    break
            if not is_duplicate:
                deduplicated.append(result)
        return deduplicated


def rank_results_by_query(results: list[SearchResult], query: str) -> list[SearchResult]:
    """Rank results by semantic relevance to query.

    Uses Model2Vec embeddings for true semantic ranking.
    Falls back to source priority if embeddings unavailable.
    """
    if not results:
        return []

    try:
        from shared.embeddings import rank_by_relevance

        ranked = rank_by_relevance(
            results,
            query,
            key=lambda r: f"{r.title} {r.content[:500]}",
        )
        # Update relevance scores and return in ranked order
        ranked_results = []
        for scored in ranked:
            result = scored.item
            result.relevance = scored.score
            ranked_results.append(result)
        return ranked_results

    except ImportError:
        # Fallback: sort by existing relevance then source priority
        return sorted(
            results,
            key=lambda r: (r.relevance, SOURCE_PRIORITY.get(r.source, 0)),
            reverse=True
        )


def compress_for_context(results: list[SearchResult], query: str, max_results: int = 5) -> list[SearchResult]:
    """Compress results to most relevant items for LLM context.

    Deduplicates, ranks by semantic relevance, and truncates.
    """
    if not results:
        return []

    # Deduplicate first
    unique = deduplicate_results(results)

    # Rank by relevance to query
    ranked = rank_results_by_query(unique, query)

    # Return top N
    return ranked[:max_results]


def extract_repo_hint(query: str) -> tuple[str | None, str]:
    """Extract repo hint (repo:owner/name) and return cleaned query."""
    match = REPO_HINT_PATTERN.search(query)
    if not match:
        return None, query

    repo = match.group(1)
    cleaned = (query[:match.start()] + query[match.end():]).strip()
    return repo, cleaned or query


def is_optional_source(source: str) -> bool:
    return source in OPTIONAL_SOURCES


class DegradationTracker:
    """Collect degraded source metadata."""

    def __init__(self) -> None:
        self.missing: list[dict[str, Any]] = []
        self.errors: list[dict[str, Any]] = []

    def add_missing(self, source: str, reason: str, optional: bool) -> None:
        self.missing.append(
            {"source": source, "reason": reason, "optional": optional}
        )

    def add_error(self, source: str, message: str, optional: bool) -> None:
        self.errors.append(
            {"source": source, "message": message, "optional": optional}
        )

    def summary(self) -> dict[str, Any]:
        return {"missing": self.missing, "errors": self.errors}

    @property
    def is_degraded(self) -> bool:
        return bool(self.missing or self.errors)


async def run_source_task(source: str, coro: Awaitable[list[SearchResult]]) -> tuple[str, list[SearchResult] | None, Exception | None, float]:
    """Wrap a source coroutine to capture exceptions and latency.

    Returns (source, data, error, latency_ms).
    """
    import time as _time
    start = _time.monotonic()
    try:
        data = await coro
        elapsed_ms = (_time.monotonic() - start) * 1000
        return source, data, None, elapsed_ms
    except Exception as exc:
        elapsed_ms = (_time.monotonic() - start) * 1000
        return source, None, exc, elapsed_ms


# ---------------------------------------------------------------------------
# Source Integrations (Native Python Clients)
# ---------------------------------------------------------------------------

async def query_context7(query: str, creds: Credentials) -> list[SearchResult]:
    """Query Context7 for library documentation using native client."""
    results: list[SearchResult] = []

    # Check cache
    cached = get_cached(query, "context7", query_type="library_docs")
    if cached:
        return [SearchResult(**r) for r in cached]

    client = Context7Client(api_key=creds.context7_key)
    search_result = await client.search_library(query)

    if search_result.is_err():
        raise RuntimeError(f"Context7 search failed: {search_result.error.message}")

    matches = search_result.value.results[:3]
    # Fetch actual documentation snippets for the top matched library
    if matches:
        top = matches[0]
        try:
            docs_result = await client.get_docs(top.id, topic=query, limit=3)
            if docs_result.is_ok():
                doc_val = docs_result.value
                if hasattr(doc_val, "snippets") and doc_val.snippets:
                    for snip in doc_val.snippets[:3]:
                        title = getattr(snip, "code_title", None) or getattr(snip, "breadcrumb", None) or top.title or query
                        desc = getattr(snip, "code_description", None) or getattr(snip, "content", None) or ""
                        code_blocks = getattr(snip, "code_list", [])
                        code_preview = "\n".join(
                            f"```{cb.language}\n{cb.code}\n```" for cb in code_blocks[:2]
                        )
                        body = "\n\n".join(part for part in (desc, code_preview) if part)
                        if body:
                            results.append(SearchResult(
                                title=f"{top.title}: {title}",
                                content=body,
                                url=f"https://context7.com{top.id}",
                                source="context7",
                                relevance=0.95,
                                metadata={"library_id": top.id, "type": "docs_snippet"},
                            ))
                elif hasattr(doc_val, "content") and doc_val.content:
                    results.append(SearchResult(
                        title=f"{top.title} documentation",
                        content=doc_val.content,
                        url=f"https://context7.com{top.id}",
                        source="context7",
                        relevance=0.95,
                        metadata={"library_id": top.id, "type": "docs_text"},
                    ))
        except Exception:
            logger.debug("Context7 get_docs failed for %s; falling back to library summaries", top.id, exc_info=True)

    # Include library catalog entries (or fallback if get_docs returned nothing)
    if not results:
        for match in matches:
            results.append(SearchResult(
                title=match.title or query,
                content=match.description or "",
                url=f"https://context7.com{match.id}",
                source="context7",
                relevance=0.9 if match.benchmark_score and match.benchmark_score > 70 else 0.7,
                metadata={
                    "library_id": match.id,
                    "snippets": match.total_snippets,
                    "trust_score": match.trust_score,
                },
            ))

    if results:
        set_cache(query, "context7", [r.to_dict() for r in results], query_type="library_docs")
    return results


async def query_exa(query: str, creds: Credentials) -> list[SearchResult]:
    """Query Exa for web and code search using native client."""
    results: list[SearchResult] = []

    if not creds.exa_key:
        return results

    cached = get_cached(query, "exa")
    if cached:
        return [SearchResult(**r) for r in cached]

    client = ExaClient(api_key=creds.exa_key)
    search_result = await client.web_search(query, WebSearchOptions(num_results=5))

    if search_result.is_err():
        raise RuntimeError(f"Exa search failed: {search_result.error.message}")

    context = search_result.value.context
    if context:
        results.append(SearchResult(
            title=f"Exa: {query[:50]}",
            content=context,
            source="exa",
            relevance=0.8,
        ))
        for item in search_result.value.response.results[:3]:
            if item.text:
                results.append(SearchResult(
                    title=item.title or "Exa Result",
                    content=item.text[:500],
                    url=item.url,
                    source="exa",
                    relevance=item.score or 0.7,
                ))

    if results:
        set_cache(query, "exa", [r.to_dict() for r in results])
    return results


async def query_exa_code(query: str, creds: Credentials) -> list[SearchResult]:
    """Query Exa for code-specific search."""
    results: list[SearchResult] = []

    if not creds.exa_key:
        return results

    cached = get_cached(query, "exa_code", query_type="code_context")
    if cached:
        return [SearchResult(**r) for r in cached]

    client = ExaClient(api_key=creds.exa_key)
    search_result = await client.code_search(query, CodeSearchOptions(tokens=5000))

    if search_result.is_err():
        raise RuntimeError(f"Exa code search failed: {search_result.error.message}")

    content = search_result.value.content
    if content:
        results.append(SearchResult(
            title=f"Exa Code: {query[:50]}",
            content=content[:2000],
            source="exa",
            relevance=0.85,
            metadata={"type": "code"},
        ))

    if results:
        set_cache(query, "exa_code", [r.to_dict() for r in results], query_type="code_context")
    return results


async def query_perplexity(query: str, creds: Credentials) -> list[SearchResult]:
    """Query Perplexity for AI-powered search using native client."""
    results: list[SearchResult] = []

    if not creds.perplexity_key:
        return results

    cached = get_cached(query, "perplexity", query_type="general_search")
    if cached:
        return [SearchResult(**r) for r in cached]

    client = PerplexityClient(api_key=creds.perplexity_key)
    ask_result = await client.ask(query)

    if ask_result.is_err():
        raise RuntimeError(f"Perplexity search failed: {ask_result.error.message}")

    content = ask_result.value
    if content:
        results.append(SearchResult(
            title=f"Perplexity: {query[:50]}",
            content=content,
            source="perplexity",
            relevance=0.85,
        ))

    if results:
        set_cache(query, "perplexity", [r.to_dict() for r in results], query_type="general_search")
    return results


async def query_kagi(query: str, creds: Credentials) -> list[SearchResult]:
    """Query Kagi using FastGPT (AI answer) with search fallback."""
    results: list[SearchResult] = []

    if not creds.kagi_key:
        return results

    cached = get_cached(query, "kagi", query_type="general_search")
    if cached:
        return [SearchResult(**r) for r in cached]

    client = KagiClient(api_key=creds.kagi_key)

    # Try FastGPT first — available without Search API beta
    fastgpt_result = await client.fastgpt(query)
    if fastgpt_result.is_ok() and fastgpt_result.value.output:
        results.append(SearchResult(
            title=f"Kagi: {query[:50]}",
            content=fastgpt_result.value.output,
            source="kagi",
            relevance=0.85,
        ))
        for ref in fastgpt_result.value.references[:3]:
            if ref.url:
                results.append(SearchResult(
                    title=ref.title,
                    content=ref.snippet,
                    url=ref.url,
                    source="kagi",
                    relevance=0.7,
                ))
    else:
        # Fallback to search API (requires beta access)
        search_result = await client.search(query, limit=5)
        if search_result.is_err():
            err_msg = fastgpt_result.error.message if fastgpt_result.is_err() else search_result.error.message
            raise RuntimeError(f"Kagi search failed: {err_msg}")
        for item in search_result.value.results[:5]:
            results.append(SearchResult(
                title=item.title,
                content=item.snippet,
                url=item.url,
                source="kagi",
                relevance=0.75,
            ))

    if results:
        set_cache(query, "kagi", [r.to_dict() for r in results], query_type="general_search")
    return results


async def query_searxng(query: str, creds: Credentials) -> list[SearchResult]:
    """Query self-hosted SearXNG instance using native client."""
    results: list[SearchResult] = []

    if not creds.searxng_url:
        return results

    cached = get_cached(query, "searxng", query_type="general_search")
    if cached:
        return [SearchResult(**r) for r in cached]

    from searxng import search_async as searxng_search_async

    search_result = await searxng_search_async(
        query, limit=5, base_url=creds.searxng_url, timeout=QUERY_TIMEOUT
    )
    if search_result.is_err():
        raise RuntimeError(f"SearXNG search failed: {search_result.error.message}")

    for item in search_result.value.results[:5]:
        results.append(SearchResult(
            title=item.title or "SearXNG Result",
            content=item.content or "",
            url=item.url,
            source="searxng",
            relevance=0.75,
        ))

    if results:
        set_cache(query, "searxng", [r.to_dict() for r in results], query_type="general_search")
    return results

def _has_indexed_local_corpus() -> bool:
    """Return True when at least one local root is indexed in StateStore."""
    try:
        from shared.state_store import StateStore

        list_roots = getattr(StateStore.get_instance(), "list_local_roots", None)
        return bool(list_roots and list_roots())
    except Exception:
        return False



def query_local_corpus(
    query: str,
    limit: int = 10,
    root: str | None = None,
) -> list[SearchResult]:
    """Search the locally indexed corpus with SQLite FTS5 (fully offline)."""
    from shared.state_store import StateStore

    store = StateStore.get_instance()
    hits = store.search_local_documents(query, limit=limit, root=root)

    results: list[SearchResult] = []
    for hit in hits:
        results.append(SearchResult(
            title=hit.get("title") or hit.get("path", ""),
            content=hit.get("snippet") or "",
            url=hit.get("path"),
            source="local_corpus",
            relevance=abs(float(hit.get("bm25_score", 0.0))),
            metadata={
                "path": hit.get("path"),
                "root": hit.get("root"),
                "kind": hit.get("kind"),
                "indexed_at": hit.get("indexed_at"),
            },
        ))
    return results


def _resolve_local_corpus_roots(repo_hint: str) -> list[str]:
    """Resolve an ``owner/name`` or ``name`` repo hint (optional ``repo:`` prefix) to indexed roots."""
    from shared.state_store import StateStore

    cleaned = repo_hint.strip()
    if cleaned.lower().startswith("repo:"):
        cleaned = cleaned[5:].strip()
    hint_parts = tuple(p.lower() for p in Path(cleaned.strip("/")).parts if p)
    if not hint_parts:
        return []
    matched: list[str] = []
    for entry in StateStore.get_instance().list_local_roots():
        root = str(entry.get("root") or "")
        root_parts = tuple(p.lower() for p in Path(root).parts if p)
        if len(root_parts) >= len(hint_parts) and root_parts[-len(hint_parts):] == hint_parts:
            matched.append(root)
    return matched


def _query_local_corpus_scoped(
    query: str,
    limit: int,
    repo_hint: str | None = None,
) -> list[SearchResult]:
    """Search local_corpus (off the event loop), scoped strictly to ``repo_hint`` when provided.

    Returns ``[]`` rather than raising when ``repo_hint`` is unindexed or
    ambiguous across multiple owners (so caller typos never trip the shared
    ``local_corpus`` circuit breaker or leak another owner's files).
    """
    if not repo_hint:
        return query_local_corpus(query, limit=limit)
    matched_roots = _resolve_local_corpus_roots(repo_hint)
    if not matched_roots:
        return []
    # Reject ambiguous single-component repo:name hints that match multiple owners
    if "/" not in repo_hint.removeprefix("repo:") and len(matched_roots) > 1:
        return []
    combined: list[SearchResult] = []
    for root in matched_roots:
        combined.extend(query_local_corpus(query, limit=limit, root=root))
    combined.sort(key=lambda r: r.relevance, reverse=True)
    return combined[:limit]

# ---------------------------------------------------------------------------
# Main Query Orchestration
# ---------------------------------------------------------------------------

async def execute_search(
    query: str,
    sources: list[str] | None = None,
    limit: int = 5,
    *,
    expand: bool = True,
    verbose: bool = False,
    dry_run: bool = False,
) -> dict:
    """Execute search across multiple sources with parallel queries.

    Pipeline (SPEC section 3.9):
    1. Semantic cache check (Phase 4)
    2. Query preprocessing + classification
    3. Source routing with health filtering (Phase 3)
    4. Parallel dispatch with timeout
    5. Record health + profiler metrics (Phase 3 + 5)
    6. RRF fusion or fallback compression
    7. Cache store (Phase 4)
    8. Response with diagnostics
    """
    creds = Credentials.load()
    feature_flags = FeatureFlags()
    degradation = DegradationTracker()
    verbose_data: dict[str, Any] = {} if verbose else {}

    # --- Step 1: Query preprocessing & classification (Phase 1) ---
    pipeline = _get_query_pipeline()
    processed = pipeline.process(query) if pipeline else None
    if processed is not None:
        query_type = processed.query_type
        repo_hint = processed.repo_hint
        effective_query = processed.text_for_embedding or processed.cleaned_query or query
        keyword_query = (
            processed.expanded.expanded_text
            if (expand and processed.expanded.was_expanded)
            else effective_query
        )
    else:
        query_type = classify_query(query)
        repo_hint, cleaned_query = extract_repo_hint(query)
        effective_query = cleaned_query or query
        keyword_query = effective_query

    if verbose:
        qa: dict[str, Any] = {
            "original": query,
            "effective": effective_query,
            "query_type": query_type,
            "repo_hint": repo_hint,
        }
        if processed is not None:
            qa["corrections"] = [
                f"{c.original} → {c.corrected}" for c in processed.corrections
            ]
            qa["expansions"] = [
                g for g in processed.expanded.term_groups if len(g) > 1
            ]
            if processed.suggestions:
                qa["suggestions"] = processed.suggestions
        verbose_data["query_analysis"] = qa

    # --- Step 2: Semantic cache check (Phase 4) ---
    cache = _get_semantic_cache()
    cache_query_type = f"{query_type}:repo:{repo_hint.lower()}" if repo_hint else query_type
    if cache and not dry_run:
        cached_results = cache.check(effective_query, cache_query_type)
        if cached_results is not None:
            resp = {
                "status": "success",
                "query_type": query_type,
                "results": cached_results,
                "sources_used": [],
                "cached": True,
                "degraded": False,
                "degradation": degradation.summary(),
            }
            if verbose:
                verbose_data["cache_status"] = "hit"
                resp["verbose"] = verbose_data
            return resp

    if verbose:
        verbose_data["cache_status"] = "miss" if cache else "unavailable"

    # --- Step 3: Source routing ---
    requested_sources: list[str] | None = None
    if sources:
        normalized = [s.strip().lower() for s in sources if s.strip()]
        unknown = [s for s in normalized if s not in KNOWN_SOURCES]
        if unknown:
            return {
                "status": "error",
                "code": ErrorCode.CONFIG_ERROR.value,
                "message": f"Unknown sources: {', '.join(sorted(set(unknown)))}",
                "degraded": False,
                "degradation": degradation.summary(),
            }
        requested_sources = normalized

    routed_sources = requested_sources or SOURCE_ROUTING.get(query_type, ["exa", "perplexity"])
    target_sources: list[str] = []

    for source in routed_sources:
        is_available, reason = creds.is_source_available(source, feature_flags)
        if is_available:
            target_sources.append(source)
        else:
            degradation.add_missing(source, reason or "unavailable", is_optional_source(source))

    # Offline fallback: if no hosted source on this route is available and the
    # caller did not pin explicit sources, consult the indexed local corpus so
    # general and library_docs queries still work with zero API keys without
    # blending local files into keyed web searches.
    if not target_sources and not requested_sources and _has_indexed_local_corpus():
        target_sources.append("local_corpus")

    # --- Phase 3: Filter by circuit breaker health ---
    registry = _get_health_registry()
    if registry:
        healthy_sources: list[str] = []
        for source in target_sources:
            if registry.is_available(source):
                healthy_sources.append(source)
            else:
                degradation.add_missing(source, "circuit_open", is_optional_source(source))

        # Cross-type fallback if all primaries are circuit-broken
        if not healthy_sources and target_sources:
            fallbacks = registry.get_fallback_sources(query_type, target_sources)
            for fb in fallbacks:
                fb_available, fb_reason = creds.is_source_available(fb, feature_flags)
                if fb_available:
                    healthy_sources.append(fb)
            if verbose and fallbacks:
                verbose_data["fallback_sources"] = fallbacks

        target_sources = healthy_sources

    if verbose:
        verbose_data["source_routing"] = {
            "routed": routed_sources,
            "target": target_sources,
            "health": registry.get_all_statuses() if registry else {},
        }

    # --- Dry-run: return analysis without executing queries ---
    # Runs before any credential gate so it works fully offline.
    if dry_run:
        resp = {
            "status": "dry_run",
            "query_type": query_type,
            "effective_query": effective_query,
            "target_sources": target_sources,
            "repo_hint": repo_hint,
            "degraded": degradation.is_degraded,
            "degradation": degradation.summary(),
        }
        if verbose:
            resp["verbose"] = verbose_data
        return resp

    # --- Credential validation (skipped for purely local corpora) ---
    if "local_corpus" not in target_sources and sources != ["local_corpus"]:
        valid, msg = creds.validate()
        if not valid:
            return {
                "status": "error",
                "code": ErrorCode.CONFIG_ERROR.value,
                "message": msg,
                "degraded": True,
                "degradation": degradation.summary(),
            }

    if not target_sources:
        return {
            "status": "error",
            "code": ErrorCode.BACKEND_UNAVAILABLE.value,
            "message": "No search sources available",
            "degraded": degradation.is_degraded,
            "degradation": degradation.summary(),
        }

    # --- Step 4: Get weights (Phase 5: adaptive or static) ---
    profiler = _get_source_profiler()
    source_weights: dict[str, float] | None = None
    if profiler:
        source_weights = profiler.get_adjusted_weights(query_type)
        if verbose:
            verbose_data["profiler"] = profiler.get_profile(query_type)

    # --- Step 5: Parallel dispatch ---
    tasks: list[asyncio.Task] = []
    for source in target_sources:
        if source == "context7":
            coro = query_context7(effective_query, creds)
        elif source == "exa":
            if query_type == "code_context":
                coro = query_exa_code(effective_query, creds)
            else:
                coro = query_exa(keyword_query, creds)
        elif source == "perplexity":
            coro = query_perplexity(effective_query, creds)
        elif source == "kagi":
            coro = query_kagi(keyword_query, creds)
        elif source == "searxng":
            coro = query_searxng(keyword_query, creds)
        elif source == "local_corpus":
            coro = asyncio.to_thread(
                _query_local_corpus_scoped, effective_query, limit * 2, repo_hint
            )
        else:
            continue
        task = asyncio.create_task(run_source_task(source, coro))
        setattr(task, "source_name", source)
        tasks.append(task)

    done_results: list[tuple[str, list[SearchResult] | None, Exception | None, float]] = []
    if tasks:
        done, pending = await asyncio.wait(tasks, timeout=TOTAL_TIMEOUT)
        for task in done:
            done_results.append(task.result())
        for task in pending:
            source_name = getattr(task, "source_name", None)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            if source_name:
                degradation.add_error(
                    source_name,
                    f"Timed out after {TOTAL_TIMEOUT}s",
                    is_optional_source(source_name),
                )
                # Record timeout in health and profiler
                if registry:
                    registry.record_failure(source_name)
                if profiler:
                    profiler.record(
                        source_name, query_type,
                        timeout=True, latency_ms=TOTAL_TIMEOUT * 1000,
                    )

    # --- Step 6: Collect results + record health/profiler ---
    results: list[SearchResult] = []
    sources_used: list[str] = []
    per_source_results: dict[str, list[SearchResult]] = {}

    for source_name, data, error, latency_ms in done_results:
        if error:
            degradation.add_error(
                source_name,
                str(error),
                is_optional_source(source_name),
            )
            if registry:
                registry.record_failure(source_name)
            if profiler:
                profiler.record(
                    source_name, query_type,
                    result_count=0, latency_ms=latency_ms, empty=True,
                )
            continue
        if data:
            results.extend(data)
            sources_used.append(source_name)
            per_source_results[source_name] = data
            if registry:
                registry.record_success(source_name, latency_ms)
            if profiler:
                profiler.record(
                    source_name, query_type,
                    result_count=len(data), latency_ms=latency_ms,
                )
        else:
            # Empty results — record as empty, not as success
            if profiler:
                profiler.record(
                    source_name, query_type,
                    result_count=0, latency_ms=latency_ms, empty=True,
                )

    if not results:
        return {
            "status": "error",
            "code": ErrorCode.NOT_FOUND.value,
            "message": "No results found",
            "degraded": degradation.is_degraded,
            "degradation": degradation.summary(),
        }

    # --- Step 7: Fuse results via RRF (Phase 2) with graceful fallback ---
    used_rrf = False
    if _HAS_FUSION and per_source_results:
        try:
            weights = dict(source_weights) if source_weights else dict(get_source_weights(query_type))
            # Ensure every responding source has a positive weight (e.g., fallback sources)
            for s in per_source_results:
                if weights.get(s, 0.0) <= 0.0:
                    weights[s] = 0.25

            def _dedup_key(r: SearchResult) -> str:
                if r.url:
                    raw = r.url.rstrip("/")
                    if "://" in raw:
                        parsed = urllib.parse.urlsplit(raw)
                        return urllib.parse.urlunsplit((
                            parsed.scheme.lower(),
                            parsed.netloc.lower(),
                            parsed.path,
                            parsed.query,
                            "",
                        ))
                    return raw
                return f"{r.source}:{r.title.strip().lower()}"
            engine = RRFEngine(RRFConfig(k=60, normalize_scores=True, max_results=limit))
            fused = engine.fuse_sources(
                source_results=per_source_results,
                source_weights=weights,
                key_fn=_dedup_key,
                score_fn=lambda r: r.relevance,
            )
            if fused:
                fused_results: list[SearchResult] = []
                for rank_idx, fr in enumerate(fused):
                    item = fr.item
                    item.relevance = round(fr.score, 4)
                    item.metadata = {**item.metadata, "fused_from": fr.sources}
                    fused_results.append(item)
                results = fused_results
                used_rrf = True
                if verbose:
                    verbose_data["fusion"] = {
                        "method": "rrf",
                        "weights": weights,
                        "per_source_results": {s: len(r) for s, r in per_source_results.items()},
                    }
        except Exception:
            logger.debug("RRF fusion failed, falling back to priority compression", exc_info=True)

    if not used_rrf:
        results = compress_for_context(results, effective_query, max_results=limit)
        if verbose:
            verbose_data["fusion"] = {"method": "fallback_compression"}

    # --- Step 8: Store in semantic cache (Phase 4) ---
    result_dicts = [r.to_dict() for r in results]
    if cache:
        cache.store(effective_query, cache_query_type, result_dicts, sources_used)
    resp = {
        "status": "success",
        "query_type": query_type,
        "results": result_dicts,
        "sources_used": list(dict.fromkeys(sources_used)),
        "degraded": degradation.is_degraded,
        "degradation": degradation.summary(),
    }

    if verbose:
        verbose_data["result_count"] = len(result_dicts)
        verbose_data["sources_result_counts"] = {
            s: len(r) for s, r in per_source_results.items()
        }
        if cache:
            verbose_data["cache_stats"] = cache.get_stats()
        resp["verbose"] = verbose_data

    return resp


async def execute_lookup(topic: str, version: str | None = None) -> dict:
    """Look up documentation for a specific topic."""
    creds = Credentials.load()

    query = f"doc: {topic}"
    if version:
        query += f" version {version}"

    # Query Context7 first (best for library docs)
    results = await query_context7(topic, creds)

    if not results:
        # Fallback to Exa
        results = await query_exa(query, creds)

    if not results:
        return {
            "status": "error",
            "code": ErrorCode.NOT_FOUND.value,
            "message": f"No documentation found for: {topic}"
        }

    result = results[0]
    return {
        "status": "success",
        "topic": topic,
        "version": result.metadata.get("version") or version or "latest",
        "content": result.content,
        "url": result.url,
        "source": result.source
    }


async def execute_code(repo_path: str, query: str, depth: str = "shallow") -> dict:
    """Analyze a code repository from the local corpus."""
    local_path = Path(repo_path).expanduser()
    if not local_path.exists():
        return {
            "status": "error",
            "code": ErrorCode.NOT_FOUND.value,
            "message": (
                f"Local path not found: {repo_path}. Clone locally and run "
                "'encyclopedia.py index <path>'"
            ),
        }

    root = str(local_path.resolve())
    index_local_directory(local_path)
    results = query_local_corpus(query, limit=20, root=root)

    if not results:
        return {
            "status": "error",
            "code": ErrorCode.NOT_FOUND.value,
            "message": f"Could not analyze repository: {repo_path}",
        }

    analysis_parts = [f"## {r.title}\n\n{r.content}" for r in results]
    return {
        "status": "success",
        "repository": root,
        "depth": depth,
        "analysis": "\n\n---\n\n".join(analysis_parts),
        "metadata": results[0].metadata if results else {}
    }


# ---------------------------------------------------------------------------
# CLI Command Handlers
# ---------------------------------------------------------------------------

def handle_search(
    query: str,
    sources: str | None,
    limit: int,
    *,
    expand: bool = True,
    verbose: bool = False,
    dry_run: bool = False,
) -> None:
    """Handle the search command."""
    sanitized = sanitize_input(query)
    if not sanitized:
        output_error(ErrorCode.CONFIG_ERROR, "Query cannot be empty")

    source_list = sources.split(",") if sources else None
    source_list = [s.strip().lower() for s in source_list] if source_list else None
    result = asyncio.run(execute_search(
        sanitized, source_list, limit,
        expand=expand,
        verbose=verbose, dry_run=dry_run,
    ))
    output_json(result, result.get("code", 0))


def handle_lookup(topic: str, version: str | None) -> None:
    """Handle the lookup command."""
    sanitized = sanitize_input(topic)
    if not sanitized:
        output_error(ErrorCode.CONFIG_ERROR, "Topic cannot be empty")

    result = asyncio.run(execute_lookup(sanitized, version))
    output_json(result, result.get("code", 0))


def handle_code(repo_path: str, query: str, depth: str) -> None:
    """Handle the code command."""
    sanitized_repo = sanitize_input(repo_path)
    sanitized_query = sanitize_input(query)

    if not sanitized_repo:
        output_error(ErrorCode.CONFIG_ERROR, "Repository path cannot be empty")

    result = asyncio.run(execute_code(sanitized_repo, sanitized_query, depth))
    output_json(result, result.get("code", 0))


def index_local_directory(path: Path, *, force: bool = False) -> dict[str, Any]:
    """Index a local directory into the SQLite FTS5 local corpus.

    Pure stdlib: walks the tree, reads text files, and stores them through
    ``StateStore.upsert_local_document``. No network, no external packages.
    """
    import ast
    import hashlib

    from shared.state_store import StateStore

    root = str(path.resolve())
    store = StateStore.get_instance()
    if force:
        store.delete_local_root(root)

    extensions = {
        ".py", ".md", ".ts", ".tsx", ".js", ".rs", ".go",
        ".json", ".toml", ".yaml", ".yml",
    }
    skip_dirs = {
        ".git", "node_modules", "__pycache__", ".venv", "venv",
        "target", "dist", ".ruff_cache", ".pytest_cache",
    }
    max_bytes = 256 * 1024

    indexed = 0
    skipped = 0
    seen_paths: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(path):
        dirnames[:] = [d for d in dirnames if d not in skip_dirs]
        for filename in filenames:
            file_path = (Path(dirpath) / filename).resolve()
            if file_path.suffix not in extensions:
                continue
            try:
                if file_path.stat().st_size > max_bytes:
                    skipped += 1
                    continue
                content = file_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                skipped += 1
                continue

            # Prepend top-level symbols so symbol queries rank strongly.
            symbols: list[str] = []
            if file_path.suffix == ".py":
                try:
                    tree = ast.parse(content)
                    symbols = [
                        node.name for node in tree.body
                        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                    ]
                except SyntaxError:
                    pass

            title = file_path.name
            body = content
            if symbols:
                title = f"{file_path.name} ({', '.join(symbols[:20])})"
                body = f"# symbols: {', '.join(symbols)}\n\n{content}"

            abs_path = str(file_path)
            seen_paths.add(abs_path)
            store.upsert_local_document(
                root=root,
                path=abs_path,
                kind=file_path.suffix.lstrip("."),
                title=title,
                content=body,
                sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
            )
            indexed += 1

    pruned = 0 if force else store.prune_local_documents(root, seen_paths)

    return {
        "status": "success",
        "root": root,
        "indexed": indexed,
        "skipped": skipped,
        "pruned": pruned,
        "documents": len(store.list_local_roots()),
    }


def handle_index(path_str: str, dependency: bool, force: bool, *, no_embed: bool = False) -> None:
    """Handle the index command."""
    repo_path = Path(path_str).resolve()
    if not repo_path.exists():
        output_error(ErrorCode.CONFIG_ERROR, f"Path does not exist: {repo_path}")

    output_json(index_local_directory(repo_path, force=force))


def handle_index_list() -> None:
    """Handle the index-list command."""
    from shared.state_store import StateStore

    roots = StateStore.get_instance().list_local_roots()
    output_json({
        "status": "success",
        "repositories": [
            {"name": r["root"], "path": r["root"], "documents": r["documents"],
             "last_indexed_at": r["last_indexed_at"]}
            for r in roots
        ],
    })


def handle_index_delete(path_str: str) -> None:
    """Handle the index-delete command."""
    from shared.state_store import StateStore

    repo_path = Path(path_str).resolve()
    deleted = StateStore.get_instance().delete_local_root(str(repo_path))
    output_json({"status": "success", "path": str(repo_path), "deleted": deleted > 0})


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Encyclopedia Skill - Knowledge retrieval for the Cognitive Construct",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  encyclopedia.py search "React useState best practices"
  encyclopedia.py lookup "fastapi" --version latest
  encyclopedia.py code "github.com/owner/repo" "how does auth work"
  encyclopedia.py index /path/to/repo
  encyclopedia.py index-list
  encyclopedia.py index-delete /path/to/repo
        """
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # SEARCH command
    search_parser = subparsers.add_parser("search", help="Search across knowledge sources")
    search_parser.add_argument("query", help="Search query")
    search_parser.add_argument(
        "--sources",
        help="Comma-separated list of sources (context7,local_corpus,exa,perplexity,kagi,searxng)"
    )
    search_parser.add_argument("--limit", type=int, default=5, help="Maximum results (default: 5)")
    search_parser.add_argument(
        "--no-expand",
        action="store_true",
        default=False,
        help="Disable synonym expansion of the query",
    )
    search_parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Show query analysis, source routing, fusion breakdown, and cache status",
    )
    search_parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Show preprocessing + routing without executing queries",
    )

    # LOOKUP command
    lookup_parser = subparsers.add_parser("lookup", help="Look up documentation for a topic")
    lookup_parser.add_argument("topic", help="Topic to look up (library, API, framework)")
    lookup_parser.add_argument("--version", help="Specific version (default: latest)")

    # CODE command
    code_parser = subparsers.add_parser("code", help="Analyze a code repository")
    code_parser.add_argument("repo_path", help="Local path to a repository or directory")
    code_parser.add_argument("query", help="Question about the repository")
    code_parser.add_argument("--depth", choices=["shallow", "deep"], default="shallow",
                            help="Analysis depth (default: shallow)")

    # INDEX command
    index_parser = subparsers.add_parser("index", help="Index a local directory into the local corpus")
    index_parser.add_argument("path", help="Path to repository or directory")
    index_parser.add_argument("--dependency", action="store_true", help="Mark as dependency code")
    index_parser.add_argument("--force", action="store_true", help="Re-index (deletes existing data first)")
    index_parser.add_argument("--no-embed", action="store_true", default=False, help="Skip embedding computation during indexing")

    # INDEX-LIST command
    subparsers.add_parser("index-list", help="List indexed repositories")

    # INDEX-DELETE command
    index_del_parser = subparsers.add_parser("index-delete", help="Remove an indexed repository")
    index_del_parser.add_argument("path", help="Path of repository to remove")

    args = parser.parse_args()

    # Check configuration only for commands that require external search keys.
    # A local corpus (or a dry run) needs zero keys.
    requested_sources = {
        s.strip().lower() for s in (getattr(args, "sources", None) or "").split(",") if s.strip()
    }
    local_corpus_available = _has_indexed_local_corpus()
    needs_config = (
        (args.command == "search"
         and not args.dry_run
         and "local_corpus" not in requested_sources
         and not local_corpus_available)
        or args.command == "lookup"
    )
    if needs_config:
        try:
            from shared.config_check import require_skill_config
            if args.command == "lookup":
                require_skill_config(
                    "encyclopedia", output_format="json",
                    required_any=("CONTEXT7_API_KEY", "EXA_API_KEY"),
                )
            else:
                require_skill_config(
                    "encyclopedia", output_format="json", capability="search"
                )
        except ImportError:
            pass  # shared module not available, skip check

    # Ensure directories exist
    ensure_dirs()

    # Route to command handler
    if args.command == "search":
        handle_search(
            args.query, args.sources, args.limit,
            expand=not args.no_expand,
            verbose=args.verbose,
            dry_run=args.dry_run,
        )
    elif args.command == "lookup":
        handle_lookup(args.topic, args.version)
    elif args.command == "code":
        handle_code(args.repo_path, args.query, args.depth)
    elif args.command == "index":
        handle_index(args.path, args.dependency, args.force, no_embed=args.no_embed)
    elif args.command == "index-list":
        handle_index_list()
    elif args.command == "index-delete":
        handle_index_delete(args.path)


if __name__ == "__main__":
    main()
