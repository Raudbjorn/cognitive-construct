#!/usr/bin/env python3
"""
Inland Empire - Subconscious memory layer for the Cognitive Construct.

Absorbs observations, surfaces relevant memories, and builds associative
context across sessions.

Commands:
    remember  - Commit something to memory (auto-classifies type)
    consult   - Actively search stored memories
    surface   - Broad associative retrieval ("gut feeling")
    forget    - Selectively remove memories
    stats     - Backend health and memory statistics

Backend mapping (internal, not exposed to user):
    graph    -> memory_libsql (LibSQL/SQLite entities + relations)
    semantic -> openmemory/mem0 (hosted or self-hosted semantic search)
    session  -> JSONL file (append-only session notes)
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any


# Ensure repo root (shared/) and sibling packages are importable
_SCRIPTS_DIR = Path(__file__).resolve().parent
_SKILL_ROOT = _SCRIPTS_DIR.parent
_REPO_ROOT = _SKILL_ROOT.parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


# === Constants ===

VERSION = "2.2.0"
STATE_DIR_ENV = "INLAND_EMPIRE_STATE_DIR"
DEFAULT_STATE_DIR = Path.home() / ".inland-empire"
SESSION_FILE = "session_memory.jsonl"

# Voice layer (Layer 2) — OpenAI-compatible chat completion
VOICE_BASE_URL_ENV = "INLAND_EMPIRE_VOICE_BASE_URL"
VOICE_MODEL_ENV = "INLAND_EMPIRE_VOICE_MODEL"
VOICE_API_KEY_ENV = "INLAND_EMPIRE_VOICE_API_KEY"
VOICE_DEFAULT_BASE_URL = "https://api.openai.com/v1"
VOICE_DEFAULT_MODEL = "gpt-4o-mini"
VOICE_MAX_TOKENS = 150
VOICE_TEMPERATURE = 1.0
VOICE_SYSTEM_PROMPT = (
    "You are Inland Empire, the gut feeling. You speak in fragments, "
    "associations, and half-formed intuitions. You do not explain or "
    "summarize. You connect things that seem unrelated. You feel the "
    "shape of problems before you can name them. Speak as a voice from "
    "the subconscious \u2014 oblique, impressionistic, sometimes wrong, "
    "always pointing at something."
)

# Content classification signals
_CONTEXT_SIGNALS = re.compile(
    r"\b(currently|right now|this session|debugging|investigating|working on|"
    r"todo|in progress|next step|blocked on|waiting for)\b",
    re.IGNORECASE,
)
_PATTERN_SIGNALS = re.compile(
    r"\b(always|usually|tends to|pattern|recurring|every time|often|"
    r"prefers?|habit|keeps? happening|flaky|intermittent|race condition)\b",
    re.IGNORECASE,
)


class MemoryType(str, Enum):
    """Memory type aliases."""

    FACT = "fact"
    PATTERN = "pattern"
    CONTEXT = "context"


class SearchDepth(str, Enum):
    """Search depth options."""

    SHALLOW = "shallow"
    DEEP = "deep"


# === Result Types ===

try:
    from shared.result import Err, Ok, Result
except ImportError:

    @dataclass(frozen=True, slots=True)
    class Ok[T]:  # type: ignore[no-redef]
        """Success case."""

        value: T

        def is_ok(self) -> bool:
            return True

        def is_err(self) -> bool:
            return False

    @dataclass(frozen=True, slots=True)
    class Err[E]:  # type: ignore[no-redef]
        """Error case."""

        error: E

        def is_ok(self) -> bool:
            return False

        def is_err(self) -> bool:
            return True

    Result = Ok[Any] | Err[Any]  # type: ignore[misc]


@dataclass(frozen=True, slots=True)
class MemoryError:
    """Memory operation error."""

    message: str
    code: str | None = None
    backend: str | None = None


# === Content Classification ===


def classify_memory(text: str) -> MemoryType:
    """Infer memory type from content via keyword heuristics."""
    if _CONTEXT_SIGNALS.search(text):
        return MemoryType.CONTEXT
    if _PATTERN_SIGNALS.search(text):
        return MemoryType.PATTERN
    return MemoryType.FACT


def content_hash(text: str) -> str:
    """Deterministic content-addressable hash for entity naming."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


# Common English stopwords to skip when extracting surface keywords
_STOPWORDS = frozenset({
    "the", "and", "for", "are", "but", "not", "you", "all", "can", "had",
    "her", "was", "one", "our", "out", "has", "have", "been", "from",
    "that", "this", "they", "with", "what", "when", "will", "how", "who",
    "which", "their", "about", "into", "than", "them", "then", "some",
    "these", "would", "other", "could", "after", "also",
})

_MAX_SURFACE_KEYWORDS = 10


def _extract_surface_keywords(context: str) -> list[str]:
    """Extract deduplicated keywords from context for surface queries.

    Filters stopwords, deduplicates, and caps at _MAX_SURFACE_KEYWORDS to
    avoid excessive backend queries on long context strings.
    """
    seen: set[str] = set()
    keywords: list[str] = []
    for word in context.split():
        w = word.lower().strip(".,;:!?\"'()[]{}—-")
        if len(w) < 3 or w in _STOPWORDS or w in seen:
            continue
        seen.add(w)
        keywords.append(w)
        if len(keywords) >= _MAX_SURFACE_KEYWORDS:
            break
    return keywords if keywords else [context]


# === Duration Parsing ===

_DURATION_RE = re.compile(r"^(\d+)([dhms])$")


def parse_duration(s: str) -> timedelta | None:
    """Parse a duration string like '7d', '24h', '30m', '60s'."""
    m = _DURATION_RE.match(s.strip())
    if not m:
        return None
    value, unit = int(m.group(1)), m.group(2)
    match unit:
        case "d":
            return timedelta(days=value)
        case "h":
            return timedelta(hours=value)
        case "m":
            return timedelta(minutes=value)
        case "s":
            return timedelta(seconds=value)
    return None


# === Backend Detection ===


@dataclass(frozen=True, slots=True)
class BackendConfig:
    """Configuration for memory backends."""

    libsql_url: str | None = None
    libsql_auth_token: str | None = None
    mem0_api_key: str | None = None
    postgres_url: str | None = None  # Reserved for future self-hosted Mem0 support
    mem0_mode: str | None = None  # "hosted" or None
    session_file: Path | None = None
    state_dir: Path = field(default_factory=Path.cwd)
    inception_api_key: str | None = None


def _load_env_local() -> None:
    """Load environment variables from inland-empire/.env.local and repo root .env.local."""
    if os.environ.get("INLAND_EMPIRE_NO_DOTENV", "").strip().lower() in ("1", "true", "yes"):
        return
    for env_file in (_SKILL_ROOT / ".env.local", _REPO_ROOT / ".env.local"):
            try:
                for raw_line in env_file.read_text(encoding="utf-8").splitlines():
                    line = raw_line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, _, value = line.partition("=")
                    key = key.strip()
                    value = value.strip().strip("\"'")
                    if key and value:
                        os.environ.setdefault(key, value)
            except OSError:
                pass


def detect_backends() -> BackendConfig:
    """Detect available backends from environment (after loading .env.local)."""
    _load_env_local()
    env_state_dir = os.environ.get(STATE_DIR_ENV)
    state_dir = (
        Path(env_state_dir).expanduser().resolve()
        if env_state_dir
        else DEFAULT_STATE_DIR.resolve()
    )

    mem0_api_key = os.environ.get("MEM0_API_KEY")
    postgres_url = os.environ.get("POSTGRES_URL")
    mem0_mode: str | None = None
    if mem0_api_key:
        mem0_mode = "hosted"

    libsql_url = os.environ.get("LIBSQL_URL") or f"file:{state_dir / 'memory-tool.db'}"

    return BackendConfig(
        libsql_url=libsql_url,
        libsql_auth_token=os.environ.get("LIBSQL_AUTH_TOKEN"),
        mem0_api_key=mem0_api_key,
        postgres_url=postgres_url,
        mem0_mode=mem0_mode,
        session_file=state_dir / SESSION_FILE,
        state_dir=state_dir,
        inception_api_key=os.environ.get("INCEPTION_API_KEY"),
    )


# === Memory Entry ===


@dataclass(frozen=True, slots=True)
class MemoryEntry:
    """A normalized memory entry returned from any backend."""

    summary: str
    type: str  # fact, pattern, context
    score: float | None = None
    observed_at: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


# === Backend: Graph (LibSQL) ===


def _import_libsql_module(name: str) -> Any:
    """Import from memory_libsql, falling back to local path."""
    try:
        mod = __import__("memory_libsql", fromlist=[name])
        return getattr(mod, name)
    except ImportError:
        sys.path.insert(0, str(Path(__file__).parent))
        mod = __import__("memory_libsql", fromlist=[name])
        return getattr(mod, name)


class GraphBackend:
    """Structured graph storage for facts and pattern fallback."""

    def __init__(self, config: BackendConfig) -> None:
        self.config = config
        self._client: Any = None

    async def initialize(self) -> Result:
        """Initialize the LibSQL client."""
        try:
            MemoryClient = _import_libsql_module("MemoryClient")
            self._client = MemoryClient(
                url=self.config.libsql_url,
                auth_token=self.config.libsql_auth_token,
            )
            result = await self._client.initialize()
            if result.is_err():
                self._client = None
                return Err(MemoryError(result.error.message, "INIT_FAILED", "graph"))
            return Ok(None)
        except ImportError as e:
            self._client = None
            return Err(MemoryError(f"memory_libsql missing: {e}", "IMPORT_ERROR", "graph"))
        except Exception as e:
            self._client = None
            return Err(MemoryError(str(e), "INIT_FAILED", "graph"))

    async def store(
        self,
        text: str,
        entity_type: str = "fact",
        relates_to: str | None = None,
    ) -> Result:
        """Store text as an entity observation and link related graph nodes."""
        if not self._client:
            return Err(MemoryError("Not initialized", "NOT_INITIALIZED", "graph"))

        try:
            Entity = _import_libsql_module("Entity")
            Relation = _import_libsql_module("Relation")
            name = f"{entity_type}_{content_hash(text)}"
            entity = Entity(name=name, entity_type=entity_type, observations=[text])
            result = await self._client.create_entities([entity])
            if result.is_err():
                return Err(MemoryError(result.error.message, result.error.code, "graph"))

            linked: list[str] = []
            # Explicit relation if requested
            if relates_to and relates_to != name:
                rel_res = await self._client.create_relations(
                    [Relation(source=name, target=relates_to, relation_type="relates_to")]
                )
                if rel_res.is_ok():
                    linked.append(relates_to)
            else:
                # Auto-associate with up to 2 existing entities sharing salient keywords
                keywords = _extract_surface_keywords(text)[:3]
                candidate_targets: set[str] = set()
                for kw in keywords:
                    sr = await self._client.search_nodes(kw, limit=3)
                    if sr.is_ok():
                        for existing in sr.value.entities:
                            if existing.name != name:
                                candidate_targets.add(existing.name)
                if candidate_targets:
                    rels = [
                        Relation(source=name, target=target, relation_type="associated_with")
                        for target in list(candidate_targets)[:2]
                    ]
                    rel_res = await self._client.create_relations(rels)
                    if rel_res.is_ok():
                        linked.extend(r.target for r in rels)

            return Ok({"stored": True, "entity_name": name, "linked": linked})
        except Exception as e:
            return Err(MemoryError(str(e), "STORE_FAILED", "graph"))

    async def recent(self, limit: int = 25) -> Result:
        """Fetch recent graph entities for broad semantic association."""
        if not self._client:
            return Err(MemoryError("Not initialized", "NOT_INITIALIZED", "graph"))

        try:
            result = await self._client.get_recent_entities(limit=limit)
            if result.is_err():
                return Err(MemoryError(result.error.message, result.error.code, "graph"))

            entries: list[MemoryEntry] = []
            for entity in result.value:
                for obs in entity.observations:
                    entries.append(
                        MemoryEntry(
                            summary=obs,
                            type=entity.entity_type,
                            metadata={"entity_name": entity.name},
                        )
                    )
            return Ok(entries)
        except Exception as e:
            return Err(MemoryError(str(e), "SEARCH_FAILED", "graph"))

    async def search(
        self, query: str, limit: int = 10, entity_type: str | None = None
    ) -> Result:
        """Search graph entities, optionally filtered by entity_type."""
        if not self._client:
            return Err(MemoryError("Not initialized", "NOT_INITIALIZED", "graph"))

        try:
            result = await self._client.search_nodes(query, limit=limit)
            if result.is_err():
                return Err(MemoryError(result.error.message, result.error.code, "graph"))

            entries = []
            for entity in result.value.entities:
                if entity_type and entity.entity_type != entity_type:
                    continue
                for obs in entity.observations:
                    entries.append(
                        MemoryEntry(
                            summary=obs,
                            type=entity.entity_type,
                            metadata={"entity_name": entity.name},
                        )
                    )
            return Ok(entries)
        except Exception as e:
            return Err(MemoryError(str(e), "SEARCH_FAILED", "graph"))

    async def delete_matching(
        self, query: str, entity_type: str | None = None
    ) -> Result:
        """Delete entities matching query. Returns count deleted.

        Paginates in batches of 50 to handle large result sets, with a safety
        cap of 50 iterations to prevent runaway loops.
        """
        if not self._client:
            return Err(MemoryError("Not initialized", "NOT_INITIALIZED", "graph"))

        try:
            batch_limit = 50
            deleted = 0
            failed = 0

            for _ in range(50):  # Safety cap
                result = await self._client.search_nodes(query, limit=batch_limit, strict=True)
                if result.is_err():
                    return Err(MemoryError(result.error.message, result.error.code, "graph"))

                entities = list(result.value.entities)
                if not entities:
                    break

                batch_deleted = 0
                for entity in entities:
                    if entity_type and entity.entity_type != entity_type:
                        continue
                    del_result = await self._client.delete_entity(entity.name)
                    if del_result.is_ok():
                        deleted += 1
                        batch_deleted += 1
                    else:
                        failed += 1

                if batch_deleted == 0:
                    break  # All filtered by entity_type, avoid infinite loop

                if len(entities) < batch_limit:
                    break  # No more results

            if failed:
                return Err(MemoryError(
                    f"{failed} delete(s) failed after {deleted} success(es)",
                    "PARTIAL_DELETE_FAILED", "graph",
                ))
            return Ok(deleted)
        except Exception as e:
            return Err(MemoryError(str(e), "DELETE_FAILED", "graph"))

    async def close(self) -> None:
        """Close the database connection."""
        if self._client:
            await self._client.close()


# === Backend: Semantic (Mem0) ===


class SemanticBackend:
    """Semantic memory via Mem0 API."""

    def __init__(self, config: BackendConfig) -> None:
        self.config = config
        self._client: Any = None

    async def initialize(self) -> Result:
        """Initialize the Mem0 client."""
        if not self.config.mem0_mode:
            return Err(MemoryError("Not configured", "NOT_CONFIGURED", "semantic"))
        if not self.config.mem0_api_key:
            return Err(MemoryError(
                "MEM0_API_KEY required for semantic backend",
                "MISSING_API_KEY", "semantic",
            ))

        try:
            try:
                from openmemory import Mem0Client
            except ImportError:
                sys.path.insert(0, str(Path(__file__).parent / "mem0"))
                from openmemory import Mem0Client

            self._client = Mem0Client(api_key=self.config.mem0_api_key)
            return Ok(None)
        except ImportError:
            return Err(MemoryError("openmemory not installed", "IMPORT_ERROR", "semantic"))
        except Exception as e:
            return Err(MemoryError(str(e), "INIT_FAILED", "semantic"))

    async def store(self, text: str) -> Result:
        """Store a pattern in Mem0."""
        if not self._client:
            return Err(MemoryError("Not initialized", "NOT_INITIALIZED", "semantic"))

        try:
            result = await self._client.add(text, user_id="agent_subconscious")
            if result.is_err():
                return Err(MemoryError(result.error.message, result.error.code, "semantic"))
            return Ok({"stored": True, "mode": self.config.mem0_mode})
        except Exception as e:
            return Err(MemoryError(str(e), "STORE_FAILED", "semantic"))

    async def search(self, query: str, limit: int = 10) -> Result:
        """Semantic search for patterns."""
        if not self._client:
            return Err(MemoryError("Not initialized", "NOT_INITIALIZED", "semantic"))

        try:
            result = await self._client.search(
                query,
                filters={"user_id": "agent_subconscious"},
                top_k=limit,
            )
            if result.is_err():
                return Err(MemoryError(result.error.message, result.error.code, "semantic"))

            entries = []
            for mem in result.value.results:
                entries.append(
                    MemoryEntry(
                        summary=mem.memory,
                        type="pattern",
                        score=mem.score,
                        observed_at=mem.created_at,
                        metadata={"id": mem.id, "mode": self.config.mem0_mode},
                    )
                )
            return Ok(entries)
        except Exception as e:
            return Err(MemoryError(str(e), "SEARCH_FAILED", "semantic"))

    async def delete_matching(self, query: str) -> Result:
        """Search for matching memories and delete them. Returns count deleted.

        Paginates in batches of 20 to handle large result sets, with a safety
        cap of 50 iterations to prevent runaway loops.
        """
        if not self._client:
            return Err(MemoryError("Not initialized", "NOT_INITIALIZED", "semantic"))

        try:
            batch_size = 20
            deleted = 0
            failed = 0
            max_iterations = 50

            for _ in range(max_iterations):
                search_result = await self._client.search(
                    query,
                    filters={"user_id": "agent_subconscious"},
                    top_k=batch_size,
                )
                if search_result.is_err():
                    return Err(MemoryError(
                        search_result.error.message, search_result.error.code, "semantic",
                    ))

                batch = list(search_result.value.results)
                if not batch:
                    break

                for mem in batch:
                    del_result = await self._client.delete(mem.id)
                    if del_result.is_ok():
                        deleted += 1
                    else:
                        failed += 1

                if len(batch) < batch_size:
                    break  # No more results to fetch

            if failed:
                return Err(MemoryError(
                    f"{failed} delete(s) failed after {deleted} success(es)",
                    "PARTIAL_DELETE_FAILED", "semantic",
                ))
            return Ok(deleted)
        except Exception as e:
            return Err(MemoryError(str(e), "DELETE_FAILED", "semantic"))

    async def close(self) -> None:
        """No-op for Mem0."""


# === Backend: Session (JSONL) ===


class SessionBackend:
    """Append-only session context in JSONL."""

    def __init__(self, config: BackendConfig) -> None:
        self._path: Path | None = config.session_file

    async def initialize(self) -> Result:
        """Ensure session directory exists."""
        if not self._path:
            return Err(MemoryError("No session file configured", "NOT_CONFIGURED", "session"))

        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            return Ok(None)
        except Exception as e:
            return Err(MemoryError(str(e), "INIT_FAILED", "session"))

    async def store(self, text: str) -> Result:
        """Append context to JSONL file."""
        if not self._path:
            return Err(MemoryError("Not initialized", "NOT_INITIALIZED", "session"))

        try:
            entry = {
                "type": "context",
                "content": text,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            with self._path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
            return Ok({"stored": True})
        except Exception as e:
            return Err(MemoryError(str(e), "STORE_FAILED", "session"))

    async def search(self, query: str, limit: int = 10) -> Result:
        """Search session memory (substring matching, most recent first)."""
        if not self._path:
            return Err(MemoryError("Not initialized", "NOT_INITIALIZED", "session"))

        try:
            if not self._path.exists():
                return Ok([])

            entries: list[MemoryEntry] = []
            query_lower = query.lower()
            lines = self._path.read_text(encoding="utf-8").splitlines()

            for line in reversed(lines):
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue

                content = data.get("content", "")
                if query_lower in content.lower():
                    entries.append(
                        MemoryEntry(
                            summary=content,
                            type="context",
                            observed_at=data.get("timestamp"),
                        )
                    )
                    if len(entries) >= limit:
                        break

            return Ok(entries)
        except Exception as e:
            return Err(MemoryError(str(e), "SEARCH_FAILED", "session"))

    async def delete_matching(
        self,
        query: str | None = None,
        before: datetime | None = None,
    ) -> Result:
        """Delete matching session entries. Rewrites JSONL file.

        When both query and before are provided, uses AND semantics:
        an entry must match the query AND be older than the threshold.
        When only one is provided, that criterion alone applies.
        """
        if not self._path:
            return Err(MemoryError("Not initialized", "NOT_INITIALIZED", "session"))

        try:
            if not self._path.exists():
                return Ok(0)

            lines = self._path.read_text(encoding="utf-8").splitlines()
            keep: list[str] = []
            deleted = 0
            query_lower = query.lower() if query else None

            for line in lines:
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    keep.append(line)
                    continue

                should_delete = True

                # If query specified, content must match
                if query_lower:
                    content = data.get("content", "")
                    if query_lower not in content.lower():
                        should_delete = False

                # If before specified, entry must be old enough
                if should_delete and before:
                    ts = data.get("timestamp")
                    if ts:
                        try:
                            entry_time = datetime.fromisoformat(ts)
                            if entry_time >= before:
                                should_delete = False
                        except ValueError:
                            should_delete = False
                    else:
                        should_delete = False  # No timestamp, can't determine age

                if should_delete:
                    deleted += 1
                else:
                    keep.append(line)

            self._path.write_text(
                "\n".join(keep) + ("\n" if keep else ""),
                encoding="utf-8",
            )
            return Ok(deleted)
        except Exception as e:
            return Err(MemoryError(str(e), "DELETE_FAILED", "session"))

    async def all_entries(self, limit: int = 50) -> Result:
        """Return all session entries (most recent first)."""
        if not self._path:
            return Err(MemoryError("Not initialized", "NOT_INITIALIZED", "session"))

        try:
            if not self._path.exists():
                return Ok([])

            entries: list[MemoryEntry] = []
            lines = self._path.read_text(encoding="utf-8").splitlines()

            for line in reversed(lines):
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue

                entries.append(
                    MemoryEntry(
                        summary=data.get("content", ""),
                        type="context",
                        observed_at=data.get("timestamp"),
                    )
                )
                if len(entries) >= limit:
                    break

            return Ok(entries)
        except Exception as e:
            return Err(MemoryError(str(e), "SEARCH_FAILED", "session"))

    async def count(self) -> int:
        """Count session entries."""
        if not self._path or not self._path.exists():
            return 0
        return sum(
            1
            for line in self._path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )

    async def close(self) -> None:
        """No-op for JSONL."""


# === Voice Layer (Layer 2) ===


class VoiceLayer:
    """Associative voice synthesis via an OpenAI-compatible chat completion.

    Generates an oblique, impressionistic reading of surfaced associations.
    The endpoint, model, and credential are all environment-driven, so a local
    Ollama server works as well as a hosted API. Degrades gracefully to None
    when nothing is configured or the API is unreachable — errors are logged
    to stderr for debuggability.
    """

    def __init__(self, api_key: str | None = None) -> None:
        ollama_url = os.environ.get("OLLAMA_URL", "").strip()
        cloud_key = os.environ.get(VOICE_API_KEY_ENV, "").strip() or os.environ.get(
            "OPENAI_API_KEY", ""
        ).strip()

        if cloud_key:
            self._base_url = os.environ.get(VOICE_BASE_URL_ENV, "").strip() or VOICE_DEFAULT_BASE_URL
            self._model = os.environ.get(VOICE_MODEL_ENV, "").strip() or VOICE_DEFAULT_MODEL
            self._api_key = api_key or cloud_key
        elif ollama_url:
            self._base_url = (
                os.environ.get(VOICE_BASE_URL_ENV, "").strip()
                or f"{ollama_url.rstrip('/')}/v1"
            )
            self._model = (
                os.environ.get(VOICE_MODEL_ENV, "").strip()
                or os.environ.get("OLLAMA_MODEL", "llama3.2")
            )
            self._api_key = api_key or "ollama"
        else:
            self._base_url = os.environ.get(VOICE_BASE_URL_ENV, "").strip() or VOICE_DEFAULT_BASE_URL
            self._model = os.environ.get(VOICE_MODEL_ENV, "").strip() or VOICE_DEFAULT_MODEL
            self._api_key = api_key or ""

        self._is_available = bool(self._api_key)

    @property
    def available(self) -> bool:
        """Whether the voice layer is configured and available."""
        return self._is_available

    @property
    def model(self) -> str:
        """The model identifier the voice layer will request."""
        return self._model

    @property
    def base_url(self) -> str:
        """The API base URL the voice layer will call."""
        return self._base_url

    async def generate(
        self, associations: list[dict[str, Any]], context: str
    ) -> str | None:
        """Generate a voice reading. Returns None if unavailable or on error."""
        if not self._is_available or not associations:
            return None

        # Cap associations to avoid oversized prompts
        capped = associations[:15]
        summaries = [a["summary"][:200] for a in capped]
        numbered = " ".join(f"({i + 1}) {s}" for i, s in enumerate(summaries))
        user_content = (
            f"These memories surfaced: {numbered}. "
            f"The current context is: {context}. "
            f"What does your gut say?"
        )

        payload = json.dumps({
            "model": self._model,
            "messages": [
                {"role": "system", "content": VOICE_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            "max_tokens": VOICE_MAX_TOKENS,
            "temperature": VOICE_TEMPERATURE,
        }).encode()

        def _call() -> str | None:
            req = urllib.request.Request(
                f"{self._base_url}/chat/completions",
                data=payload,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=15) as resp:
                    data = json.loads(resp.read())
                    content = data["choices"][0]["message"]["content"]
                    return content.strip() if content else None
            except (
                urllib.error.URLError,
                KeyError,
                IndexError,
                json.JSONDecodeError,
                OSError,
            ) as e:
                print(f"[WARN] VoiceLayer API call failed: {e}", file=sys.stderr)
                return None

        try:
            return await asyncio.to_thread(_call)
        except Exception as exc:
            print(f"[inland-empire] voice layer error: {exc}", file=sys.stderr)
            return None


# === Local Semantic Ranking & Event Helpers ===


def _keyword_overlap_score(text: str, query: str) -> float:
    """Fallback lexical overlap score in [0, 1] when embeddings are unavailable."""
    q_tokens = set(_extract_surface_keywords(query))
    if not q_tokens:
        return 0.0
    t_lower = text.lower()
    if query.lower().strip() in t_lower:
        return 0.9
    matches = sum(1 for tok in q_tokens if tok in t_lower)
    return round(min(0.85, matches / len(q_tokens)), 4)


def _embedding_degraded_reasons() -> list[str]:
    """Return degradation reasons when the static embedding model is unavailable."""
    try:
        from shared.embeddings import is_embedding_model_available

        if not is_embedding_model_available():
            return ["model2vec_unavailable"]
    except ImportError:
        return ["model2vec_unavailable"]
    return []


def _rank_memory_entries(entries: list[MemoryEntry], query: str) -> list[MemoryEntry]:
    """Deduplicate and rank MemoryEntry items by semantic relevance to query.

    Uses Model2Vec (shared.embeddings) when installed; preserves existing
    backend semantic scores when higher, and falls back to lexical overlap
    scoring when Model2Vec is unavailable.
    """
    if not entries:
        return []

    # Deduplicate by normalized summary while keeping the entry with highest score
    unique_map: dict[str, MemoryEntry] = {}
    for entry in entries:
        key = entry.summary.strip().lower()
        existing = unique_map.get(key)
        if existing is None or (entry.score or 0.0) > (existing.score or 0.0):
            unique_map[key] = entry
    unique = list(unique_map.values())

    semantic_scores: dict[int, float] = {}
    try:
        from shared.embeddings import rank_by_relevance

        scored = rank_by_relevance(unique, query, key=lambda e: e.summary)
        if any(s.score > 0.0 for s in scored):
            id_map = {id(e): idx for idx, e in enumerate(unique)}
            for si in scored:
                semantic_scores[id_map[id(si.item)]] = round(max(0.0, si.score), 4)
    except ImportError:
        pass
    except Exception:
        pass

    ranked: list[MemoryEntry] = []
    for idx, entry in enumerate(unique):
        if entry.score is not None:
            final_score = round(
                max(entry.score, semantic_scores.get(idx, 0.0)), 4
            )
        elif idx in semantic_scores:
            final_score = semantic_scores[idx]
        else:
            final_score = _keyword_overlap_score(entry.summary, query)

        ranked.append(
            MemoryEntry(
                summary=entry.summary,
                type=entry.type,
                score=final_score,
                observed_at=entry.observed_at,
                metadata=entry.metadata,
            )
        )

    ranked.sort(key=lambda e: (e.score or 0.0, e.observed_at or ""), reverse=True)
    return ranked


def _emit_memory_event(event_type_name: str, payload: dict[str, Any]) -> None:
    """Best-effort publish of a memory event to the shared Blackboard StateStore."""
    try:
        from shared.events import EventType, create_event
        from shared.membrane import get_membrane
        from shared.state_store import publish_event

        event = create_event(
            event_type=EventType(event_type_name),
            source_skill="inland-empire",
            payload=payload,
        )
        publish_event(event, membrane=get_membrane("inland-empire"))
    except Exception:
        pass


# === Unified Orchestrator ===


class InlandEmpire:
    """Subconscious memory layer."""

    def __init__(self) -> None:
        self.config = detect_backends()
        self.graph = GraphBackend(self.config)
        self.semantic = SemanticBackend(self.config)
        self.session = SessionBackend(self.config)
        self.voice = VoiceLayer()
        self._initialized = False
        self._init_results: dict[str, Result] = {}

    async def initialize(self) -> None:
        """Initialize all backends."""
        results: dict[str, Result] = {}
        results["graph"] = await self.graph.initialize()
        results["session"] = await self.session.initialize()
        if self.config.mem0_mode:
            results["semantic"] = await self.semantic.initialize()
        self._init_results = results
        self._initialized = True

    def _backend_ok(self, name: str) -> bool:
        """Check if a backend initialized successfully."""
        result = self._init_results.get(name)
        return result is not None and result.is_ok()

    def _backend_failed(self, name: str) -> bool:
        """Check if a backend was attempted but failed to initialize.

        Distinguishes init failures (partial=True) from "not configured"
        (e.g., semantic without MEM0_API_KEY is expected, not a failure).
        """
        result = self._init_results.get(name)
        return result is not None and result.is_err()

    def _semantic_available(self) -> bool:
        """Check if semantic backend is configured and initialized."""
        return self.config.mem0_mode is not None and self._backend_ok("semantic")

    async def _ensure_init(self) -> None:
        if not self._initialized:
            await self.initialize()

    # --- remember ---

    async def remember(
        self,
        text: str,
        memory_type: MemoryType | None = None,
        relates_to: str | None = None,
    ) -> dict[str, Any]:
        """Store a memory. Auto-classifies type unless overridden."""
        if not text or not text.strip():
            return {
                "status": "error",
                "command": "remember",
                "error": {"message": "Memory text cannot be empty", "code": "EMPTY_INPUT"},
            }

        await self._ensure_init()

        inferred = memory_type or classify_memory(text)

        if inferred == MemoryType.CONTEXT:
            result = await self.session.store(text)
            event_name = "memory.context.stored"
        elif inferred == MemoryType.PATTERN:
            if self._semantic_available():
                result = await self.semantic.store(text)
            else:
                # Fallback: store pattern in graph with entity_type="pattern"
                result = await self.graph.store(
                    text, entity_type="pattern", relates_to=relates_to
                )
            event_name = "memory.pattern.stored"
        else:
            result = await self.graph.store(
                text, entity_type="fact", relates_to=relates_to
            )
            event_name = "memory.fact.stored"

        if result.is_err():
            return {
                "status": "error",
                "command": "remember",
                "error": {"message": result.error.message, "code": result.error.code},
            }

        _emit_memory_event(event_name, {"type": inferred.value, "summary": text[:200]})

        res_payload: dict[str, Any] = {"stored": True, "inferred_type": inferred.value}
        if isinstance(result.value, dict) and result.value.get("linked"):
            res_payload["linked"] = result.value["linked"]
        if memory_type:
            res_payload["type_override"] = memory_type.value

        return {
            "status": "ok",
            "command": "remember",
            "result": res_payload,
        }

    # --- consult ---

    async def consult(
        self,
        query: str,
        depth: SearchDepth = SearchDepth.SHALLOW,
        memory_type: MemoryType | None = None,
    ) -> dict[str, Any]:
        """Actively search stored memories in parallel and rank by relevance."""
        if not query or not query.strip():
            return {
                "status": "error",
                "command": "consult",
                "error": {"message": "Query cannot be empty", "code": "EMPTY_INPUT"},
            }

        await self._ensure_init()

        limit = 5 if depth == SearchDepth.SHALLOW else 20
        partial = False

        async def _query_backend(coro: Any) -> list[MemoryEntry]:
            nonlocal partial
            try:
                result = await asyncio.wait_for(coro, timeout=30.0)
                if result.is_ok():
                    return result.value
                partial = True
            except (asyncio.TimeoutError, Exception):
                partial = True
            return []

        tasks: list[Any] = []

        # Query facts from graph
        if memory_type is None or memory_type == MemoryType.FACT:
            if self._backend_ok("graph"):
                tasks.append(
                    _query_backend(
                        self.graph.search(query, limit=limit, entity_type="fact")
                    )
                )
            elif self._backend_failed("graph"):
                partial = True

        # Query patterns from semantic (or graph fallback)
        if memory_type is None or memory_type == MemoryType.PATTERN:
            if self._semantic_available():
                tasks.append(_query_backend(self.semantic.search(query, limit=limit)))
            elif self._backend_ok("graph"):
                tasks.append(
                    _query_backend(
                        self.graph.search(query, limit=limit, entity_type="pattern")
                    )
                )
            elif self._backend_failed("semantic"):
                partial = True

        # Query context from session
        if memory_type is None or memory_type == MemoryType.CONTEXT:
            if self._backend_ok("session"):
                tasks.append(_query_backend(self.session.search(query, limit=limit)))
            elif self._backend_failed("session"):
                partial = True

        all_entries: list[MemoryEntry] = []
        if tasks:
            batches = await asyncio.gather(*tasks)
            for batch in batches:
                all_entries.extend(batch)

        ranked_entries = _rank_memory_entries(all_entries, query)

        degraded_reasons = _embedding_degraded_reasons()
        if degraded_reasons:
            partial = True

        results = [
            {
                "summary": e.summary,
                "type": e.type,
                "score": e.score,
                "observed_at": e.observed_at,
            }
            for e in ranked_entries
        ]

        _emit_memory_event("memory.consulted", {"query": query[:200], "result_count": len(results)})

        return {
            "status": "ok",
            "command": "consult",
            "result": {
                "query": query,
                "depth": depth.value,
                "results": results,
                "partial": partial,
                "degraded_reasons": degraded_reasons,
            },
        }
    # --- surface ---

    async def surface(
        self, context: str, *, voice_enabled: bool = True
    ) -> dict[str, Any]:
        """Broad associative retrieval across all backends.

        Unlike consult (which searches for specific terms), surface casts a
        wide net looking for anything tangentially relevant to the current
        context — combining keyword fan-out, recent memories, and local
        semantic ranking (Model2Vec) so associative leaps work even without
        external Mem0 credentials.
        """
        if not context or not context.strip():
            return {
                "status": "error",
                "command": "surface",
                "error": {"message": "Context cannot be empty", "code": "EMPTY_INPUT"},
            }

        await self._ensure_init()

        all_entries: list[MemoryEntry] = []
        partial = False

        async def _query(coro: Any) -> list[MemoryEntry]:
            nonlocal partial
            try:
                result = await asyncio.wait_for(coro, timeout=30.0)
                if result.is_ok():
                    return result.value
                partial = True
            except (asyncio.TimeoutError, Exception):
                partial = True
            return []

        keywords = _extract_surface_keywords(context)
        tasks: list[Any] = []

        for keyword in keywords:
            if self._backend_ok("graph"):
                tasks.append(_query(self.graph.search(keyword, limit=20)))
            if self._semantic_available():
                tasks.append(_query(self.semantic.search(keyword, limit=20)))
            if self._backend_ok("session"):
                tasks.append(_query(self.session.search(keyword, limit=10)))

        # Also pull recent graph & session entries so semantic ranking can surface
        # conceptually related memories that don't share literal keywords.
        if self._backend_ok("graph"):
            tasks.append(_query(self.graph.recent(limit=25)))
        if self._backend_ok("session"):
            tasks.append(_query(self.session.all_entries(limit=25)))

        if tasks:
            batch_results = await asyncio.gather(*tasks)
            for entries in batch_results:
                all_entries.extend(entries)

        # Rank semantically (or by lexical overlap fallback) and filter pure noise
        ranked = _rank_memory_entries(all_entries, context)
        filtered = [e for e in ranked if (e.score or 0.0) >= 0.15][:20]

        # Semantic ranking degrades to lexical overlap when the static
        # embedding model is unavailable — make that visible, never silent.
        degraded_reasons = _embedding_degraded_reasons()
        if degraded_reasons:
            partial = True
        associations = []
        for entry in filtered:
            score = entry.score or 0.0
            if score >= 0.65:
                relevance = "high"
            elif score >= 0.35:
                relevance = "medium"
            else:
                relevance = "low"

            associations.append(
                {
                    "summary": entry.summary,
                    "type": entry.type,
                    "relevance": relevance,
                    "score": score,
                    "observed_at": entry.observed_at,
                }
            )

        # Voice layer: generate associative reading if enabled and associations exist
        voice: str | None = None
        if voice_enabled and associations:
            voice = await self.voice.generate(associations, context)

        return {
            "status": "ok",
            "command": "surface",
            "result": {
                "context": context,
                "associations": associations,
                "voice": voice,
                "partial": partial,
                "degraded_reasons": degraded_reasons,
            },
        }

    # --- forget ---

    async def forget(
        self,
        query: str | None = None,
        memory_type: MemoryType | None = None,
        before: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Selectively remove memories.

        When both query and --before are provided, uses AND semantics.
        Note: --before only applies to session/context memories (graph and
        semantic backends lack per-entry timestamps).
        """
        await self._ensure_init()

        # Parse duration if provided
        before_dt: datetime | None = None
        if before:
            duration = parse_duration(before)
            if not duration:
                return {
                    "status": "error",
                    "command": "forget",
                    "error": {
                        "message": f"Invalid duration: {before}. Use format like 7d, 24h, 30m.",
                        "code": "INVALID_DURATION",
                    },
                }
            before_dt = datetime.now(timezone.utc) - duration

        if not query and not before:
            return {
                "status": "error",
                "command": "forget",
                "error": {
                    "message": "Provide a query, --before duration, or both.",
                    "code": "MISSING_CRITERIA",
                },
            }

        if dry_run:
            return await self._forget_dry_run(query, memory_type, before_dt)

        total_deleted = 0
        errors: list[dict[str, Any]] = []

        # Delete from graph (facts and fallback patterns)
        if memory_type is None or memory_type in (MemoryType.FACT, MemoryType.PATTERN):
            if self._backend_ok("graph") and query:
                et = memory_type.value if memory_type else None
                result = await self.graph.delete_matching(query, entity_type=et)
                if result.is_ok():
                    total_deleted += result.value
                elif result.is_err():
                    errors.append({
                        "backend": "graph",
                        "message": result.error.message,
                        "code": result.error.code,
                    })

        # Delete from semantic (patterns)
        if memory_type is None or memory_type == MemoryType.PATTERN:
            if self._semantic_available() and query:
                result = await self.semantic.delete_matching(query)
                if result.is_ok():
                    total_deleted += result.value
                elif result.is_err():
                    errors.append({
                        "backend": "semantic",
                        "message": result.error.message,
                        "code": result.error.code,
                    })

        # Delete from session (context)
        # Note: --before filter only applies to session (graph/semantic lack timestamps)
        if memory_type is None or memory_type == MemoryType.CONTEXT:
            if self._backend_ok("session"):
                result = await self.session.delete_matching(
                    query=query, before=before_dt
                )
                if result.is_ok():
                    total_deleted += result.value
                elif result.is_err():
                    errors.append({
                        "backend": "session",
                        "message": result.error.message,
                        "code": result.error.code,
                    })

        if errors:
            return {
                "status": "error",
                "command": "forget",
                "error": {
                    "message": f"Partial failure: {len(errors)} backend(s) failed",
                    "code": "PARTIAL_FAILURE",
                },
                "result": {"deleted": total_deleted, "errors": errors},
            }

        return {
            "status": "ok",
            "command": "forget",
            "result": {"deleted": total_deleted},
        }

    async def _forget_dry_run(
        self,
        query: str | None,
        memory_type: MemoryType | None,
        before_dt: datetime | None,
    ) -> dict[str, Any]:
        """Preview what would be deleted without actually deleting."""
        would_delete: list[dict[str, Any]] = []

        # Preview graph deletions
        if query and (
            memory_type is None
            or memory_type in (MemoryType.FACT, MemoryType.PATTERN)
        ):
            if self._backend_ok("graph"):
                et = memory_type.value if memory_type else None
                result = await self.graph.search(query, limit=50, entity_type=et)
                if result.is_ok():
                    for e in result.value:
                        would_delete.append({"summary": e.summary, "type": e.type})

        # Preview semantic deletions
        if query and (memory_type is None or memory_type == MemoryType.PATTERN):
            if self._semantic_available():
                result = await self.semantic.search(query, limit=20)
                if result.is_ok():
                    for e in result.value:
                        would_delete.append({"summary": e.summary, "type": e.type})

        # Preview session deletions
        if memory_type is None or memory_type == MemoryType.CONTEXT:
            if self._backend_ok("session"):
                # Get candidates: either matching query or all entries
                if query:
                    result = await self.session.search(query, limit=50)
                else:
                    result = await self.session.all_entries(limit=50)

                if result.is_ok():
                    for e in result.value:
                        # Apply before filter for preview
                        if before_dt and e.observed_at:
                            try:
                                if datetime.fromisoformat(e.observed_at) >= before_dt:
                                    continue
                            except ValueError:
                                continue
                        elif before_dt and not e.observed_at:
                            continue  # No timestamp, skip
                        would_delete.append({"summary": e.summary, "type": e.type})

        return {
            "status": "ok",
            "command": "forget",
            "result": {
                "dry_run": True,
                "would_delete": would_delete,
                "count": len(would_delete),
            },
        }

    # --- stats ---

    async def stats(self) -> dict[str, Any]:
        """Backend health and memory statistics."""
        await self._ensure_init()

        backends: dict[str, Any] = {}

        # Graph
        if self._backend_ok("graph"):
            backends["graph"] = {
                "status": "available",
                "mode": "remote" if self.config.libsql_auth_token else "local",
            }
        else:
            err = self._init_results.get("graph")
            backends["graph"] = {
                "status": "unavailable",
                "error": err.error.message if err and err.is_err() else "unknown",
            }

        # Semantic
        if self._semantic_available():
            backends["semantic"] = {
                "status": "available",
                "mode": self.config.mem0_mode,
            }
        elif self.config.mem0_mode:
            err = self._init_results.get("semantic")
            backends["semantic"] = {
                "status": "unavailable",
                "mode": self.config.mem0_mode,
                "error": err.error.message if err and err.is_err() else "unknown",
            }
        else:
            backends["semantic"] = {
                "status": "disabled",
                "reason": "MEM0_API_KEY not set",
            }

        # Session
        if self._backend_ok("session"):
            count = await self.session.count()
            backends["session"] = {"status": "available", "entries": count}
        else:
            err = self._init_results.get("session")
            backends["session"] = {
                "status": "unavailable",
                "error": err.error.message if err and err.is_err() else "unknown",
            }

        # Voice (Layer 2)
        if self.voice.available:
            backends["voice"] = {
                "status": "available",
                "model": self.voice.model,
                "provider": self.voice.base_url,
            }
        else:
            backends["voice"] = {
                "status": "disabled",
                "reason": (
                    f"{VOICE_API_KEY_ENV} / OPENAI_API_KEY / OLLAMA_URL not set"
                ),
            }

        return {
            "status": "ok",
            "command": "stats",
            "result": {"version": VERSION, "backends": backends},
        }

    async def close(self) -> None:
        """Close all backends."""
        await self.graph.close()
        await self.semantic.close()
        await self.session.close()


# === CLI ===


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        prog="inland-empire",
        description="Subconscious memory layer. Absorbs observations, surfaces associative memories as hypotheses.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {VERSION}")

    sub = parser.add_subparsers(dest="command", required=True)

    # remember
    rem = sub.add_parser("remember", help="Commit something to memory")
    rem.add_argument("text", help="The memory text to store")
    rem.add_argument(
        "--type",
        "-t",
        choices=["fact", "pattern", "context"],
        default=None,
        help="Override auto-classification",
    )
    rem.add_argument(
        "--relates-to",
        default=None,
        help="Optional existing entity name to link in the memory graph",
    )

    # consult
    con = sub.add_parser("consult", help="Actively search stored memories")
    con.add_argument("query", help="The query string")
    con.add_argument(
        "--depth",
        "-d",
        choices=["shallow", "deep"],
        default="shallow",
        help="Search depth (default: shallow)",
    )
    con.add_argument(
        "--type",
        "-t",
        choices=["fact", "pattern", "context"],
        default=None,
        help="Filter by memory type",
    )

    # surface
    sur = sub.add_parser("surface", help="Broad associative retrieval")
    sur.add_argument("context", help="Current context to associate against")
    sur.add_argument(
        "--no-voice",
        action="store_true",
        help="Disable voice layer (skip the associative reading call)",
    )

    # forget
    fgt = sub.add_parser("forget", help="Selectively remove memories")
    fgt.add_argument(
        "query", nargs="?", default=None, help="Query to match for deletion"
    )
    fgt.add_argument(
        "--type",
        "-t",
        choices=["fact", "pattern", "context"],
        default=None,
        help="Restrict to one memory type",
    )
    fgt.add_argument(
        "--before",
        "-b",
        default=None,
        help="Forget session entries older than duration (e.g., 7d, 24h). Only applies to context memories.",
    )
    fgt.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview what would be deleted",
    )

    # stats
    sub.add_parser("stats", help="Backend health and memory statistics")

    return parser.parse_args()


async def main() -> int:
    """Main entry point."""
    args = parse_args()

    # Optional config check
    try:
        sys.path.insert(0, str(Path(__file__).parent.parent.parent))
        from shared.config_check import require_skill_config

        require_skill_config("inland-empire", output_format="json")
    except ImportError:
        pass  # shared module not available, skip check

    empire = InlandEmpire()

    try:
        match args.command:
            case "remember":
                memory_type = MemoryType(args.type) if args.type else None
                result = await empire.remember(
                    args.text, memory_type, relates_to=args.relates_to
                )

            case "consult":
                depth = SearchDepth(args.depth)
                memory_type = MemoryType(args.type) if args.type else None
                result = await empire.consult(args.query, depth, memory_type)

            case "surface":
                result = await empire.surface(
                    args.context, voice_enabled=not args.no_voice
                )

            case "forget":
                memory_type = MemoryType(args.type) if args.type else None
                result = await empire.forget(
                    query=args.query,
                    memory_type=memory_type,
                    before=args.before,
                    dry_run=args.dry_run,
                )

            case "stats":
                result = await empire.stats()

            case _:
                result = {
                    "status": "error",
                    "error": {"message": f"Unknown command: {args.command}"},
                }

        print(json.dumps(result, indent=2))
        return 0 if result.get("status") == "ok" else 1

    finally:
        await empire.close()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
