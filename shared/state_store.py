"""Persistent cross-invocation state store for Cognitive Construct.

Provides a lightweight, zero-dependency SQLite (WAL mode) substrate at
``~/.cognitive-construct/state.db`` (overridable via
``COGNITIVE_CONSTRUCT_STATE_DIR``).

Solves the CLI process-lifetime gap by persisting:
- Per-source circuit breaker health (wall-clock timestamps)
- Rolling source profiler metrics
- Feedback signals for Volition & Encyclopedia learning
- Append-only event log (Blackboard substrate for Membranes)
"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

STATE_DIR_ENV = "COGNITIVE_CONSTRUCT_STATE_DIR"
DEFAULT_STATE_DIR = Path.home() / ".cognitive-construct"
DEFAULT_DB_NAME = "state.db"


def default_db_path() -> Path:
    """Resolve the default SQLite state database path."""
    state_dir = Path(os.environ.get(STATE_DIR_ENV, str(DEFAULT_STATE_DIR))).expanduser()
    return state_dir / DEFAULT_DB_NAME


class StateStore:
    """SQLite WAL-mode persistent state store shared across skills."""

    _instance: "StateStore | None" = None

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else default_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @classmethod
    def get_instance(cls, db_path: Path | str | None = None) -> "StateStore":
        """Get or create the singleton StateStore for the default DB path."""
        if db_path is not None:
            return cls(db_path)
        if cls._instance is None or cls._instance.db_path != default_db_path():
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        """Reset the singleton (for testing)."""
        cls._instance = None

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS source_health (
                    source TEXT PRIMARY KEY,
                    consecutive_failures INTEGER NOT NULL DEFAULT 0,
                    last_failure_at REAL,
                    last_success_at REAL,
                    circuit_opened_at REAL,
                    total_queries INTEGER NOT NULL DEFAULT 0,
                    total_failures INTEGER NOT NULL DEFAULT 0,
                    latency_sum REAL NOT NULL DEFAULT 0.0,
                    latency_count INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS profiler_samples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source TEXT NOT NULL,
                    query_type TEXT NOT NULL,
                    result_count INTEGER NOT NULL DEFAULT 0,
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    fusion_rank REAL NOT NULL DEFAULT 0.0,
                    timeout INTEGER NOT NULL DEFAULT 0,
                    empty INTEGER NOT NULL DEFAULT 0,
                    recorded_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_profiler_source_qt
                    ON profiler_samples (source, query_type, id DESC);

                CREATE TABLE IF NOT EXISTS feedback_signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL,
                    signal_type TEXT NOT NULL,
                    source TEXT,
                    weight REAL NOT NULL DEFAULT 1.0,
                    context_json TEXT NOT NULL DEFAULT '{}',
                    timestamp TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_feedback_source
                    ON feedback_signals (source, id DESC);

                CREATE TABLE IF NOT EXISTS events (
                    id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    source_skill TEXT NOT NULL,
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    causation_id TEXT,
                    correlation_id TEXT,
                    version INTEGER NOT NULL DEFAULT 1
                );
                CREATE INDEX IF NOT EXISTS idx_events_type_ts
                    ON events (event_type, timestamp DESC);
                CREATE INDEX IF NOT EXISTS idx_events_skill_ts
                    ON events (source_skill, timestamp DESC);

                CREATE TABLE IF NOT EXISTS commitments (
                    id TEXT PRIMARY KEY,
                    goal TEXT NOT NULL,
                    scope_allow_json TEXT NOT NULL DEFAULT '[]',
                    scope_deny_json TEXT NOT NULL DEFAULT '[]',
                    forbidden_handlers_json TEXT NOT NULL DEFAULT '[]',
                    allow_external_network INTEGER NOT NULL DEFAULT 1,
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at TEXT NOT NULL,
                    expires_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_commitments_status
                    ON commitments (status);

                CREATE TABLE IF NOT EXISTS step_executions (
                    effect_id TEXT PRIMARY KEY,
                    plan_id TEXT NOT NULL,
                    step_id TEXT NOT NULL,
                    handler TEXT NOT NULL,
                    action TEXT NOT NULL,
                    pre_state_hash TEXT,
                    post_state_hash TEXT,
                    status TEXT NOT NULL,
                    committed INTEGER NOT NULL DEFAULT 0,
                    postcondition_ok INTEGER NOT NULL DEFAULT 0,
                    taint_flagged INTEGER NOT NULL DEFAULT 0,
                    duration_ms INTEGER NOT NULL DEFAULT 0,
                    output_summary TEXT NOT NULL DEFAULT '',
                    output_json TEXT,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_step_executions_plan
                    ON step_executions (plan_id, step_id);
                CREATE INDEX IF NOT EXISTS idx_step_executions_handler
                    ON step_executions (handler, updated_at DESC);
                CREATE TABLE IF NOT EXISTS fact_ledger (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plan_id TEXT NOT NULL,
                    step_id TEXT NOT NULL,
                    handler TEXT NOT NULL,
                    fact_key TEXT NOT NULL,
                    fact_json TEXT NOT NULL,
                    verified INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_fact_ledger_plan
                    ON fact_ledger (plan_id, id ASC);

                CREATE TABLE IF NOT EXISTS local_documents (
                    path TEXT PRIMARY KEY,
                    root TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    indexed_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_local_documents_root
                    ON local_documents (root);

                CREATE VIRTUAL TABLE IF NOT EXISTS local_documents_fts USING fts5(
                    path, title, content,
                    content='local_documents',
                    content_rowid='rowid',
                    tokenize='porter unicode61'
                );

                CREATE TRIGGER IF NOT EXISTS local_documents_ai AFTER INSERT ON local_documents BEGIN
                    INSERT INTO local_documents_fts (rowid, path, title, content)
                    VALUES (new.rowid, new.path, new.title, new.content);
                END;
                CREATE TRIGGER IF NOT EXISTS local_documents_ad AFTER DELETE ON local_documents BEGIN
                    INSERT INTO local_documents_fts (local_documents_fts, rowid, path, title, content)
                    VALUES ('delete', old.rowid, old.path, old.title, old.content);
                END;
                CREATE TRIGGER IF NOT EXISTS local_documents_au AFTER UPDATE ON local_documents BEGIN
                    INSERT INTO local_documents_fts (local_documents_fts, rowid, path, title, content)
                    VALUES ('delete', old.rowid, old.path, old.title, old.content);
                    INSERT INTO local_documents_fts (rowid, path, title, content)
                    VALUES (new.rowid, new.path, new.title, new.content);
                END;
                """
            )
            # Safe idempotent migration for pre-v7.0.0 databases missing duration_ms
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(step_executions)").fetchall()
            }
            if "duration_ms" not in cols:
                conn.execute(
                    "ALTER TABLE step_executions ADD COLUMN duration_ms INTEGER NOT NULL DEFAULT 0"
                )
            if "output_json" not in cols:
                conn.execute(
                    "ALTER TABLE step_executions ADD COLUMN output_json TEXT"
                )
    # ------------------------------------------------------------------
    # Source health (circuit breakers)
    # ------------------------------------------------------------------

    def load_all_source_health(self) -> dict[str, dict[str, Any]]:
        """Load all persisted source health rows keyed by source name."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM source_health").fetchall()
            return {row["source"]: dict(row) for row in rows}

    def save_source_health(
        self,
        source: str,
        *,
        consecutive_failures: int,
        last_failure_at: float | None,
        last_success_at: float | None,
        circuit_opened_at: float | None,
        total_queries: int,
        total_failures: int,
        latency_sum: float,
        latency_count: int,
    ) -> None:
        """Upsert health metrics for a single source."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO source_health (
                    source, consecutive_failures, last_failure_at, last_success_at,
                    circuit_opened_at, total_queries, total_failures,
                    latency_sum, latency_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source) DO UPDATE SET
                    consecutive_failures = excluded.consecutive_failures,
                    last_failure_at = excluded.last_failure_at,
                    last_success_at = excluded.last_success_at,
                    circuit_opened_at = excluded.circuit_opened_at,
                    total_queries = excluded.total_queries,
                    total_failures = excluded.total_failures,
                    latency_sum = excluded.latency_sum,
                    latency_count = excluded.latency_count
                """,
                (
                    source,
                    consecutive_failures,
                    last_failure_at,
                    last_success_at,
                    circuit_opened_at,
                    total_queries,
                    total_failures,
                    latency_sum,
                    latency_count,
                ),
            )

    # ------------------------------------------------------------------
    # Source profiler rolling samples
    # ------------------------------------------------------------------

    def record_profiler_sample(
        self,
        source: str,
        query_type: str,
        *,
        result_count: int = 0,
        latency_ms: float = 0.0,
        fusion_rank: float = 0.0,
        timeout: bool = False,
        empty: bool = False,
        window_size: int = 200,
    ) -> None:
        """Insert a profiler sample and prune older rows beyond window_size."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO profiler_samples (
                    source, query_type, result_count, latency_ms,
                    fusion_rank, timeout, empty, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    source,
                    query_type,
                    result_count,
                    latency_ms,
                    fusion_rank,
                    int(timeout),
                    int(empty),
                    time.time(),
                ),
            )
            conn.execute(
                """
                DELETE FROM profiler_samples
                WHERE source = ? AND query_type = ?
                  AND id NOT IN (
                      SELECT id FROM profiler_samples
                      WHERE source = ? AND query_type = ?
                      ORDER BY id DESC
                      LIMIT ?
                  )
                """,
                (source, query_type, source, query_type, window_size),
            )

    def load_profiler_samples(
        self,
        window_size: int = 200,
    ) -> dict[tuple[str, str], list[dict[str, Any]]]:
        """Load rolling profiler samples grouped by (source, query_type) oldest-first."""
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT source, query_type, result_count, latency_ms,
                       fusion_rank, timeout, empty
                FROM profiler_samples
                ORDER BY id ASC
                """
            ).fetchall()
            for row in rows:
                key = (row["source"], row["query_type"])
                bucket = grouped.setdefault(key, [])
                bucket.append(
                    {
                        "result_count": row["result_count"],
                        "latency_ms": row["latency_ms"],
                        "fusion_rank": row["fusion_rank"],
                        "timeout": bool(row["timeout"]),
                        "empty": bool(row["empty"]),
                    }
                )
        for key, items in grouped.items():
            if len(items) > window_size:
                grouped[key] = items[-window_size:]
        return grouped

    # ------------------------------------------------------------------
    # Feedback signals
    # ------------------------------------------------------------------

    def record_feedback_signal(self, signal_dict: dict[str, Any]) -> None:
        """Persist a serialized FeedbackSignal dict."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO feedback_signals (
                    event_id, signal_type, source, weight, context_json, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    str(signal_dict["event_id"]),
                    str(signal_dict["signal_type"]),
                    signal_dict.get("source"),
                    float(signal_dict.get("weight", 1.0)),
                    json.dumps(signal_dict.get("context", {}), default=str),
                    str(signal_dict["timestamp"]),
                ),
            )

    def load_feedback_signals(self, limit: int = 1000) -> list[dict[str, Any]]:
        """Load the most recent feedback signals (oldest-first)."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT event_id, signal_type, source, weight, context_json, timestamp
                FROM (
                    SELECT * FROM feedback_signals ORDER BY id DESC LIMIT ?
                )
                ORDER BY id ASC
                """,
                (limit,),
            ).fetchall()
            return [
                {
                    "event_id": row["event_id"],
                    "signal_type": row["signal_type"],
                    "source": row["source"],
                    "weight": row["weight"],
                    "context": json.loads(row["context_json"] or "{}"),
                    "timestamp": row["timestamp"],
                }
                for row in rows
            ]

    # ------------------------------------------------------------------
    # Persistent BDI Commitments (Volition v7)
    # ------------------------------------------------------------------

    def save_commitment(self, commitment_dict: dict[str, Any]) -> None:
        """Insert or update a persistent commitment."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO commitments (
                    id, goal, scope_allow_json, scope_deny_json,
                    forbidden_handlers_json, allow_external_network,
                    status, created_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    goal = excluded.goal,
                    scope_allow_json = excluded.scope_allow_json,
                    scope_deny_json = excluded.scope_deny_json,
                    forbidden_handlers_json = excluded.forbidden_handlers_json,
                    allow_external_network = excluded.allow_external_network,
                    status = excluded.status,
                    expires_at = excluded.expires_at
                """,
                (
                    str(commitment_dict["id"]),
                    str(commitment_dict["goal"]),
                    json.dumps(commitment_dict.get("scope_allow", [])),
                    json.dumps(commitment_dict.get("scope_deny", [])),
                    json.dumps(commitment_dict.get("forbidden_handlers", [])),
                    int(bool(commitment_dict.get("allow_external_network", True))),
                    str(commitment_dict.get("status", "active")),
                    str(commitment_dict["created_at"]),
                    commitment_dict.get("expires_at"),
                ),
            )

    def load_commitments(self, *, active_only: bool = True) -> list[dict[str, Any]]:
        """Load persisted commitments."""
        with self._connect() as conn:
            if active_only:
                rows = conn.execute(
                    "SELECT * FROM commitments WHERE status = 'active' ORDER BY created_at ASC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM commitments ORDER BY created_at ASC"
                ).fetchall()
            return [
                {
                    "id": row["id"],
                    "goal": row["goal"],
                    "scope_allow": json.loads(row["scope_allow_json"] or "[]"),
                    "scope_deny": json.loads(row["scope_deny_json"] or "[]"),
                    "forbidden_handlers": json.loads(row["forbidden_handlers_json"] or "[]"),
                    "allow_external_network": bool(row["allow_external_network"]),
                    "status": row["status"],
                    "created_at": row["created_at"],
                    "expires_at": row["expires_at"],
                }
                for row in rows
            ]

    def update_commitment_status(self, commitment_id: str, status: str) -> bool:
        """Update a commitment's status (e.g. 'revoked', 'fulfilled')."""
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE commitments SET status = ? WHERE id = ?",
                (status, commitment_id),
            )
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Safe-Continuation Step Execution Ledger (arXiv:2612.02524v1)
    # ------------------------------------------------------------------

    def record_step_execution(self, record: dict[str, Any]) -> None:
        """Upsert durable step execution state keyed by deterministic effect_id."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO step_executions (
                    effect_id, plan_id, step_id, handler, action,
                    pre_state_hash, post_state_hash, status,
                    committed, postcondition_ok, taint_flagged,
                    duration_ms, output_summary, output_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(effect_id) DO UPDATE SET
                    post_state_hash = excluded.post_state_hash,
                    status = excluded.status,
                    committed = excluded.committed,
                    postcondition_ok = excluded.postcondition_ok,
                    taint_flagged = excluded.taint_flagged,
                    duration_ms = excluded.duration_ms,
                    output_summary = excluded.output_summary,
                    output_json = COALESCE(excluded.output_json, step_executions.output_json),
                    updated_at = excluded.updated_at
                """,
                (
                    str(record["effect_id"]),
                    str(record["plan_id"]),
                    str(record["step_id"]),
                    str(record["handler"]),
                    str(record["action"]),
                    record.get("pre_state_hash"),
                    record.get("post_state_hash"),
                    str(record["status"]),
                    int(bool(record.get("committed", False))),
                    int(bool(record.get("postcondition_ok", False))),
                    int(bool(record.get("taint_flagged", False))),
                    int(record.get("duration_ms", 0)),
                    str(record.get("output_summary", ""))[:500],
                    (
                        json.dumps(record["output_data"], default=str)
                        if "output_data" in record and record["output_data"] is not None
                        else None
                    ),
                    str(record["updated_at"]),
                ),
            )

    @staticmethod
    def _row_to_step_execution(row: sqlite3.Row) -> dict[str, Any]:
        output_data: dict[str, Any] | None = None
        raw_output_json = row["output_json"] if "output_json" in row.keys() else None
        if raw_output_json:
            try:
                parsed = json.loads(raw_output_json)
                if isinstance(parsed, dict):
                    output_data = parsed
            except (ValueError, TypeError):
                output_data = None
        return {
            "effect_id": row["effect_id"],
            "plan_id": row["plan_id"],
            "step_id": row["step_id"],
            "handler": row["handler"],
            "action": row["action"],
            "pre_state_hash": row["pre_state_hash"],
            "post_state_hash": row["post_state_hash"],
            "status": row["status"],
            "committed": bool(row["committed"]),
            "postcondition_ok": bool(row["postcondition_ok"]),
            "taint_flagged": bool(row["taint_flagged"]),
            "duration_ms": int(row["duration_ms"]) if "duration_ms" in row.keys() else 0,
            "output_summary": row["output_summary"],
            "output_data": output_data,
            "updated_at": row["updated_at"],
        }

    def claim_step_execution(
        self,
        record: dict[str, Any],
        *,
        allow_claim: bool = True,
        block_pending: bool = True,
    ) -> tuple[bool, dict[str, Any] | None]:
        """Atomically inspect and claim a pending step execution under BEGIN IMMEDIATE.

        Returns ``(True, None)`` only when this caller acquired the ``pending``
        claim. Returns ``(False, existing)`` when an already-``committed``
        record exists or (when ``block_pending=True``, e.g. for irreversible
        handlers) when an unresolved ``pending`` record exists. When
        ``block_pending=False`` (reversible/read handlers), an interrupted
        ``pending`` row is reclaimed so resumes never wedge permanently.
        """
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute("BEGIN IMMEDIATE;")
            row = conn.execute(
                "SELECT * FROM step_executions WHERE effect_id = ?",
                (str(record["effect_id"]),),
            ).fetchone()
            if row is not None:
                existing = self._row_to_step_execution(row)
                is_committed = existing["committed"] and existing["postcondition_ok"]
                is_blocked_pending = block_pending and existing["status"] == "pending"
                if is_committed or is_blocked_pending:
                    conn.execute("ROLLBACK;")
                    return False, existing
            if not allow_claim:
                conn.execute("ROLLBACK;")
                return False, None
            conn.execute(
                """
                INSERT INTO step_executions (
                    effect_id, plan_id, step_id, handler, action,
                    pre_state_hash, post_state_hash, status,
                    committed, postcondition_ok, taint_flagged,
                    duration_ms, output_summary, output_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, NULL, 'pending', 0, 0, 0, 0, '', NULL, ?)
                ON CONFLICT(effect_id) DO UPDATE SET
                    pre_state_hash = excluded.pre_state_hash,
                    post_state_hash = NULL,
                    status = 'pending',
                    committed = 0,
                    postcondition_ok = 0,
                    taint_flagged = 0,
                    duration_ms = 0,
                    output_summary = '',
                    updated_at = excluded.updated_at
                """,
                (
                    str(record["effect_id"]),
                    str(record["plan_id"]),
                    str(record["step_id"]),
                    str(record["handler"]),
                    str(record["action"]),
                    record.get("pre_state_hash"),
                    str(record["updated_at"]),
                ),
            )
            conn.execute("COMMIT;")
            return True, None
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except Exception:
                pass
            raise
        finally:
            conn.close()

    def get_step_execution(self, effect_id: str) -> dict[str, Any] | None:
        """Look up a previously recorded step execution by effect_id."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM step_executions WHERE effect_id = ?",
                (effect_id,),
            ).fetchone()
            if not row:
                return None
            return self._row_to_step_execution(row)

    def get_handler_telemetry(self, window_limit: int = 200) -> dict[str, dict[str, Any]]:
        """Aggregate empirical per-handler telemetry from recent step_executions."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT handler, status, committed, postcondition_ok, taint_flagged,
                       duration_ms, output_summary, updated_at
                FROM step_executions
                WHERE status != 'pending'
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (window_limit,),
            ).fetchall()

        grouped: dict[str, list[Any]] = {}
        for row in rows:
            grouped.setdefault(row["handler"], []).append(row)

        telemetry: dict[str, dict[str, Any]] = {}
        for handler, items in grouped.items():
            total = len(items)
            successes = sum(1 for r in items if r["status"] == "success" and r["postcondition_ok"])
            failures = total - successes
            taint_blocks = sum(1 for r in items if r["taint_flagged"])
            durations = sorted(int(r["duration_ms"] or 0) for r in items)
            avg_ms = sum(durations) / total if total else 0.0
            p95_idx = min(len(durations) - 1, int(0.95 * (len(durations) - 1))) if durations else 0
            p95_ms = durations[p95_idx] if durations else 0
            recent_errors = [
                str(r["output_summary"])
                for r in items
                if r["status"] != "success" and r["output_summary"]
            ][:5]
            telemetry[handler] = {
                "total": total,
                "successes": successes,
                "failures": failures,
                "taint_blocks": taint_blocks,
                "success_rate": round(successes / total, 4) if total else 0.0,
                "avg_duration_ms": round(avg_ms, 1),
                "p95_duration_ms": p95_ms,
                "recent_errors": recent_errors,
            }
        return telemetry

    # ------------------------------------------------------------------
    # EDGAR Persistent Fact Ledger (arXiv:2612.05065v1)
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Local corpus (SQLite FTS5)
    # ------------------------------------------------------------------

    @staticmethod
    def _sanitize_fts_query(query: str) -> str:
        """Turn free text into a safe FTS5 MATCH expression.

        Every token is quoted so that punctuation and FTS operators in the
        query cannot reach the parser as syntax.
        """
        tokens = re.findall(r"\w+", query or "", flags=re.UNICODE)
        if not tokens:
            return ""
        return " OR ".join(f'"{tok}"' for tok in tokens)

    def upsert_local_document(
        self,
        root: str,
        path: str,
        kind: str,
        title: str,
        content: str,
        sha256: str,
    ) -> None:
        """Insert or replace one indexed document.

        Uses ON CONFLICT DO UPDATE so the FTS5 delete trigger fires and the
        index cannot keep stale rows for a changed document.
        """
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO local_documents (
                    path, root, kind, title, content, sha256, indexed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(path) DO UPDATE SET
                    root = excluded.root,
                    kind = excluded.kind,
                    title = excluded.title,
                    content = excluded.content,
                    sha256 = excluded.sha256,
                    indexed_at = excluded.indexed_at
                """,
                (str(path), str(root), str(kind), str(title), str(content), str(sha256), ts),
            )

    def delete_local_root(self, root: str) -> int:
        """Delete every document indexed under a root; returns rows removed."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM local_documents WHERE root = ?", (str(root),))
            return cur.rowcount or 0

    def prune_local_documents(self, root: str, keep_paths: set[str]) -> int:
        """Delete documents under ``root`` whose path is not in ``keep_paths``."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT path FROM local_documents WHERE root = ?",
                (str(root),),
            ).fetchall()
            stale = [row["path"] for row in rows if row["path"] not in keep_paths]
            if not stale:
                return 0
            placeholders = ",".join("?" for _ in stale)
            cur = conn.execute(
                f"DELETE FROM local_documents WHERE root = ? AND path IN ({placeholders})",
                [str(root), *stale],
            )
            return cur.rowcount or 0

    def list_local_roots(self) -> list[dict[str, Any]]:
        """List indexed roots with their document counts and last index time."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT root, COUNT(*) AS documents, MAX(indexed_at) AS last_indexed_at
                FROM local_documents
                GROUP BY root
                ORDER BY root
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def search_local_documents(
        self,
        query: str,
        *,
        limit: int = 10,
        root: str | None = None,
    ) -> list[dict[str, Any]]:
        """Search the local corpus with FTS5, ranked by bm25 (best first)."""
        match = self._sanitize_fts_query(query)
        if not match:
            return []

        sql = """
            SELECT d.path, d.root, d.kind, d.title, d.indexed_at,
                   snippet(local_documents_fts, 2, '[', ']', '...', 24) AS snippet,
                   bm25(local_documents_fts) AS bm25_score
            FROM local_documents_fts
            JOIN local_documents d ON d.rowid = local_documents_fts.rowid
            WHERE local_documents_fts MATCH ?
        """
        params: list[Any] = [match]
        if root is not None:
            sql += " AND d.root = ?"
            params.append(str(root))
        sql += " ORDER BY bm25(local_documents_fts) ASC LIMIT ?"
        params.append(int(limit))

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    def record_fact(
        self,
        plan_id: str,
        step_id: str,
        handler: str,
        fact_key: str,
        fact: Any,
        *,
        verified: bool = True,
        created_at: str | None = None,
    ) -> None:
        """Persist a verified observation to the EDGAR fact ledger."""
        ts = created_at or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO fact_ledger (
                    plan_id, step_id, handler, fact_key, fact_json, verified, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(plan_id),
                    str(step_id),
                    str(handler),
                    str(fact_key),
                    json.dumps(fact, default=str),
                    int(bool(verified)),
                    ts,
                ),
            )

    def load_facts(
        self,
        plan_id: str | None = None,
        *,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Load verified facts from the fact ledger (optionally filtered by plan_id)."""
        with self._connect() as conn:
            if plan_id is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM fact_ledger
                    WHERE plan_id = ?
                    ORDER BY id ASC
                    LIMIT ?
                    """,
                    (str(plan_id), limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM fact_ledger
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            results: list[dict[str, Any]] = []
            for row in rows:
                try:
                    parsed = json.loads(row["fact_json"])
                except Exception:
                    parsed = row["fact_json"]
                results.append({
                    "id": row["id"],
                    "plan_id": row["plan_id"],
                    "step_id": row["step_id"],
                    "handler": row["handler"],
                    "fact_key": row["fact_key"],
                    "fact": parsed,
                    "verified": bool(row["verified"]),
                    "created_at": row["created_at"],
                })
            return results

    # ------------------------------------------------------------------
    # Append-only Event Log (Blackboard)
    # ------------------------------------------------------------------

    def append_event(self, event_dict: dict[str, Any]) -> None:
        """Persist an event dictionary to the append-only events table."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO events (
                    id, timestamp, event_type, source_skill,
                    payload_json, causation_id, correlation_id, version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(event_dict["id"]),
                    str(event_dict["timestamp"]),
                    str(event_dict["event_type"]),
                    str(event_dict["source_skill"]),
                    json.dumps(event_dict.get("payload", {}), default=str),
                    event_dict.get("causation_id"),
                    event_dict.get("correlation_id"),
                    int(event_dict.get("version", 1)),
                ),
            )

    def query_events(
        self,
        *,
        event_type: str | None = None,
        source_skill: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Query recent events from the blackboard log (newest first)."""
        clauses: list[str] = []
        params: list[Any] = []
        if event_type:
            clauses.append("event_type = ?")
            params.append(event_type)
        if source_skill:
            clauses.append("source_skill = ?")
            params.append(source_skill)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT id, timestamp, event_type, source_skill,
                       payload_json, causation_id, correlation_id, version
                FROM events
                {where}
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
            return [
                {
                    "id": row["id"],
                    "timestamp": row["timestamp"],
                    "event_type": row["event_type"],
                    "source_skill": row["source_skill"],
                    "payload": json.loads(row["payload_json"] or "{}"),
                    "causation_id": row["causation_id"],
                    "correlation_id": row["correlation_id"],
                    "version": row["version"],
                }
                for row in rows
            ]


def publish_event(
    event: Any,
    *,
    membrane: Any | None = None,
    store: StateStore | None = None,
) -> bool:
    """Validate an Event against an optional Membrane and persist it to StateStore.

    Returns True if persisted, False if rejected by membrane or storage failed.
    """
    if membrane is None:
        from .membrane import get_membrane

        membrane = get_membrane(event.source_skill)
        if membrane is None:
            logger.warning(
                "No membrane for source_skill=%r; rejecting %s",
                event.source_skill,
                event.event_type,
            )
            return False

    if not membrane.validate_emission(event):
        logger.debug("Membrane %s rejected event %s", getattr(membrane, "name", "?"), event.event_type)
        return False

    try:
        target = store or StateStore.get_instance()
        target.append_event(event.to_dict())
        return True
    except Exception:
        logger.debug("Failed to persist event %s", getattr(event, "event_type", "?"), exc_info=True)
        return False
