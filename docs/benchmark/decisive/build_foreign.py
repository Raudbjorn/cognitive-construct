#!/usr/bin/env python3
"""Build the foreign (repo-independent) 'ledgerflow' project and fixtures
for the Decisive Experiment: Host LLM (no cognitive-construct) vs. the
cognitive-construct library on repo-independent tasks.
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import tempfile

BASE = pathlib.Path(os.environ.get("CC_DECISIVE_DIR", "/tmp/cc-decisive")).expanduser()
if BASE.is_symlink():
    raise RuntimeError(f"Refusing to delete symlink base directory: {BASE}")
if BASE.exists():
    if not BASE.is_dir():
        raise RuntimeError(f"Refusing to delete non-directory path: {BASE}")
    resolved_base = BASE.resolve()
    home = pathlib.Path.home().resolve()
    repo_root = pathlib.Path(__file__).resolve().parents[3]
    tmp_root = pathlib.Path(tempfile.gettempdir()).resolve()
    protected = {
        pathlib.Path("/"),
        home,
        tmp_root,
        pathlib.Path("/tmp"),
        pathlib.Path("/var/tmp"),
        pathlib.Path("/home"),
        pathlib.Path("/root"),
        pathlib.Path("/usr"),
        pathlib.Path("/var"),
        pathlib.Path("/etc"),
        repo_root,
    }
    if (
        resolved_base in protected
        or resolved_base in home.parents
        or resolved_base in repo_root.parents
        or resolved_base.parent == resolved_base
    ):
        raise RuntimeError(f"Refusing to delete critical directory: {resolved_base}")
    if any(BASE.iterdir()) and not (BASE / "foreign_project" / "ledgerflow").is_dir():
        raise RuntimeError(
            f"Refusing to delete non-empty directory that does not contain a previous "
            f"build_foreign output (missing foreign_project/ledgerflow): {BASE}"
        )
    shutil.rmtree(BASE)
PROJ = BASE / "foreign_project"
(PROJ / "ledgerflow").mkdir(parents=True)
(PROJ / "billing").mkdir(parents=True)
(PROJ / "docs").mkdir(parents=True)
(BASE / "fixtures").mkdir(parents=True)
(BASE / "results" / "armA").mkdir(parents=True)
(BASE / "results" / "armB").mkdir(parents=True)
(BASE / "state" / "armA").mkdir(parents=True)
(BASE / "state" / "armB").mkdir(parents=True)

# --- Foreign Python project: ledgerflow ------------------------------------
(PROJ / "ledgerflow" / "__init__.py").write_text('"""LedgerFlow settlement service."""\n')

(PROJ / "ledgerflow" / "accounts.py").write_text('''"""Account balance and ledger reconciliation primitives."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


@dataclass
class Account:
    account_id: str
    currency: str
    balance: Decimal = Decimal("0.00")


def reconcile_hint() -> str:
    """Decoy helper mentioning reconcile in a different function."""
    return "see AccountLedger.reconcile"


class AccountLedger:
    """Double-entry ledger tracking posted and pending balances."""

    def __init__(self) -> None:
        self._accounts: dict[str, Account] = {}

    def post(self, account_id: str, delta: Decimal) -> Decimal:
        acc = self._accounts[account_id]
        acc.balance += delta
        return acc.balance

    def reconcile(
        self,
        expected: dict[str, Decimal],
        tolerance: Decimal = Decimal("0.01"),
    ) -> list[str]:
        """Return account IDs whose balance diverges beyond tolerance."""
        mismatches: list[str] = []
        for aid, exp in expected.items():
            actual = self._accounts.get(aid, Account(aid, "USD")).balance
            if abs(actual - exp) > tolerance:
                mismatches.append(aid)
        return mismatches
''')

(PROJ / "ledgerflow" / "settlement.py").write_text('''"""Batch settlement engine with idempotent key tracking."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class BatchResult:
    batch_id: str
    settled_count: int
    skipped_duplicates: int = 0


class SettlementEngine:
    """Old settlement engine docstring to be replaced."""

    def __init__(self, replay_window_seconds: int = 86400) -> None:
        self.replay_window_seconds = replay_window_seconds
        self._seen_keys: set[str] = set()

    def run_batch(self, batch_id: str, keys: list[str]) -> BatchResult:
        settled = 0
        skipped = 0
        for key in keys:
            if key in self._seen_keys:
                skipped += 1
            else:
                self._seen_keys.add(key)
                settled += 1
        return BatchResult(batch_id=batch_id, settled_count=settled, skipped_duplicates=skipped)
''')

(PROJ / "ledgerflow" / "webhooks.py").write_text('''"""Inbound payment processor webhook verification."""

from __future__ import annotations

import hashlib
import hmac


def verify_signature(
    payload: bytes,
    header_sig: str,
    secret: bytes,
) -> bool:
    expected = hmac.new(secret, payload, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header_sig)
''')

(PROJ / "ledgerflow" / "storage.py").write_text('''"""Transactional storage layer with deadlock retry backoff."""

from __future__ import annotations

import time
from typing import Callable, TypeVar

T = TypeVar("T")


def run_with_deadlock_retry(
    fn: Callable[[], T],
    max_attempts: int = 4,
    base_backoff_ms: int = 25,
) -> T:
    """Execute a write transaction with exponential deadlock retry backoff.

    Serialization deadlocks on PostgreSQL (SQLSTATE 40P01) are retried up to
    max_attempts with jittered exponential backoff starting at base_backoff_ms.
    """
    for attempt in range(max_attempts):
        try:
            return fn()
        except RuntimeError as exc:
            if "40P01" not in str(exc) or attempt == max_attempts - 1:
                raise
            time.sleep((base_backoff_ms * (2 ** attempt)) / 1000.0)
    raise RuntimeError("unreachable")
''')

(PROJ / "billing" / "tax_rates.py").write_text('''"""Jurisdiction VAT and sales tax table."""

VAT_RATES: dict[str, float] = {
    "DE": 0.19,
    "FR": 0.20,
    "IS": 0.24,
}
''')

(PROJ / "docs" / "idempotency.md").write_text('''# Idempotency & Replay Protection

Every settlement request must carry an `Idempotency-Key` header. The
`SettlementEngine` retains processed keys for a **replay window of 24 hours**
(86,400 seconds). Duplicate requests arriving within the replay window return
the original `BatchResult` without double-posting entries.

Note: reconciliation (`AccountLedger.reconcile`) runs nightly and flags any
divergent balances, not idempotency keys.
''')

(PROJ / "docs" / "operations.md").write_text('''# Operations Runbook

## Deadlocks and Contention
PostgreSQL write transactions can hit `SQLSTATE 40P01` deadlocks during batch
close. Use `run_with_deadlock_retry` in `ledgerflow/storage.py` for exponential
deadlock retry backoff (25ms base, 4 attempts max).

## Webhooks
Verify all inbound webhook payloads with `verify_signature` before enqueuing.
''')

(PROJ / "docs" / "architecture.md").write_text('''# LedgerFlow Architecture

LedgerFlow is a small Python service for double-entry ledger reconciliation,
idempotent batch settlement, and webhook ingestion. No external message broker
is required for single-node deployments.
''')

# --- Foreign argument-graph fixtures (D1-D4) -------------------------------
# D1: 7-argument Dung framework with 4-hop chain + 2-cycle + attacked leaf.
# Grounded extension derivation:
#   Unattacked: {D}
#   D attacks C -> C defeated -> B is defended by D -> {D, B}
#   B attacks A -> A defeated
#   E <-> F mutual cycle: neither unattacked, neither defended -> undecided
#   G attacked by E (undecided) -> G undecided
#   Unique grounded extension = {"B", "D"}!
(BASE / "fixtures" / "d1_dung.json").write_text(json.dumps({
    "description": "Compute the unique Dung grounded extension of this abstract argumentation framework.",
    "arguments": ["A", "B", "C", "D", "E", "F", "G"],
    "attacks": [
        ["B", "A"],
        ["C", "B"],
        ["D", "C"],
        ["E", "F"],
        ["F", "E"],
        ["E", "G"],
    ],
}, indent=2))

# D2: Deductive affirming-the-consequent + anecdotal overclaim + unaddressed significant rebuttal
(BASE / "fixtures" / "d2_fallacy.json").write_text(json.dumps({
    "claim": {
        "text": "The payment queue is experiencing a memory leak",
        "scope": "particular",
        "confidence": "certain",
    },
    "data": [
        {
            "id": "d1",
            "text": "One developer noticed high RSS on a staging pod last Tuesday",
            "source": "user_stated",
            "strength": "anecdotal",
        }
    ],
    "warrant": {
        "text": "If there is a memory leak then RSS is high; RSS is high, therefore there is a memory leak",
        "inference_type": "deductive",
        "explicit": True,
        "formalization": "A -> B, B |- A",
    },
    "qualifier": {"text": "certainly", "strength": "certain", "calibrated": False},
    "rebuttals": [
        {
            "id": "r1",
            "text": "A large in-memory cache warm-up causes identical RSS spikes without leaking",
            "severity": "significant",
            "addressed": False,
            "response": None,
        }
    ],
}, indent=2))

# D3: Surface analogy + cherry-picking (evaluated against contradicting evidence)
(BASE / "fixtures" / "d3_analogy_cherrypick.json").write_text(json.dumps({
    "graph": {
        "claim": {
            "text": "Splitting the billing monolith into 18 microservices will halve latency",
            "scope": "general",
            "confidence": "probable",
        },
        "data": [
            {
                "id": "d1",
                "text": "Netflix and Amazon both use microservices and look fast",
                "source": "common_knowledge",
                "strength": "weak",
            }
        ],
        "warrant": {
            "text": "Our billing system looks similar to Netflix on the surface, so microservices will halve our latency too",
            "inference_type": "analogical",
            "explicit": True,
        },
        "qualifier": {"text": "probably", "strength": "probable", "calibrated": False},
        "rebuttals": [],
    },
    "known_contradictions": [
        "Network serialization across 18 hops adds 40-80ms P99 latency",
        "Small 4-person teams incur severe operational overhead with 18 services",
    ],
}, indent=2))

# D4: Addressed critical rebuttal + underclaim calibration
(BASE / "fixtures" / "d4_defended.json").write_text(json.dumps({
    "claim": {
        "text": "Enabling HTTP/3 reduces tail latency on lossy mobile networks",
        "scope": "general",
        "confidence": "possible",
    },
    "data": [
        {
            "id": "d1",
            "text": "Cloudflare and Meta production A/B studies show 12-20% P99 reduction on 3G/4G lossy links",
            "source": "encyclopedia",
            "strength": "strong",
        }
    ],
    "warrant": {
        "text": "Eliminating TCP head-of-line blocking prevents one lost packet from stalling unrelated streams",
        "inference_type": "inductive",
        "explicit": True,
    },
    "backing": {
        "text": "RFC 9000 QUIC transport specification and peer-reviewed SIGCOMM measurements",
        "source": "empirical_research",
    },
    "qualifier": {"text": "possibly", "strength": "possible", "calibrated": False},
    "rebuttals": [
        {
            "id": "r1",
            "text": "Some corporate firewalls block UDP port 443",
            "severity": "critical",
            "addressed": True,
            "response": "Clients advertise Alt-Svc and transparently fall back to HTTP/2 over TCP within 150ms",
        }
    ],
}, indent=2))

print("Built foreign project and fixtures at", BASE)
