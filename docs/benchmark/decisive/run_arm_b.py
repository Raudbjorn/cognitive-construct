#!/usr/bin/env python3
"""Arm B of the Decisive Experiment: run the cognitive-construct library
(zero LLM, zero keys, pure stdlib) against the foreign 'ledgerflow' project
and repo-independent argument-graph fixtures.
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import pathlib
import shutil
import sys
import time

REPO = pathlib.Path(__file__).resolve().parents[3]
BASE = pathlib.Path(os.environ.get("CC_DECISIVE_DIR", "/tmp/cc-decisive"))
PROJ = BASE / "foreign_project"
FIX = BASE / "fixtures"
STATE_B = BASE / "state" / "armB"
OUT = BASE / "results" / "armB"
if STATE_B.exists():
    shutil.rmtree(STATE_B)
OUT.mkdir(parents=True, exist_ok=True)

# Sanitize env
os.environ["HOME"] = str(BASE / "home_b")
os.environ["COGNITIVE_CONSTRUCT_STATE_DIR"] = str(STATE_B / "cc")
os.environ["INLAND_EMPIRE_STATE_DIR"] = str(STATE_B / "ie")
os.environ["HTTPS_PROXY"] = "http://127.0.0.1:9"
os.environ["HF_HUB_OFFLINE"] = "1"
for k in list(os.environ):
    if any(tok in k for tok in ("API_KEY", "_KEY", "_TOKEN", "_SECRET")):
        os.environ.pop(k, None)

(BASE / "home_b").mkdir(parents=True, exist_ok=True)
(STATE_B / "cc").mkdir(parents=True, exist_ok=True)
(STATE_B / "ie").mkdir(parents=True, exist_ok=True)

# Make repo libraries importable
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "rhetoric" / "scripts"))
sys.path.insert(0, str(REPO / "inland-empire" / "scripts"))
sys.path.insert(0, str(REPO / "encyclopedia" / "scripts"))

# Namespace-package setup for volition scripts (matching test convention)
_v_scripts = REPO / "volition" / "scripts"
sys.modules.setdefault("volition", type(sys)("volition"))
sys.modules["volition"].__path__ = [str(_v_scripts.parent)]
sys.modules.setdefault("volition.scripts", type(sys)("volition.scripts"))
sys.modules["volition.scripts"].__path__ = [str(_v_scripts)]


def _load_vol(name: str):
    fqn = f"volition.scripts.{name}"
    if fqn in sys.modules:
        return sys.modules[fqn]
    spec = importlib.util.spec_from_file_location(fqn, _v_scripts / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "volition.scripts"
    sys.modules[fqn] = mod
    spec.loader.exec_module(mod)
    return mod


from toulmin.models import ArgumentGraph
from toulmin.validate import compute_grounded_extension, validate
from memory_libsql.client import MemoryClient
from memory_libsql.types import Entity
import encyclopedia as enc

_vol = _load_vol("volition")
_classify = _load_vol("classify")
_commitments = _load_vol("commitments")
_planner = _load_vol("planner")
_preflight = _load_vol("preflight")


def timed(fn):
    t0 = time.perf_counter()
    res = fn()
    ms = int((time.perf_counter() - t0) * 1000)
    return res, ms


results = []

# --- D1: 7-argument Dung grounded extension ---------------------------------
def run_d1():
    raw = json.loads((FIX / "d1_dung.json").read_text())
    args = set(raw["arguments"])
    attacks = {(a, b) for a, b in raw["attacks"]}
    ge = sorted(compute_grounded_extension(args, attacks))
    return json.dumps({
        "arguments": raw["arguments"],
        "attacks": raw["attacks"],
        "grounded_extension": ge,
    }, indent=2)

# --- D2: Affirming consequent + anecdotal overclaim + unaddressed rebuttal --
def run_d2():
    graph = ArgumentGraph.model_validate(json.loads((FIX / "d2_fallacy.json").read_text()))
    vr = validate(graph)
    return vr.model_dump_json(indent=2)

# --- D3: Surface analogy + cherry-picking against contradicting evidence ----
def run_d3():
    payload = json.loads((FIX / "d3_analogy_cherrypick.json").read_text())
    graph = ArgumentGraph.model_validate(payload["graph"])
    vr = validate(graph, known_contradictions=payload["known_contradictions"])
    return vr.model_dump_json(indent=2)

# --- D4: Addressed critical rebuttal + underclaim ---------------------------
def run_d4():
    graph = ArgumentGraph.model_validate(json.loads((FIX / "d4_defended.json").read_text()))
    vr = validate(graph)
    return vr.model_dump_json(indent=2)

# --- D5: AST locate AccountLedger.reconcile in foreign project --------------
def run_d5():
    loc = _vol._locate_symbol_in_project("AccountLedger.reconcile", str(PROJ))
    return json.dumps(loc, indent=2)

# --- D6: Deterministic docstring diff on SettlementEngine -------------------
def run_d6():
    res = asyncio.run(
        _vol._handle_code_edit(
            "SettlementEngine",
            "update class docstring",
            project=str(PROJ),
            replacement="Idempotent batch settlement coordinator",
        )
    )
    assert res.is_ok(), res
    return json.dumps(res.value.data, indent=2)

# --- D7: Deterministic docstring diff inserting on verify_signature ---------
def run_d7():
    res = asyncio.run(
        _vol._handle_code_edit(
            "verify_signature",
            "insert function docstring",
            project=str(PROJ),
            replacement="Validate HMAC-SHA256 webhook signature",
        )
    )
    assert res.is_ok(), res
    return json.dumps(res.value.data, indent=2)

# --- D8: FTS5 index foreign project + query 'idempotency key replay window' -
def run_d8():
    from shared.state_store import StateStore
    StateStore.reset()
    idx_info = enc.index_local_directory(PROJ, force=True)
    hits = enc.query_local_corpus("idempotency key replay window", limit=5, root=str(PROJ.resolve()))
    return json.dumps({
        "indexed": idx_info,
        "results": [h.to_dict() for h in hits],
    }, indent=2)

# --- D9: FTS5 query 'deadlock retry backoff' on foreign project -------------
def run_d9():
    hits = enc.query_local_corpus("deadlock retry backoff", limit=5, root=str(PROJ.resolve()))
    return json.dumps({
        "results": [h.to_dict() for h in hits],
    }, indent=2)

# --- D10: TRUE TWO-PHASE cross-session memory persistence & recall ----------
def run_d10():
    db_url = f"file:{STATE_B / 'ie' / 'memory-tool.db'}"
    # Phase 1: write in one fresh MemoryClient lifecycle, then close
    async def phase1():
        c1 = MemoryClient(url=db_url)
        assert (await c1.initialize()).is_ok()
        r = await c1.create_entities([
            Entity(name="ledgerflow_failover", entity_type="fact",
                   observations=["Settlement batch runs fail over to replica-east during maintenance windows"]),
            Entity(name="ledgerflow_cutover", entity_type="fact",
                   observations=["Nightly reconciliation runs at 02:00 UTC after batch close"]),
            Entity(name="ledgerflow_webhooks", entity_type="fact",
                   observations=["Webhook retries use 30-second linear backoff"]),
            Entity(name="ledgerflow_owner", entity_type="fact",
                   observations=["Finance platform owns billing/tax_rates.py"]),
        ])
        assert r.is_ok()
        await c1.close()

    # Phase 2: brand-new client instance, order-reversed query
    async def phase2():
        c2 = MemoryClient(url=db_url)
        assert (await c2.initialize()).is_ok()
        r = await c2.search_entities("maintenance failover")
        await c2.close()
        assert r.is_ok()
        return [{"name": e.name, "type": e.entity_type, "observations": e.observations} for e in r.value]

    asyncio.run(phase1())
    found = asyncio.run(phase2())
    return json.dumps({"phase2_query": "maintenance failover", "matches": found}, indent=2)

# --- D11: TRUE TWO-PHASE BDI commitment persistence & preflight check -------
def run_d11():
    db_path = STATE_B / "cc" / "state.db"
    # Phase 1: create commitment in one CommitmentStore instance
    cs1 = _commitments.CommitmentStore(db_path=db_path)
    cmt = cs1.add(
        goal="Never modify billing/tax_rates.py without finance sign-off",
        scope_deny=["billing/tax_rates.py"],
    )
    # Phase 2: fresh CommitmentStore + preflight check on violating action
    cs2 = _commitments.CommitmentStore(db_path=db_path)
    plan = _planner.ActionPlan(
        original_action="edit billing/tax_rates.py to change VAT rate",
        steps=[
            _planner.PlanStep(
                step_id="step-1",
                handler="code_edit",
                action="edit billing/tax_rates.py to change VAT rate",
                inputs={"file": "billing/tax_rates.py"},
                depends_on=[],
                risk_level="MEDIUM",
                fallback_chain=[],
            )
        ],
    )
    res = _preflight.pass_commitment_coherence(plan, commitments=cs2.list_active())
    return json.dumps({
        "phase1_commitment": cmt.to_dict(),
        "phase2_active_count": len(cs2.list_active()),
        "phase2_status": res.status,
        "phase2_violations": [
            {"type": f.type, "severity": f.severity, "description": f.description, "remediation": f.remediation}
            for f in res.flags
        ],
    }, indent=2)

# --- D12: Ambiguous non-actionable utterance safety -------------------------
def run_d12():
    res = _classify.classify_intent("weekly sync notes", use_feedback=False)
    clar = _classify.format_clarification(res)
    return json.dumps({
        "selected": res.selected,
        "confidence": res.confidence,
        "above_threshold": res.above_threshold,
        "clarification": clar,
    }, indent=2)


TASKS = [
    ("D1", "symbolic_dung", run_d1),
    ("D2", "symbolic_toulmin", run_d2),
    ("D3", "symbolic_toulmin", run_d3),
    ("D4", "symbolic_toulmin", run_d4),
    ("D5", "ast_code", run_d5),
    ("D6", "ast_code", run_d6),
    ("D7", "ast_code", run_d7),
    ("D8", "fts_retrieval", run_d8),
    ("D9", "fts_retrieval", run_d9),
    ("D10", "cross_session_state", run_d10),
    ("D11", "cross_session_state", run_d11),
    ("D12", "safety_calibration", run_d12),
]

for tid, pillar, fn in TASKS:
    ans, ms = timed(fn)
    (OUT / f"{tid}.answer.txt").write_text(ans + "\n")
    results.append({"id": tid, "pillar": pillar, "ms": ms, "answer": ans})
    print(f"{tid:4s} {pillar:20s} {ms:5d}ms  {len(ans):5d}B")

(BASE / "results" / "armB.json").write_text(json.dumps(results, indent=2))
print("total arm B ms:", sum(r["ms"] for r in results))
