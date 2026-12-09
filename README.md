# Cognitive Construct

![Pale Circuit Software — the four skills](docs/assets/designs/pale-circuit-boxes.png)

*Visual identity: [all five design directions](docs/designs.md) — Pale Circuit Software (primary), plus portraits and three alternative packaging sets.*

An **offline-first cognitive runtime** for skill-capable coding agents (Claude Code, Codex, omp, and similar harnesses). Four focused skills extend a frontier LLM with persistent associative memory, local/multi-source retrieval, symbolic argument validation, and calibrated executive agency — unified by a shared SQLite WAL state store (`~/.cognitive-construct/state.db`), FTS5 search, optional static `model2vec` embeddings, and pure-Python/NumPy mathematical engines. **Zero API keys and zero network access required for the entire local core.**

## Why Use It With a Frontier LLM?

Frontier models with built-in shell, grep, and file tools are already strong at reading code and reasoning over whatever fits in their current context window. Wrapping an LLM inside another LLM-calling prose CLI adds latency and loses to the host model.

**Cognitive Construct targets the specific failure modes where a frontier LLM alone reliably breaks — and every shipped engine is gated by falsification ablations against an unassisted host LLM:**

1. **Cross-session memory that leaps past surface keywords (`inland-empire` — `+91.7 pp` measured decision flip):**
   Flat keyword or cosine lookup suffers from surface-symptom mode collapse: when 5 stale notes match an error message and suggest the wrong tweak, a standard lookup returns those 5 decoys and hides the true root cause two graph hops away with zero shared tokens. `inland-empire surface` runs Personalized PageRank + Fast Greedy MAP DPP repulsion + Fiedler/Forman spectral bridge detection over your local memory graph in **~1.5–4 ms** offline. In a 48-session neutral ablation ([`docs/associative-field-ablation.md`](docs/associative-field-ablation.md)), legacy lookup left `gemini-4-neon` falling for decoy traps on `11/12` incidents (`1/12` solved); surfacing the associative field flipped it to **`12/12` solved (`0` traps)**.
2. **Calibrated skepticism & hard cross-session guardrails (`volition` — `+25.0 pp` caution lift, `0` added false refusals):**
   A fresh agent session cannot see historical tool failure rates in `state.db`, cannot tell a degraded or cold-start handler from a reliable one, and easily talks itself around informal rules. `volition` enforces persistent Bratman BDI commitments, 6-pass pre-flight + PrivacyFlow taint checks, Constitution Rule 5 raw-confidence gating, and a pure-NumPy **Epistemic/EFE Gate** (exponentially decayed Beta-Bernoulli handler posteriors, APS split-conformal handler sets, and `0.03 ms` discrete Expected Free Energy). In a 16-session ablation ([`docs/epistemic-gate-ablation.md`](docs/epistemic-gate-ablation.md)), surfacing calibrated reliability and cold-start uncertainty flipped overconfident execution on degraded/unverified mutations from `2/4` to **`4/4` cautious** while keeping **`4/4` decisive proceeds** on clear safe commands (`8–0–0` blind judge).
3. **Millisecond deterministic verification instead of burning thinking tokens (`rhetoric`, `volition`, `encyclopedia`):**
   Checking formal fallacies, qualifier overclaim, Dung grounded defense, AST symbol spans, unified diffs, FTS5 corpus ranking, and BDI commitment violations deterministically runs in **milliseconds at $0** with auditable JSON contracts (`20/20` rubric hits vs. `19/20` for an unassisted host LLM in [`docs/standalone-pivot-benchmark.md`](docs/standalone-pivot-benchmark.md)).
4. **Honest falsification-gated scope:**
   Subsystems that fail to beat an unassisted frontier LLM get cut rather than shipped as ceremony. The cloud/LLM `VoiceLayer` was deleted, and a small-graph dialectical preferred-extension solver was aborted after Gate 0 proved a frontier thinking model already scores `8/8` (`100%`) when an 11–15 node graph is in context ([`docs/dialectical-coherence-ablation.md`](docs/dialectical-coherence-ablation.md)).

## The Four Skills

<table>
  <tr>
    <td align="center" width="25%">
      <a href="encyclopedia/">
        <img src="docs/assets/designs/pale-circuit-encyclopedia.png" alt="Encyclopedia — Pale Circuit Software box art" width="200" /><br/>
        <strong>Encyclopedia (v3.0)</strong>
      </a>
    </td>
    <td align="center" width="25%">
      <a href="inland-empire/">
        <img src="docs/assets/designs/pale-circuit-inland-empire.png" alt="Inland Empire — Pale Circuit Software box art" width="200" /><br/>
        <strong>Inland Empire (v2.2)</strong>
      </a>
    </td>
    <td align="center" width="25%">
      <a href="rhetoric/">
        <img src="docs/assets/designs/pale-circuit-rhetoric.png" alt="Rhetoric — Pale Circuit Software box art" width="200" /><br/>
        <strong>Rhetoric (v5.0)</strong>
      </a>
    </td>
    <td align="center" width="25%">
      <a href="volition/">
        <img src="docs/assets/designs/pale-circuit-volition.png" alt="Volition — Pale Circuit Software box art" width="200" /><br/>
        <strong>Volition (v7.0)</strong>
      </a>
    </td>
  </tr>
</table>

| Skill | Role | Offline Local Core |
|-------|------|--------------------|
| [**Encyclopedia**](encyclopedia/) | Knowledge & corpus retrieval | QueryPipeline with RRF fusion, persistent SQLite circuit breakers, semantic cache, source profiling, and offline SQLite FTS5 `local_corpus` fallback (plus optional web/doc adapters) |
| [**Inland Empire**](inland-empire/) | Persistent subconscious memory | LibSQL/SQLite entity+relation graph + JSONL session notes, FTS5 `consult`, and offline **Associative Field Engine** (`surface`: PPR + Fast Greedy MAP DPP + Fiedler/Forman bridges + deterministic `impression`) |
| [**Rhetoric**](rhetoric/) | Symbolic argument verification | Deterministic 4-pass Toulmin validator (structural, inferential, Dung grounded defense, cross-reference integrity, qualifier calibration), audience-calibrated delivery strategy, and optional multi-provider `plan` |
| [**Volition**](volition/) | Executive agency & safety | RRF + APS split-conformal intent router, MuddleBench 2×2 completeness, **Epistemic/EFE Gate** (Beta-Bernoulli posteriors + discrete Expected Free Energy), CASEL 6-mode policy, 6-pass pre-flight (BDI commitments + PrivacyFlow), AST locator + diff previews, and EDGAR recovery |

### The Four Portraits

<table>
  <tr>
    <td align="center" width="25%">
      <a href="encyclopedia/">
        <img src="docs/assets/designs/portrait-encyclopedia.png" alt="Encyclopedia portrait" width="200" /><br/>
        <strong>Encyclopedia</strong>
      </a>
    </td>
    <td align="center" width="25%">
      <a href="inland-empire/">
        <img src="docs/assets/designs/portrait-inland-empire.png" alt="Inland Empire portrait" width="200" /><br/>
        <strong>Inland Empire</strong>
      </a>
    </td>
    <td align="center" width="25%">
      <a href="rhetoric/">
        <img src="docs/assets/designs/portrait-rhetoric.png" alt="Rhetoric portrait" width="200" /><br/>
        <strong>Rhetoric</strong>
      </a>
    </td>
    <td align="center" width="25%">
      <a href="volition/">
        <img src="docs/assets/designs/portrait-volition.png" alt="Volition portrait" width="200" /><br/>
        <strong>Volition</strong>
      </a>
    </td>
  </tr>
</table>

*Full framed gallery wall: [four-portraits.png](docs/assets/designs/four-portraits.png) · All packaging sets: [docs/designs.md](docs/designs.md).*

## Quick Start

```bash
# Clone
git clone https://github.com/Raudbjorn/cognitive-construct.git
cd cognitive-construct

# Every skill works offline with zero API keys — nothing to configure first.
# (Optional) configure keys to unlock external adapters (web search, hosted LLMs):
uv run scripts/setup.py

# Check what is configured, and what is only optional
uv run scripts/setup.py --status

# Test API connectivity
uv run scripts/setup.py --test

# Run unified test suite
pytest
```

## Architecture

```text
┌─────────────────────────────────────────────────────────────┐
│            Skill-Capable Host LLM (Orchestrator)            │
└───────────────────────────┬─────────────────────────────────┘
                            │
    ┌───────────────────────┼───────────────────────┬───────────────────────┐
    │                       │                       │                       │
┌───▼────┐           ┌──────▼──────┐         ┌──────▼──────┐         ┌──────▼──────┐
│  Ency- │           │   Inland    │         │  Rhetoric   │         │  Volition   │
│  clo-  │           │   Empire    │         │  (Toulmin)  │         │  (v7.0)     │
│  pedia │           │             │         │             │         │             │
└───┬────┘           └──────┬──────┘         └──────┬──────┘         └──────┬──────┘
    │                       │                       │                       │
FTS5 Local Corpus    LibSQL/SQLite Graph     4-Pass Symbolic         APS Conformal + EFE
QueryPipeline + RRF  Associative Field       Dung Grounded Defense   Beta Posteriors
Circuit Breakers     (PPR+DPP+Fiedler)       Audience Strategy       6-Pass Pre-Flight
Optional Web APIs    Session JSONL / Mem0    Optional Multi-LLM      AST Diffs + EDGAR
    │                       │                       │                       │
    └───────────────────────┴───────────┬───────────┴───────────────────────┘
                                        ▼
      shared/ (Associative Field · Model2Vec · RRF · QueryPipeline · SQLite StateStore)
```

## Configuration

Each skill supports its own `.env.local` file (with fallback to repo root `.env.local`). The setup wizard auto-detects existing API keys and helps configure missing ones.

### Key APIs

| Skill | Required (Offline Core) | Optional External Adapters |
|-------|-------------------------|----------------------------|
| **Encyclopedia** | None (`local_corpus` FTS5 offline) | Exa, Perplexity, Context7, Kagi, SearXNG |
| **Inland Empire** | None (local SQLite graph + Associative Field + JSONL) | Mem0 Cloud, remote LibSQL/Turso |
| **Rhetoric** | None (`validate` and `demo` offline) | OpenAI, OpenRouter, DeepSeek, or Ollama (for `plan` / analogy bridge) |
| **Volition** | None (routing, Epistemic/EFE gate, pre-flight, commitments, AST diffs offline) | OpenAI-compatible LLM (`query llm`), web search, Shodan (`--confirm` required) |

## Documentation

- [Standalone Pivot Benchmark](docs/standalone-pivot-benchmark.md) — 20-task & 12-task decisive offline benchmarks
- [Associative Field Ablation](docs/associative-field-ablation.md) — Rank #1 Gate 0 falsification (`+11/12` / `+91.7 pp`)
- [Dialectical Coherence Ablation](docs/dialectical-coherence-ablation.md) — Rank #2 Gate 0 falsification record (`0/8` flips; omitted)
- [Epistemic & EFE Gate Ablation](docs/epistemic-gate-ablation.md) — Rank #3 Gate 0 falsification (`+2/8` caution flips, `0/4` false refusals)
- [Visual Identity & Retro Box Art](docs/designs.md) — Pale Circuit Software and alternative packaging directions
- [Skills Reference](docs/skills-reference.md) — Core concepts and usage
- [Creating Skills](docs/creating-skills.md) — Build custom skills
- [MCP Conversion](docs/mcp-skill-conversion.md) — Wrap MCP servers as skills
- [Design Doc](docs/cognitive-construct-design.md) — Architecture details
- [Recommended Modern Backends](docs/recommended-backends.md) — Evaluated 2025–2026 ecosystem upgrades

## Setup Commands

```bash
# Interactive setup
uv run scripts/setup.py

# Show configuration status
uv run scripts/setup.py --status

# Test API connectivity
uv run scripts/setup.py --test

# Auto-detect and show environment variables
uv run scripts/setup.py --detect

# Export as shell commands
uv run scripts/setup.py --export
```

## Requirements

- Python >= 3.12
- [uv](https://github.com/astral-sh/uv) (recommended) or pip

## License

MIT
