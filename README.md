# Cognitive Construct
![Pale Circuit Software — the four skills](docs/assets/designs/pale-circuit-boxes.png)

*Visual identity: [all five design directions](docs/designs.md) — Pale Circuit Software (primary), plus portraits and three alternative packaging sets.*

Four cognitive skills that extend Claude with knowledge retrieval, persistent subconscious memory, symbolic argumentation, and executive agency — unified by a persistent SQLite WAL state store (`~/.cognitive-construct/state.db`) and lightweight local Model2Vec embeddings.

## Skills

| Skill | Version | Description |
|-------|---------|-------------|
| [**Encyclopedia**](encyclopedia/) | v3.0 | Multi-source knowledge retrieval with QueryPipeline, RRF fusion, persistent circuit breakers, semantic cache, and source profiling |
| [**Inland Empire**](inland-empire/) | v2.2 | Unified subconscious memory (LibSQL/SQLite graph with relations, Mem0 cloud, JSONL session) with deterministic offline Associative Field Engine (`PPR + DPP + Fiedler/Forman`) |
| [**Rhetoric**](rhetoric/) | v5.0 | Toulmin argumentation engine with 4 deterministic symbolic validation passes, audience-calibrated delivery strategies, JSON CLI output, and multi-provider LLM support |
| [**Volition**](volition/) | v6.0 | Executive agency pipeline with confidence-gated intent classification, DAG planning, 4-pass pre-flight validation, AST symbol location, LLM consultation, and rate-limited Shodan queries |

## Quick Start

```bash
# Clone
git clone https://github.com/Raudbjorn/cognitive-construct.git
cd cognitive-construct

# Every skill works offline with zero API keys — nothing to configure first.
# (Optional) configure keys to unlock the external adapters (web search, hosted LLMs):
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
┌─────────────────────────────────────────────────────────┐
│                    Claude Code                          │
│                  (Orchestrator)                         │
└───────────────────────┬─────────────────────────────────┘
                        │
    ┌───────────────────┼───────────────────┬───────────────────┐
    │                   │                   │                   │
┌───▼───┐         ┌─────▼─────┐       ┌─────▼─────┐       ┌─────▼─────┐
│ 📚    │         │    🧠     │       │    💭     │       │    ⚡     │
│ Ency- │         │  Inland   │       │ Rhetoric  │       │ Volition  │
│ clo-  │         │  Empire   │       │ (Toulmin) │       │           │
│ pedia │         │           │       │           │       │           │
└───┬───┘         └─────┬─────┘       └─────┬─────┘       └─────┬─────┘
    │                   │                   │                   │
Context7            LibSQL/SQLite       4-Pass Symbolic     AST Locator
Exa / Perplexity    Mem0 Cloud          Validation          Cross-LLM
Kagi / SearXNG      Session JSONL       Audience Strategy   Web Search
FTS5 Local Corpus   Voice (OpenAI-ok)   Multi-LLM + Bridge  Shodan (gated)
    │                   │                   │                   │
    └───────────────────┴─────────┬─────────┴───────────────────┘
                                  ▼
           shared/ (Model2Vec · RRF · QueryPipeline · SQLite StateStore)
```

## Configuration

Each skill supports its own `.env.local` file (with fallback to repo root `.env.local`). The setup wizard auto-detects existing API keys and helps configure missing ones.

### Key APIs

| Skill | Required | Optional |
|-------|----------|----------|
| **Encyclopedia** | Exa or Perplexity (for `search`/`lookup`) | Context7, Kagi, SearXNG, local corpus (offline) |
| **Inland Empire** | (none — local SQLite + JSONL out of the box) | Mem0, LibSQL remote, OpenAI / Ollama (Voice) |
| **Rhetoric** | (none for `validate`/`demo`; 1 LLM key for `plan`) | OpenAI, OpenRouter, DeepSeek, Ollama, Inception/Mercury |
| **Volition** | 1+ LLM key (for `act`/`query llm`) | Shodan (`--confirm` required) |

## Documentation

- [Skills Reference](docs/skills-reference.md) - Core concepts and usage
- [Creating Skills](docs/creating-skills.md) - Build custom skills
- [MCP Conversion](docs/mcp-skill-conversion.md) - Wrap MCP servers as skills
- [Design Doc](docs/cognitive-construct-design.md) - Architecture details
- [Recommended Modern Backends](docs/recommended-backends.md) - Evaluated 2025–2026 ecosystem upgrades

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
