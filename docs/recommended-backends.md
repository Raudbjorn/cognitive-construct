# Recommended Modern Backends (2025–2026)

As part of trimming ~13 MB of unwired legacy vendored packages (`skill-search`, `serena`, `anime-mori`, `mcp-server-openai`, `mcp`, `memory_graph`, `gitingest`), we evaluated newer, lighter, higher-leverage tools that better fit each Cognitive Construct skill.

## 📚 Encyclopedia (Knowledge Retrieval)

| Candidate | Why It Fits Better | Replaces / Complements |
|---|---|---|
| **[Parallel.ai](https://parallel.ai)** (`mcp.parallel.ai`) | ~200ms–1s agent-native search returning compressed, LLM-ready excerpts (~$1/1K queries) with a hosted MCP endpoint. | Complements Exa/Perplexity for low-latency multi-source RRF fusion. |
| **[Firecrawl](https://firecrawl.dev)** | Unified live search + deep JS-rendered site crawling to clean Markdown, with a native MCP server. | Replaces brittle `gitingest.com` plain-text scraping for docs/repos. |
| **[Jina Reader](https://jina.ai/reader)** (`r.jina.ai/<url>`) | Zero-setup URL-to-Markdown extraction for targeted page reads without heavy headless browser dependencies. | Lightweight companion for `lookup` / URL queries. |
| **[Graphify](https://github.com)** / **Tree-sitter** | Pure-Python Tree-sitter codebase knowledge graph builder (multi-language + docs + SQL) without heavy Rust/TS build chains. | Lighter replacement for unwired `anime-mori`. |

## 🧠 Inland Empire (Subconscious Memory)

| Candidate | Why It Fits Better | Replaces / Complements |
|---|---|---|
| **[`sqlite-vec`](https://github.com/asg017/sqlite-vec)** | Brings SIMD vector similarity directly into a single local SQLite `.db` file — pairs naturally with `shared/embeddings.py` (Model2Vec) and `shared/state_store.py`. | Eliminates needing cloud Mem0 or a separate vector daemon for semantic `surface`. |
| **[Graphiti (by Zep)](https://github.com/getzep/graphiti)** | Bi-temporal knowledge graph tracking *when* facts were true vs superseded, enabling contradiction resolution and temporal recall. | Upgrades flat `memory_libsql` entities with temporal validity windows. |
| **[Cognee](https://github.com/topoteretes/cognee)** / **[Letta](https://github.com/letta-ai/letta)** | Local-first graph+vector ingestion (Cognee) and OS-style self-editing core/archival memory paging (Letta). | Next-generation upgrades for long-horizon associative memory. |

## 💭 Rhetoric (Symbolic Argumentation & Verification)

| Candidate | Why It Fits Better | Replaces / Complements |
|---|---|---|
| **[Z3 Theorem Prover (`z3-solver`)](https://github.com/Z3Prover/z3)** | Compiles Toulmin deductive premises + `Not(claim)` into SMT constraints; proves validity (`unsat`) or produces concrete counterexample models (`sat`). | Replaces regex-only syllogism matching in `toulmin/validate.py` Pass 2. |
| **[NetworkX](https://networkx.org)** / **PyReason** | Graph-level dependency & probabilistic logic checking for multi-claim argument trees and enthymeme chains. | Extends single-graph Toulmin validation to multi-step discourse graphs. |

## ⚡ Volition (Executive Agency & Code Editing)

| Candidate | Why It Fits Better | Replaces / Complements |
|---|---|---|
| **[`ast-grep`](https://ast-grep.github.io)** (`ast-grep-py` / `sg`) | Fast, syntax-aware structural code search & rewrite across 20+ languages via Tree-sitter patterns — zero language-server startup overhead. | Clean, tiny replacement for the 4.6 MB unwired `serena` vendored directory. |
| **[Riza](https://riza.io)** / **[YepCode](https://yepcode.io)** MCP Sandboxes | Isolated Python/JS execution sandboxes for safely testing patches and linters before touching host files. | Adds verifiable dry-run execution to Volition's pre-flight/executor pipeline. |
