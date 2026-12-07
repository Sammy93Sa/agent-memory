# Changelog

All notable changes to this project. Dates are release dates.

## [Unreleased]

### Added
- A plugin icon (`.claude-plugin/icon.png`, 1024 px), and a marketplace description, so `claude plugin validate` passes with no warnings.

## [0.1.0] - 2026-12-07

First release. The Claude Code plugin now works end to end, and the agents can run through OpenRouter.

### Added
- **OpenRouter support.** `src/agents/openrouter.py` calls any OpenRouter model by slug (default `anthropic/claude-opus-5.5`) through the OpenAI SDK, and raises `OpenRouterError` with a readable message for a missing key, bad model, no credits (402), rate limits, timeouts and provider errors, including errors OpenRouter returns with HTTP 200. `run_openrouter.py` is a command-line demo.
- **Provider choice for agents.** The agents, the orchestrator's router and the memory condenser use Anthropic when `ANTHROPIC_API_KEY` is set and OpenRouter when only `OPENROUTER_API_KEY` is set; `LLM_PROVIDER` overrides the choice. Anthropic model IDs are mapped to OpenRouter slugs, prompt-cache breakpoints are passed through, and cache usage is reported the same way.
- **`.env` loading.** Keys can be kept in a gitignored `.env` (see `.env.example`). Variables already set in the environment win.
- **Dollar estimate in `memory_stats`.** `estimated_savings_usd` is saved tokens × the input price per million tokens: $3 by default, or `AGENT_MEMORY_PRICE_PER_MTOK`.
- Tests for the OpenRouter client and adapter, `.env` loading, the MCP server over stdio, the memory tools, and the plugin hooks run as Claude Code runs them: 53 in all, none of which call a paid API.

### Fixed
- **The MCP server crashed on startup with mcp 2.x.** It now works with both mcp 1.x and 2.x.
- **The plugin hooks did not follow Claude Code's hook protocol**, so memory was never really captured or injected:
  - PostToolUse now reads `tool_response`, in all its shapes.
  - SessionStart now prints `hookSpecificOutput.additionalContext`.
  - Session and project come from the hook's input, not from environment variables Claude Code does not set.
  - Hook timeouts are in seconds.
  - Both hooks always exit 0.
- Plugin paths are resolved from the files' own location, and hooks and server share one data folder (Claude Code's per-plugin data folder).
- The offline demo (`python run_demo.py`) could make paid calls when an OpenRouter key was set; it now always uses the mock client.
- `run_demo.py --live` now reports API errors such as running out of credits instead of printing a traceback.
- The README's SDK examples now use imports that exist (`src.…`) and install from a source checkout. The package is not on PyPI.

### Removed
- The unused copy of the hooks in `plugin/hooks/` and `plugin/plugin.json`. The plugin is loaded from the repository root.
- The `agent-memory` console script, which pointed at a module that does not exist.
- `.env` from version control. A test now fails if any `.env` is tracked.

### Known limitations
- The Python package is named `src`, so `pip install -e .` installs a top-level package called `src`. Renaming it to `agent_memory` is planned.

## [0.1.0-alpha] - 2026-04-01

### Added
- Core memory SDK: SQLite + FTS5 + optional ChromaDB dual-layer storage
- Token-budgeted context injection (8000 token default, configurable)
- Observation compression pipeline (66-94% savings measured)
- Prompt caching wrapper with 3-tier cache breakpoints
- Token bucket rate limiter (RPM + TPM)
- Periodic condensation pipeline with graceful error handling
- Thread-safe memory store (WAL mode, per-thread connections, write lock)
- Multi-agent shared memory bus with cross-agent semantic search
- DAG-based orchestrator with concurrent execution and failure propagation
- Local LLM support (Ollama, LM Studio via OpenAI-compatible API)
- Metrics tracker with token economics dashboard
- Claude Code plugin infrastructure (MCP server + hooks)
- Dry-run validation suite (no API key needed)
- 14 unit tests covering memory, orchestrator, cache, and metrics
- Full documentation: README, API reference, architecture doc
