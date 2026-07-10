# emily-loop

[![CI](https://github.com/supernavyl/emily-loop/actions/workflows/ci.yml/badge.svg)](https://github.com/supernavyl/emily-loop/actions/workflows/ci.yml)

An autonomous plan–execute–learn loop for local LLMs. Give it a goal; it plans the steps, executes them (with parallel dispatch of independent steps), records every failure in a searchable pattern database, and feeds those learned failure patterns back into the next plan — so it stops making the same mistake twice.

Built as the execution kernel for the Emily assistant project, but fully standalone.

## How it works

```
goal ──▶ Planner ──▶ Plan (steps + dependencies)
              ▲            │
              │            ▼
        FailureDB ◀── Executor ──▶ tools (shell, file, http, …)
        (SQLite+FTS5)      │
              ▲            ▼
              └──── retry / replan (bounded)
```

- **Planner** — asks the LLM for a step plan with explicit dependencies, validates the response shape before trusting it.
- **Executor** — runs steps through a tool registry; independent steps dispatch in parallel.
- **FailureDB** — SQLite + FTS5 store of failure patterns (trigger, root cause, prevention). Relevant past failures are retrieved by full-text search and injected into replanning prompts.
- **Checkpoints** — every run is resumable; state survives crashes.
- **Bounded autonomy** — retries, replans, replan depth, and replan cooldown are all hard-capped in config. The loop terminates; it does not wander.

## Install

Requires Python ≥ 3.11 and a local LLM server (Ollama by default).

```bash
uv sync            # or: pip install -e .
```

## Usage

```bash
emily-loop run "collect the sizes of every log file under /var/log into a report"
emily-loop status            # current plan, per-step state
emily-loop failures          # learned failure patterns (searchable)
emily-loop resume            # pick up an interrupted run from its checkpoint
```

Configuration lives in `config.yaml`:

```yaml
data_dir: ~/.emily-loop
llm:
  backend: ollama
  model: llama3.1:8b
  base_url: http://localhost:11434
limits:
  max_retries: 2
  max_replans: 3
  max_replan_depth: 2
  replan_cooldown_seconds: 30
```

## Tests

```bash
uv run pytest      # 53 tests: unit + integration, incl. parallel dispatch
```

## License

MIT
