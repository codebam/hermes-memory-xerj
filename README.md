# hermes-memory-xerj

XERJ agent-memory provider plugin for [Hermes Agent](https://github.com/NousResearch/hermes-agent).

Connects to a XERJ server's `/_memory/{namespace}` HTTP API using only the Python standard library (zero external runtime dependencies).

## Entry point

Registers `xerj` under the `hermes_agent.memory_providers` entry point group:

```toml
[project.entry-points."hermes_agent.memory_providers"]
xerj = "hermes_memory_xerj:register"
```

## Features

- Hybrid keyword + semantic recall via `POST /_memory/{namespace}/_recall`
- Background prefetch (`queue_prefetch`) with cached recall injection (`prefetch`) and `RecallStatus`
- Mirrors built-in memory tool writes (`add`/`replace`) to XERJ via `on_memory_write` on primary sessions
- Tools exposed to the agent:
  - `xerj_memory_search`
  - `xerj_memory_store`
  - `xerj_memory_forget`

## Configuration

Environment variables override `<hermes_home>/xerj_memory.json`:

| Variable | Default | Description |
| --- | --- | --- |
| `XERJ_URL` | `http://127.0.0.1:9210` | XERJ server base URL |
| `XERJ_MEMORY_NAMESPACE` | `default` | XERJ `/_memory` namespace |
| `XERJ_MEMORY_HYBRID` | `true` | Enable hybrid keyword + semantic ranking |
| `XERJ_MEMORY_LIMIT` | `6` | Default recalled entries per turn (1-50) |
| `XERJ_MEMORY_TIMEOUT` | `5.0` | HTTP request timeout in seconds |
| `XERJ_API_KEY` | unset | Optional bearer token |

## Usage

Install into Hermes's Python environment and activate:

```bash
hermes config set memory.provider xerj
```

## Disclosure

- **Network calls:** Each non-trivial user prompt (as a recall query), built-in memory tool write (`add`/`replace` on primary sessions), and explicit `xerj_memory_*` tool call is sent over HTTP(S) to the configured XERJ server at `XERJ_URL` (default `http://127.0.0.1:9210`).
- **Credentials:** If `XERJ_API_KEY` is set, it is read through `agent.secret_scope.get_secret` and sent as an `Authorization: Bearer` header only to `XERJ_URL`.
- **Background work:** Uses a daemon thread per turn for non-blocking prefetch; no persistent background daemon or self-updater is installed.
- **Dependencies:** Python standard library only; no third-party packages.
