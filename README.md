# hermes-memory-xerj

XERJ agent-memory provider plugin for [Hermes Agent](https://github.com/NousResearch/hermes-agent).

Connects to a XERJ server's `/_memory/{namespace}` HTTP API using only the Python standard library (zero external runtime dependencies).

## Requirements

- Hermes Agent **>= 0.21.6** (verified against the Hermes `v0.21.6` release: `agent.memory_provider.RecallStatus`, `spawn_context_thread`, `is_trivial_prompt`, and `agent.secret_scope.current_secret_scope` / `current_secret_scope_home` are present).
- Python >= 3.11.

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
- Profile isolation: each provider binds its endpoint, namespace, and scoped credential from `initialize()`
- Refuses HTTP redirects (all 3xx responses) before following them, so bearer credentials are never forwarded to another origin
- Tools exposed to the agent:
  - `xerj_memory_search`
  - `xerj_memory_store`
  - `xerj_memory_forget`

## Setup

Install the plugin and activate it:

```bash
hermes plugins install xerj
hermes config set memory.provider xerj
hermes memory setup xerj
hermes memory status
```

`hermes plugins install xerj` installs the catalog entry; `hermes plugins install codebam/hermes-memory-xerj` installs directly from this repository. `hermes memory setup xerj` writes the non-secret settings to the active profile's `xerj_memory.json` and saves `XERJ_API_KEY` to that profile's `.env` (when provided).

## Configuration

Settings live in the **active profile's** `<hermes_home>/xerj_memory.json` (for example `~/.hermes/xerj_memory.json` for the default profile, or `~/.hermes/profiles/<name>/xerj_memory.json` for a named profile). Process environment variables are **not** read for these settings and do not override profile configuration.

| Setting | Default | Description |
| --- | --- | --- |
| `url` | `http://127.0.0.1:9210` | XERJ server base URL for this profile |
| `namespace` | `hermes-<profile>` | XERJ `/_memory` namespace. An explicit value is used verbatim; setting the same value in multiple profiles intentionally shares that namespace. |
| `shared` | `false` | When `namespace` is blank and this is `true`, use the legacy shared `default` namespace across profiles (explicit opt-in). |
| `hybrid` | `true` | Enable hybrid keyword + semantic ranking |
| `limit` | `6` | Default recalled entries per turn (1-50) |
| `timeout` | `5.0` | HTTP request timeout in seconds |

### Credentials

`XERJ_API_KEY` is optional. When set, it is stored in the active profile's `.env` (for example via `hermes memory setup xerj`) and read **only** from Hermes's active profile secret scope during `initialize()`. The provider never reads `XERJ_API_KEY` (or any other setting) from the process environment as a fallback.

Fail-closed behavior:

- No active Hermes profile secret scope, a missing/unavailable secret-scope API, or a scope stamped for a different profile makes the provider unavailable with a reason instead of using ambient credentials.
- A scoped miss (the profile scope exists but has no `XERJ_API_KEY`) means no `Authorization` header is sent; process-environment keys are ignored.
- The scoped key is bound at `initialize()` and is not re-read from a later live scope on the same instance.

### Profile isolation and sharing

- **Endpoints:** `url` is loaded from each profile's own `xerj_memory.json`; setting it in one profile does not affect another.
- **Namespaces:** the default namespace is profile-scoped (`hermes-<profile>`, e.g. `hermes-alpha`). Two profiles do not share memory unless sharing is explicitly configured.
- **Explicit sharing:** set an identical `namespace` value in every profile that should share memory (for example `"namespace": "team"`), or set `"shared": true` with no `namespace` to use the legacy shared `default` namespace. Credentials and endpoints stay bound to each profile even when a namespace is shared.
- **Reinitialization and prefetch:** re-initializing an instance, switching sessions, or queuing a new prefetch clears cached recall blocks, recall status, and stale in-flight worker results. Old profile data cannot be returned or written into the new profile's cache.
- **Redirects:** every HTTP redirect is refused before `urllib` follows it; the configured URL is the only endpoint that receives the request and bearer token.

## Migration from 0.1.0

0.1.1 tightens profile isolation and raises the minimum Hermes version to `>=0.21.6`.

1. **Environment overrides removed.** 0.1.0 let process env vars (`XERJ_URL`, `XERJ_MEMORY_NAMESPACE`, `XERJ_MEMORY_HYBRID`, `XERJ_MEMORY_LIMIT`, `XERJ_MEMORY_TIMEOUT`) override `xerj_memory.json`, and read `XERJ_API_KEY` from `os.environ` when `agent.secret_scope` was unavailable. Move non-secret values from shell/service environment into each profile's `xerj_memory.json` (or re-run `hermes memory setup xerj` for each profile). Keep `XERJ_API_KEY` only in each profile's `.env`; remove it from process/service environment and from any shared launch environment.
2. **Default namespace changed.** 0.1.0 defaulted every profile to the shared namespace `default`. 0.1.1 defaults to `hermes-<profile>`, so existing entries in `default` are not visible by default. To keep using existing data, set `"namespace": "default"` (or `"shared": true`) in each profile that should keep sharing it; otherwise copy/migrate the old entries to the new per-profile namespaces on the XERJ server. Existing data is not automatically moved or deleted.
3. **Hermes version.** Upgrade Hermes Agent to 0.21.6 or newer before upgrading this plugin; older Hermes lacks the scoped secret API used for fail-closed credential resolution.

## Disclosure

- **Network calls:** Each non-trivial user prompt (as a recall query), built-in memory tool write (`add`/`replace` on primary sessions), and explicit `xerj_memory_*` tool call is sent over HTTP(S) to the configured XERJ endpoint at `url` (default `http://127.0.0.1:9210`), under the configured profile namespace. Recall sends the query text; store sends the text and any supplied metadata (with mirror provenance such as `source`, `target`, `action`, and `session_id`); forget sends the entry id.
- **What the server/network observes:** the XERJ server receives memory text, search queries, and entry ids over HTTP(S) (use HTTPS if the endpoint is not on a trusted local network). If `XERJ_API_KEY` is configured, it is sent as an `Authorization: Bearer` header only to the configured `url`; redirects are refused so the header is not forwarded elsewhere. The server can see your source IP address.
- **Storage and retention:** entries are stored on the configured XERJ server under the selected namespace; retention and backups are controlled by that server, not this plugin. Namespaces are profile-isolated by default; explicitly shared namespaces (`namespace` or `shared: true`) expose their entries to every profile configured for that namespace.
- **Credentials:** `XERJ_API_KEY` comes only from the active profile's Hermes secret scope during initialization and is never read from the process environment by this plugin. Missing scope/API fails closed.
- **Background work:** Uses a daemon thread per queued prefetch; no persistent background daemon, telemetry, or self-updater is installed by this plugin.
- **Dependencies:** Python standard library only; no third-party packages.
