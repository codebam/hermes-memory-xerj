"""XERJ memory provider plugin for Hermes Agent.

Connects to a XERJ server's ``/_memory/{namespace}`` HTTP API using only the
Python standard library. Zero external dependencies.

Discovery: placed at ``$HERMES_HOME/plugins/xerj/`` and activated with
``hermes config set memory.provider xerj``.

Configuration is read from the active profile's
``<hermes_home>/xerj_memory.json`` (no process-environment overrides):

- ``url``       (default: ``http://127.0.0.1:9210``)
- ``namespace`` (default: profile-scoped ``hermes-<profile>``; explicit value
  may be shared across profiles when deliberately configured the same)
- ``shared``    (default: ``false``; opt into the legacy shared ``default``
  namespace when ``namespace`` is unset)
- ``hybrid``    (default: ``true``)
- ``limit``     (default: ``6``)
- ``timeout``   (default: ``5.0``)

The optional ``XERJ_API_KEY`` credential is read only from the active Hermes
profile's scoped secret mapping during ``initialize()``. Missing scope, missing
secret-scope API, or a scope stamped for another profile fails closed; this
provider never falls back to ``os.environ``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Optional

from agent.memory_provider import (
    MemoryProvider,
    RecallStatus,
    is_trivial_prompt,
    spawn_context_thread,
)

try:
    from agent.secret_scope import (
        current_secret_scope as _current_secret_scope,
        current_secret_scope_home as _current_secret_scope_home,
    )
    _SECRET_SCOPE_IMPORT_ERROR = ""
except Exception as exc:  # pragma: no cover - Hermes without the scoped secret API
    _current_secret_scope = None
    _current_secret_scope_home = None
    _SECRET_SCOPE_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

logger = logging.getLogger(__name__)

DEFAULT_URL = "http://127.0.0.1:9210"
DEFAULT_SHARED_NAMESPACE = "default"
PROFILE_NAMESPACE_PREFIX = "hermes-"
DEFAULT_LIMIT = 6
DEFAULT_TIMEOUT = 5.0
CONFIG_FILENAME = "xerj_memory.json"
INDICATOR_GLYPH = "🔎"
_PROFILE_SLUG_RE = re.compile(r"[^a-z0-9._-]+")

_SYSTEM_PROMPT_BLOCK = (
    "Long-term memory is backed by XERJ (`/_memory`). "
    "Use `xerj_memory_search` to recall durable facts, preferences, and decisions; "
    "`xerj_memory_store` to save new durable facts (check before storing to avoid duplicates); "
    "and `xerj_memory_forget` to remove an obsolete entry by id."
)


def _parse_bool(value: Any, default: bool = True) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    s = str(value).strip().lower()
    if s in {"1", "true", "yes", "on"}:
        return True
    if s in {"0", "false", "no", "off"}:
        return False
    return default


def _parse_int(value: Any, default: int, minimum: int = 1, maximum: int = 50) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, n))


def _parse_float(value: Any, default: float, minimum: float = 0.5, maximum: float = 60.0) -> float:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, f))


def _home_key(value: str) -> str:
    if not value:
        return ""
    try:
        return str(Path(value).expanduser().resolve(strict=False))
    except (OSError, RuntimeError):
        return str(value)


def _profile_slug(agent_identity: str, hermes_home: str) -> str:
    """Stable, URL-safe profile key for the default namespace."""
    raw = (agent_identity or "").strip()
    if not raw and hermes_home:
        name = Path(hermes_home).name
        raw = "default" if name in {".hermes", "hermes"} else name
    slug = _PROFILE_SLUG_RE.sub("-", raw.lower()).strip("-._")
    if slug:
        return slug
    if hermes_home:
        digest = hashlib.sha256(_home_key(hermes_home).encode("utf-8")).hexdigest()[:8]
        return f"profile-{digest}"
    return "profile"


def _read_scoped_api_key(hermes_home: str) -> tuple[str, str]:
    """Return ``(api_key, error)`` from the active profile's secret scope only.

    A missing secret-scope API, missing active scope, or a scope stamped for a
    different profile is an error (fail closed). A scoped miss returns no key
    (the credential is optional) and never falls back to ``os.environ``.
    """
    if _SECRET_SCOPE_IMPORT_ERROR or not callable(_current_secret_scope):
        detail = _SECRET_SCOPE_IMPORT_ERROR or "agent.secret_scope API unavailable"
        return (
            "",
            f"Hermes secret scope API is unavailable ({detail}); refusing ambient credentials.",
        )
    try:
        scope = _current_secret_scope()
        scope_home = _current_secret_scope_home() if callable(_current_secret_scope_home) else None
    except Exception as exc:
        return "", f"Hermes secret scope is unavailable: {type(exc).__name__}: {exc}"
    if scope is None:
        return "", "No active Hermes profile secret scope; refusing ambient credentials."
    if scope_home and hermes_home and _home_key(scope_home) != _home_key(hermes_home):
        return "", "Active Hermes secret scope belongs to a different profile."
    try:
        raw = scope.get("XERJ_API_KEY")
    except Exception as exc:
        return "", f"Hermes secret scope is unreadable: {type(exc).__name__}: {exc}"
    if raw is None:
        return "", ""
    return str(raw).strip(), ""


def _load_native_config(hermes_home: str) -> dict[str, Any]:
    if not hermes_home:
        return {}
    path = Path(hermes_home) / CONFIG_FILENAME
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to read %s: %s", path, exc)
        return {}


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse every redirect before urllib follows it (no header forwarding)."""

    def _refuse_redirect(self, req, fp, code, msg, headers):  # noqa: ARG002
        location = ""
        try:
            location = headers.get("Location") or headers.get("URI") or ""
        except Exception:
            location = ""
        try:
            fp.close()
        except Exception:
            pass
        target = str(location).strip()
        suffix = f" to {target[:200]}" if target else ""
        raise RuntimeError(f"XERJ redirect refused: HTTP {code}{suffix}")

    http_error_301 = _refuse_redirect
    http_error_302 = _refuse_redirect
    http_error_303 = _refuse_redirect
    http_error_307 = _refuse_redirect
    http_error_308 = _refuse_redirect


class _XerjClient:
    """Minimal stdlib HTTP client for XERJ ``/_memory/{namespace}``."""

    def __init__(self, url: str, namespace: str, timeout: float = DEFAULT_TIMEOUT, api_key: str = "") -> None:
        self.url = url.rstrip("/")
        self.namespace = namespace
        self.timeout = timeout
        self.api_key = api_key
        self._opener = urllib.request.build_opener(_NoRedirectHandler())

    def _base_path(self) -> str:
        return f"{self.url}/_memory/{urllib.parse.quote(self.namespace, safe='')}"

    def _request(self, method: str, url: str, payload: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        headers = {"Accept": "application/json"}
        data: Optional[bytes] = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                body = ""
            raise RuntimeError(f"XERJ HTTP {exc.code}: {body[:300]}") from exc
        except RuntimeError:
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(f"XERJ connection error: {exc}") from exc

    def recall(self, query: str, *, k: int = DEFAULT_LIMIT, hybrid: bool = True) -> list[dict[str, Any]]:
        body = self._request(
            "POST",
            f"{self._base_path()}/_recall",
            {"query": query, "k": k, "hybrid": hybrid},
        )
        hits = body.get("hits")
        return hits if isinstance(hits, list) else []

    def store(self, text: str, metadata: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"text": text}
        if metadata:
            payload["metadata"] = metadata
        return self._request("POST", self._base_path(), payload)

    def forget(self, entry_id: str) -> dict[str, Any]:
        safe_id = urllib.parse.quote(entry_id, safe="")
        return self._request("DELETE", f"{self._base_path()}/{safe_id}")


class XerjMemoryProvider(MemoryProvider):
    """Hermes MemoryProvider backed by XERJ ``/_memory/{namespace}``."""

    def __init__(self) -> None:
        self._hermes_home: str = ""
        self._profile_identity: str = ""
        self._profile_slug: str = ""
        self._session_id: str = ""
        self._agent_context: str = "primary"
        self._url: str = DEFAULT_URL
        self._namespace: str = ""
        self._hybrid: bool = True
        self._limit: int = DEFAULT_LIMIT
        self._timeout: float = DEFAULT_TIMEOUT
        self._api_key: str = ""
        self._client: Optional[_XerjClient] = None
        self._availability_error: str = ""

        self._lock = threading.Lock()
        self._cached_query: str = ""
        self._cached_block: str = ""
        self._cached_count: int = 0
        self._last_status: Optional[RecallStatus] = None
        self._prefetch_thread: Optional[threading.Thread] = None
        self._generation: int = 0
        self._prefetch_seq: int = 0

    @property
    def name(self) -> str:
        return "xerj"

    def _valid_url(self, url: str) -> bool:
        parsed = urllib.parse.urlparse(url)
        return parsed.scheme in {"http", "https"} and bool(parsed.netloc)

    def is_available(self) -> bool:
        if self._availability_error:
            return False
        return self._valid_url(self._url)

    def unavailable_reason(self) -> str:
        if self._availability_error:
            return self._availability_error
        if not self._valid_url(self._url):
            return (
                f"Invalid XERJ URL: {self._url!r}. Set 'url' in {CONFIG_FILENAME} for this "
                f"Hermes profile to an http(s) URL (e.g. {DEFAULT_URL})."
            )
        return ""

    def _load_effective_config(self, hermes_home: str, agent_identity: str) -> str:
        native = _load_native_config(hermes_home)
        self._url = str(native.get("url") or "").strip() or DEFAULT_URL
        configured_namespace = str(native.get("namespace") or "").strip()
        shared = _parse_bool(native.get("shared"), False)
        self._profile_slug = _profile_slug(agent_identity, hermes_home)
        if configured_namespace:
            self._namespace = configured_namespace
        elif shared:
            self._namespace = DEFAULT_SHARED_NAMESPACE
        else:
            self._namespace = f"{PROFILE_NAMESPACE_PREFIX}{self._profile_slug}"
        self._hybrid = _parse_bool(native.get("hybrid"), True)
        self._limit = _parse_int(native.get("limit"), DEFAULT_LIMIT)
        self._timeout = _parse_float(native.get("timeout"), DEFAULT_TIMEOUT)
        api_key, secret_error = _read_scoped_api_key(hermes_home)
        self._api_key = api_key
        return secret_error

    def initialize(self, session_id: str, **kwargs: Any) -> None:
        hermes_home = str(kwargs.get("hermes_home") or "")
        agent_identity = str(kwargs.get("agent_identity") or "")
        agent_context = str(kwargs.get("agent_context") or "primary")

        with self._lock:
            self._generation += 1
            self._prefetch_seq += 1
            self._prefetch_thread = None
            self._cached_query = ""
            self._cached_block = ""
            self._cached_count = 0
            self._last_status = None

        self._session_id = session_id or ""
        self._hermes_home = hermes_home
        self._profile_identity = agent_identity
        self._agent_context = agent_context
        self._availability_error = ""
        self._client = None
        self._api_key = ""
        self._url = DEFAULT_URL
        self._namespace = ""

        if not hermes_home:
            self._availability_error = (
                "hermes_home was not provided; refusing to bind XERJ memory outside a Hermes profile."
            )
            return
        try:
            secret_error = self._load_effective_config(hermes_home, agent_identity)
        except Exception as exc:
            self._availability_error = (
                f"Failed to load XERJ profile configuration: {type(exc).__name__}: {exc}"
            )
            return
        if secret_error:
            self._availability_error = secret_error
            self._client = None
            return
        if not self._valid_url(self._url):
            self._client = None
            return
        self._client = _XerjClient(
            url=self._url,
            namespace=self._namespace,
            timeout=self._timeout,
            api_key=self._api_key,
        )

    def system_prompt_block(self) -> str:
        return _SYSTEM_PROMPT_BLOCK

    def _format_hits(self, hits: list[dict[str, Any]], namespace: Optional[str] = None) -> str:
        if not hits:
            return ""
        active_namespace = self._namespace if namespace is None else namespace
        lines = [f"[XERJ memory recall — namespace '{active_namespace}']"]
        for hit in hits:
            text = str(hit.get("text") or "").strip()
            if not text:
                continue
            entry_id = str(hit.get("id") or "")
            if entry_id:
                lines.append(f"- ({entry_id}) {text}")
            else:
                lines.append(f"- {text}")
        return "\n".join(lines) if len(lines) > 1 else ""

    def _run_recall(
        self,
        query: str,
        *,
        client: Optional[_XerjClient] = None,
        namespace: Optional[str] = None,
        limit: Optional[int] = None,
        hybrid: Optional[bool] = None,
    ) -> tuple[str, int]:
        active_client = self._client if client is None else client
        if not active_client or is_trivial_prompt(query):
            return "", 0
        try:
            hits = active_client.recall(
                query,
                k=self._limit if limit is None else limit,
                hybrid=self._hybrid if hybrid is None else hybrid,
            )
        except Exception as exc:
            logger.debug("XERJ memory recall failed: %s", exc)
            return "", 0
        block = self._format_hits(hits, namespace=namespace)
        count = len(hits) if block else 0
        return block, count

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        if is_trivial_prompt(query):
            return
        with self._lock:
            client = self._client
            if client is None:
                return
            generation = self._generation
            self._prefetch_seq += 1
            seq = self._prefetch_seq
            namespace = self._namespace
            limit = self._limit
            hybrid = self._hybrid
            # A newly queued prefetch invalidates any prior cached result so a
            # stale block is never served before the fresh worker completes.
            self._cached_query = ""
            self._cached_block = ""
            self._cached_count = 0

        def _worker() -> None:
            block, count = self._run_recall(
                query,
                client=client,
                namespace=namespace,
                limit=limit,
                hybrid=hybrid,
            )
            with self._lock:
                if self._generation != generation or self._prefetch_seq != seq:
                    return
                self._cached_query = query
                self._cached_block = block
                self._cached_count = count

        thread = spawn_context_thread(_worker, name="xerj-memory-prefetch", daemon=True)
        with self._lock:
            if self._generation == generation and self._prefetch_seq == seq:
                self._prefetch_thread = thread
        thread.start()

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        with self._lock:
            self._last_status = None
            if is_trivial_prompt(query):
                self._prefetch_seq += 1
                self._cached_query = ""
                self._cached_block = ""
                self._cached_count = 0
                return ""
            if self._cached_query == query:
                block = self._cached_block
                count = self._cached_count
                self._cached_query = ""
                self._cached_block = ""
                self._cached_count = 0
                self._prefetch_seq += 1
                self._last_status = (
                    RecallStatus(provider_label="xerj", count=count, glyph=INDICATOR_GLYPH)
                    if block and count > 0
                    else None
                )
                return block
            self._cached_query = ""
            self._cached_block = ""
            self._cached_count = 0
            self._prefetch_seq += 1
            generation = self._generation
            client = self._client
            namespace = self._namespace
            limit = self._limit
            hybrid = self._hybrid

        block, count = self._run_recall(
            query,
            client=client,
            namespace=namespace,
            limit=limit,
            hybrid=hybrid,
        )
        with self._lock:
            if self._generation != generation:
                return ""
            self._last_status = (
                RecallStatus(provider_label="xerj", count=count, glyph=INDICATOR_GLYPH)
                if block and count > 0
                else None
            )
        return block

    def recall_status(self) -> Optional[RecallStatus]:
        with self._lock:
            return self._last_status

    def on_session_switch(
        self,
        new_session_id: str,
        *,
        parent_session_id: str = "",
        reset: bool = False,
        rewound: bool = False,
        **kwargs: Any,
    ) -> None:
        with self._lock:
            session_changed = bool(new_session_id) and new_session_id != self._session_id
            if new_session_id:
                self._session_id = new_session_id
            if reset or rewound or session_changed:
                self._generation += 1
                self._prefetch_seq += 1
                self._prefetch_thread = None
                self._cached_query = ""
                self._cached_block = ""
                self._cached_count = 0
                self._last_status = None

    def on_memory_write(
        self,
        action: str,
        target: str,
        content: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        if not self._client or self._agent_context != "primary":
            return
        if action not in {"add", "replace"} or not (content or "").strip():
            return
        meta = dict(metadata or {})
        meta.setdefault("source", "hermes-memory-mirror")
        meta.setdefault("target", target)
        meta.setdefault("action", action)
        if self._session_id:
            meta.setdefault("session_id", self._session_id)
        try:
            self._client.store(content.strip(), metadata=meta)
        except Exception as exc:
            logger.debug("XERJ memory mirror write failed: %s", exc)

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "xerj_memory_search",
                "description": (
                    "Search durable agent memory for this Hermes profile stored in XERJ "
                    "(/_memory/{namespace}) using hybrid keyword + semantic recall."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query."},
                        "k": {
                            "type": "integer",
                            "description": "Maximum number of hits to return (1-50).",
                            "default": self._limit,
                        },
                        "hybrid": {
                            "type": "boolean",
                            "description": "Use hybrid keyword + semantic ranking.",
                            "default": self._hybrid,
                        },
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "xerj_memory_store",
                "description": (
                    "Store a durable fact, preference, or decision in XERJ agent memory "
                    "(/_memory/{namespace}). Check with xerj_memory_search first to avoid duplicates."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "description": "Concise durable fact to store."},
                        "metadata": {
                            "type": "object",
                            "description": "Optional JSON metadata (e.g. source, entity, tags).",
                        },
                    },
                    "required": ["text"],
                },
            },
            {
                "name": "xerj_memory_forget",
                "description": "Delete a single memory entry from XERJ by its id.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string", "description": "Entry id returned by xerj_memory_search."},
                    },
                    "required": ["id"],
                },
            },
        ]

    def handle_tool_call(self, tool_name: str, args: dict[str, Any], **kwargs: Any) -> str:
        if not self._client:
            reason = self._availability_error or self.unavailable_reason()
            if reason:
                return json.dumps({"error": f"XERJ memory provider is unavailable: {reason}"})
            return json.dumps({"error": "XERJ memory provider is not initialized."})
        try:
            if tool_name == "xerj_memory_search":
                query = str(args.get("query") or "").strip()
                if not query:
                    return json.dumps({"error": "query is required"})
                k = _parse_int(args.get("k"), self._limit)
                hybrid = _parse_bool(args.get("hybrid"), self._hybrid)
                hits = self._client.recall(query, k=k, hybrid=hybrid)
                return json.dumps({"namespace": self._namespace, "hits": hits})

            if tool_name == "xerj_memory_store":
                text = str(args.get("text") or "").strip()
                if not text:
                    return json.dumps({"error": "text is required"})
                metadata = args.get("metadata") if isinstance(args.get("metadata"), dict) else {}
                res = self._client.store(text, metadata=metadata)
                return json.dumps(res)

            if tool_name == "xerj_memory_forget":
                entry_id = str(args.get("id") or "").strip()
                if not entry_id:
                    return json.dumps({"error": "id is required"})
                res = self._client.forget(entry_id)
                return json.dumps(res)

            return json.dumps({"error": f"Unknown tool: {tool_name}"})
        except Exception as exc:
            return json.dumps({"error": str(exc)})

    def shutdown(self) -> None:
        with self._lock:
            self._generation += 1
            self._prefetch_seq += 1
            thread = self._prefetch_thread
            self._prefetch_thread = None
            self._cached_query = ""
            self._cached_block = ""
            self._cached_count = 0
            self._last_status = None
            self._client = None
        if thread and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.0)

    def get_config_schema(self) -> list[dict[str, Any]]:
        return [
            {
                "key": "url",
                "description": "XERJ server base URL for this profile",
                "type": "text",
                "default": DEFAULT_URL,
                "required": True,
            },
            {
                "key": "namespace",
                "description": (
                    "Optional explicit XERJ /_memory namespace. Leave blank for the "
                    "profile-scoped default hermes-<profile>; setting the same value in "
                    "multiple profiles shares that namespace."
                ),
                "type": "text",
                "default": "",
                "required": False,
            },
            {
                "key": "shared",
                "description": (
                    f"Opt into the legacy shared '{DEFAULT_SHARED_NAMESPACE}' namespace "
                    "when namespace is blank (shared across profiles)."
                ),
                "type": "boolean",
                "default": False,
            },
            {
                "key": "hybrid",
                "description": "Enable hybrid keyword + semantic recall",
                "type": "boolean",
                "default": True,
            },
            {
                "key": "limit",
                "description": "Default number of recalled entries per turn",
                "type": "integer",
                "default": DEFAULT_LIMIT,
                "minimum": 1,
                "maximum": 50,
            },
            {
                "key": "timeout",
                "description": "HTTP request timeout in seconds",
                "type": "number",
                "default": DEFAULT_TIMEOUT,
                "minimum": 0.5,
                "maximum": 60.0,
            },
            {
                "key": "api_key",
                "description": "Optional bearer token for authenticated XERJ servers",
                "secret": True,
                "env_var": "XERJ_API_KEY",
            },
        ]

    def save_config(self, values: dict[str, Any], hermes_home: str) -> None:
        target = Path(hermes_home) / CONFIG_FILENAME
        existing = _load_native_config(hermes_home)
        for key in ("url", "namespace", "shared", "hybrid", "limit", "timeout"):
            if key in values and values[key] is not None:
                existing[key] = values[key]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")


def register(ctx: Any) -> None:
    """Register a fresh XerjMemoryProvider instance with Hermes."""
    ctx.register_memory_provider(XerjMemoryProvider())
