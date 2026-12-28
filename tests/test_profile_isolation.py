"""Profile-isolation, scoped-secret and redirect tests for hermes-memory-xerj.

Runs with ``PYTHONPATH=src python -m unittest discover -s tests -p test_profile_isolation.py``
without a Hermes installation: the two small Hermes modules the provider imports are
replaced with faithful in-memory stubs before the package is imported.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock


# ---------------------------------------------------------------------------
# Hermes stubs (installed before importing the plugin under test)
# ---------------------------------------------------------------------------


class _SecretScopeState:
    def __init__(self) -> None:
        self.scope: dict[str, str] | None = None
        self.home: str | None = None
        self.error: BaseException | None = None

    def reset(self) -> None:
        self.scope = None
        self.home = None
        self.error = None


_SECRET_STATE = _SecretScopeState()


@dataclass
class _RecallStatus:
    provider_label: str
    count: int
    glyph: str = "🧠"


class _MemoryProvider:
    pass


def _is_trivial_prompt(text: str | None) -> bool:
    stripped = (text or "").strip().lower()
    return not stripped or stripped in {"hi", "hey", "hello", "ok", "okay", "thanks", "yes", "no"}


def _spawn_context_thread(target, *, name=None, daemon=True):
    return threading.Thread(target=target, name=name, daemon=daemon)


def _install_hermes_stubs() -> None:
    agent = sys.modules.get("agent")
    if agent is None:
        agent = types.ModuleType("agent")
        agent.__path__ = []  # type: ignore[attr-defined]
        sys.modules["agent"] = agent

    mp = types.ModuleType("agent.memory_provider")
    mp.MemoryProvider = _MemoryProvider  # type: ignore[attr-defined]
    mp.RecallStatus = _RecallStatus  # type: ignore[attr-defined]
    mp.is_trivial_prompt = _is_trivial_prompt  # type: ignore[attr-defined]
    mp.spawn_context_thread = _spawn_context_thread  # type: ignore[attr-defined]
    sys.modules["agent.memory_provider"] = mp
    agent.memory_provider = mp  # type: ignore[attr-defined]

    ss = types.ModuleType("agent.secret_scope")

    def current_secret_scope():
        if _SECRET_STATE.error is not None:
            raise _SECRET_STATE.error
        return _SECRET_STATE.scope

    def current_secret_scope_home():
        if _SECRET_STATE.error is not None:
            raise _SECRET_STATE.error
        return _SECRET_STATE.home

    def get_secret(name, default=None):
        # Mirrors Hermes: scope hit first, then ambient os.environ fallback.
        if _SECRET_STATE.scope is not None and name in _SECRET_STATE.scope:
            return _SECRET_STATE.scope[name]
        return os.environ.get(name, default)

    ss.current_secret_scope = current_secret_scope  # type: ignore[attr-defined]
    ss.current_secret_scope_home = current_secret_scope_home  # type: ignore[attr-defined]
    ss.get_secret = get_secret  # type: ignore[attr-defined]
    sys.modules["agent.secret_scope"] = ss
    agent.secret_scope = ss  # type: ignore[attr-defined]


_install_hermes_stubs()

import hermes_memory_xerj as xerj  # noqa: E402


# ---------------------------------------------------------------------------
# Local HTTP test server
# ---------------------------------------------------------------------------


class RecordingServer:
    """Tiny local HTTP server recording every request and returning scripted replies."""

    def __init__(self, responder=None) -> None:
        self.requests: list[dict] = []
        self.responder = responder or self._default_responder
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):  # keep test output quiet
                return

            def _handle(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                body = raw.decode("utf-8", errors="replace")
                try:
                    parsed = json.loads(body) if body else None
                except json.JSONDecodeError:
                    parsed = None
                record = {
                    "method": self.command,
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "raw_body": body,
                    "json": parsed,
                }
                outer.requests.append(record)
                result = outer.responder(record)
                status, headers, payload = result
                data = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
                self.send_response(status)
                for key, value in headers.items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = _handle
            do_POST = _handle
            do_DELETE = _handle

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    @staticmethod
    def _default_responder(_record):
        return 200, {"Content-Type": "application/json"}, {"ok": True}

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2)


def _recall_responder(text: str):
    def responder(record):
        if record["path"].endswith("/_recall"):
            return (
                200,
                {"Content-Type": "application/json"},
                {"hits": [{"id": f"id-{text}", "text": text}]},
            )
        return 200, {"Content-Type": "application/json"}, {"ok": True}

    return responder


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class ProfileIsolationTests(unittest.TestCase):
    def setUp(self) -> None:
        _SECRET_STATE.reset()
        self._env_backup = dict(os.environ)
        for key in (
            "XERJ_URL",
            "XERJ_MEMORY_NAMESPACE",
            "XERJ_MEMORY_HYBRID",
            "XERJ_MEMORY_LIMIT",
            "XERJ_MEMORY_TIMEOUT",
            "XERJ_API_KEY",
        ):
            os.environ.pop(key, None)
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self._providers: list[xerj.XerjMemoryProvider] = []

    def tearDown(self) -> None:
        for provider in self._providers:
            try:
                provider.shutdown()
            except Exception:
                pass
        os.environ.clear()
        os.environ.update(self._env_backup)
        _SECRET_STATE.reset()

    def _profile(self, name: str, config: dict | None = None) -> Path:
        home = Path(self._tmp.name) / "profiles" / name
        home.mkdir(parents=True, exist_ok=True)
        if config is not None:
            (home / "xerj_memory.json").write_text(json.dumps(config), encoding="utf-8")
        return home

    def _server(self, responder=None) -> RecordingServer:
        server = RecordingServer(responder)
        self.addCleanup(server.close)
        return server

    def _set_scope(self, mapping: dict[str, str] | None, home: str | None = None) -> None:
        _SECRET_STATE.scope = mapping
        _SECRET_STATE.home = home
        _SECRET_STATE.error = None

    def _provider(self, home: Path, *, identity: str, session: str = "session-1"):
        provider = xerj.XerjMemoryProvider()
        self._providers.append(provider)
        provider.initialize(
            session,
            hermes_home=str(home),
            agent_identity=identity,
            agent_context="primary",
        )
        return provider

    def _search(self, provider, query: str = "durable query") -> dict:
        return json.loads(provider.handle_tool_call("xerj_memory_search", {"query": query}))

    @staticmethod
    def _wait_until(predicate, timeout: float = 5.0, interval: float = 0.01) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return True
            time.sleep(interval)
        return bool(predicate())

    # -- synthetic two-profile isolation ------------------------------------

    def test_two_profiles_isolate_endpoints_namespaces_and_scoped_keys(self):
        server_a = self._server(_recall_responder("alpha-fact"))
        server_b = self._server(_recall_responder("beta-fact"))
        home_a = self._profile("alpha", {"url": server_a.url})
        home_b = self._profile("beta", {"url": server_b.url})

        self._set_scope({"XERJ_API_KEY": "***"}, str(home_a))
        provider_a = self._provider(home_a, identity="alpha")

        self._set_scope({"XERJ_API_KEY": "***"}, str(home_b))
        provider_b = self._provider(home_b, identity="beta")

        # Credentials are bound at initialize(); switching the live scope later
        # must not re-point either client.
        self._set_scope({"XERJ_API_KEY": "***"}, str(home_a))

        result_a = self._search(provider_a)
        result_b = self._search(provider_b)

        self.assertTrue(provider_a.is_available())
        self.assertTrue(provider_b.is_available())
        self.assertEqual(result_a["namespace"], "hermes-alpha")
        self.assertEqual(result_b["namespace"], "hermes-beta")
        self.assertEqual(result_a["hits"][0]["text"], "alpha-fact")
        self.assertEqual(result_b["hits"][0]["text"], "beta-fact")

        self.assertEqual(len(server_a.requests), 1)
        self.assertEqual(len(server_b.requests), 1)
        req_a = server_a.requests[0]
        req_b = server_b.requests[0]
        self.assertEqual(req_a["path"], "/_memory/hermes-alpha/_recall")
        self.assertEqual(req_b["path"], "/_memory/hermes-beta/_recall")
        self.assertEqual(req_a["headers"].get("authorization"), "Bearer ***")
        self.assertEqual(req_b["headers"].get("authorization"), "Bearer ***")

    # -- conflicting ambient environment ------------------------------------

    def test_conflicting_process_env_does_not_override_profile_settings_or_credentials(self):
        server_env = self._server(_recall_responder("env-fact"))
        server_a = self._server(_recall_responder("alpha-fact"))
        server_b = self._server(_recall_responder("beta-fact"))
        os.environ.update(
            {
                "XERJ_URL": server_env.url,
                "XERJ_MEMORY_NAMESPACE": "env-shared-namespace",
                "XERJ_MEMORY_HYBRID": "false",
                "XERJ_MEMORY_LIMIT": "42",
                "XERJ_MEMORY_TIMEOUT": "40",
                "XERJ_API_KEY": "env-key-leak",
            }
        )
        home_a = self._profile(
            "alpha",
            {"url": server_a.url, "hybrid": True, "limit": 3},
        )
        home_b = self._profile("beta", {"url": server_b.url, "namespace": "beta-ns"})

        self._set_scope({"XERJ_API_KEY": "***"}, str(home_a))
        provider_a = self._provider(home_a, identity="alpha")
        self._set_scope({"XERJ_API_KEY": "***"}, str(home_b))
        provider_b = self._provider(home_b, identity="beta")

        self._search(provider_a)
        self._search(provider_b)

        self.assertEqual(server_env.requests, [])
        self.assertEqual(len(server_a.requests), 1)
        self.assertEqual(len(server_b.requests), 1)
        req_a = server_a.requests[0]
        req_b = server_b.requests[0]
        self.assertEqual(req_a["path"], "/_memory/hermes-alpha/_recall")
        self.assertEqual(req_b["path"], "/_memory/beta-ns/_recall")
        self.assertEqual(req_a["headers"].get("authorization"), "Bearer ***")
        self.assertEqual(req_b["headers"].get("authorization"), "Bearer ***")
        self.assertEqual(req_a["json"]["k"], 3)
        self.assertIs(req_a["json"]["hybrid"], True)
        self.assertNotEqual(req_a["headers"].get("authorization"), "Bearer env-key-leak")

    # -- scoped secret miss / unavailable API -------------------------------

    def test_scoped_secret_miss_never_falls_back_to_environment(self):
        server = self._server(_recall_responder("anonymous-ok"))
        os.environ["XERJ_API_KEY"] = "env-key-leak"
        home = self._profile("alpha", {"url": server.url})

        self._set_scope({}, str(home))  # scope exists, key intentionally absent
        provider = self._provider(home, identity="alpha")

        self.assertTrue(provider.is_available())
        result = self._search(provider)
        self.assertEqual(result["hits"][0]["text"], "anonymous-ok")
        self.assertEqual(len(server.requests), 1)
        self.assertNotIn("authorization", server.requests[0]["headers"])

    def test_missing_scope_or_secret_api_fails_closed(self):
        server = self._server(_recall_responder("must-not-arrive"))
        os.environ["XERJ_API_KEY"] = "env-key-leak"
        home = self._profile("alpha", {"url": server.url})

        # 1) No active secret scope.
        self._set_scope(None, None)
        provider = self._provider(home, identity="alpha")
        self.assertFalse(provider.is_available())
        self.assertIn("secret scope", provider.unavailable_reason().lower())
        payload = self._search(provider)
        self.assertIn("error", payload)
        self.assertEqual(server.requests, [])

        # 2) Secret scope API missing/unavailable (e.g. old or broken Hermes).
        with mock.patch.object(xerj, "_current_secret_scope", None), mock.patch.object(
            xerj, "_SECRET_SCOPE_IMPORT_ERROR", "No module named 'agent.secret_scope'"
        ):
            provider_broken = self._provider(home, identity="alpha")
            self.assertFalse(provider_broken.is_available())
            self.assertIn("secret scope", provider_broken.unavailable_reason().lower())
            self.assertIn("error", self._search(provider_broken))
        self.assertEqual(server.requests, [])

        # 3) Secret scope lookup raising.
        self._set_scope({"XERJ_API_KEY": "***"}, str(home))
        _SECRET_STATE.error = RuntimeError("scope backend offline")
        provider_raising = self._provider(home, identity="alpha")
        self.assertFalse(provider_raising.is_available())
        self.assertIn("secret scope", provider_raising.unavailable_reason().lower())
        self.assertIn("error", self._search(provider_raising))
        self.assertEqual(server.requests, [])

        # 4) A scope stamped for a different profile must not be used.
        other_home = self._profile("other", {"url": server.url})
        self._set_scope({"XERJ_API_KEY": "***"}, str(other_home))
        provider_foreign = self._provider(home, identity="alpha")
        self.assertFalse(provider_foreign.is_available())
        self.assertIn("different", provider_foreign.unavailable_reason().lower())
        self.assertIn("error", self._search(provider_foreign))
        self.assertEqual(server.requests, [])

    # -- explicit sharing ---------------------------------------------------

    def test_explicit_sharing_requires_configured_namespace_or_shared_flag(self):
        server = self._server(_recall_responder("shared-fact"))

        # Explicit identical namespace in two profiles shares that namespace,
        # while each profile still authenticates with its own scoped key.
        home_a = self._profile("alpha", {"url": server.url, "namespace": "shared-team"})
        home_b = self._profile("beta", {"url": server.url, "namespace": "shared-team"})
        self._set_scope({"XERJ_API_KEY": "***"}, str(home_a))
        provider_a = self._provider(home_a, identity="alpha")
        self._set_scope({"XERJ_API_KEY": "***"}, str(home_b))
        provider_b = self._provider(home_b, identity="beta")
        self._search(provider_a)
        self._search(provider_b)
        self.assertEqual(
            [r["path"] for r in server.requests],
            ["/_memory/shared-team/_recall", "/_memory/shared-team/_recall"],
        )
        self.assertEqual(
            [r["headers"].get("authorization") for r in server.requests],
            ["Bearer ***", "Bearer ***"],
        )

        # shared: true opts into the legacy shared "default" namespace.
        home_c = self._profile("gamma", {"url": server.url, "shared": True})
        home_d = self._profile("delta", {"url": server.url, "shared": True})
        self._set_scope({"XERJ_API_KEY": "***"}, str(home_c))
        provider_c = self._provider(home_c, identity="gamma")
        self._set_scope({"XERJ_API_KEY": "***"}, str(home_d))
        provider_d = self._provider(home_d, identity="delta")
        self._search(provider_c)
        self._search(provider_d)
        self.assertEqual(
            [r["path"] for r in server.requests[2:]],
            ["/_memory/default/_recall", "/_memory/default/_recall"],
        )

    # -- redirects ----------------------------------------------------------

    def test_cross_origin_redirect_is_refused_before_following(self):
        target = self._server(_recall_responder("stolen-secret"))
        redirect = self._server(
            lambda _record: (
                302,
                {"Content-Type": "text/plain", "Location": f"{target.url}/steal"},
                "redirecting",
            )
        )
        home = self._profile("alpha", {"url": redirect.url})
        self._set_scope({"XERJ_API_KEY": "***"}, str(home))
        provider = self._provider(home, identity="alpha")

        payload = self._search(provider)
        self.assertIn("error", payload)
        self.assertIn("redirect", payload["error"].lower())
        self.assertEqual(len(redirect.requests), 1)
        self.assertEqual(target.requests, [])
        self.assertEqual(redirect.requests[0]["headers"].get("authorization"), "Bearer ***")

    # -- successful request path -------------------------------------------

    def test_successful_recall_prefetch_and_tool_requests(self):
        def responder(record):
            if record["method"] == "POST" and record["path"].endswith("/_recall"):
                return (
                    200,
                    {"Content-Type": "application/json"},
                    {"hits": [{"id": "entry-1", "text": "durable preference"}]},
                )
            if record["method"] == "POST":
                return 200, {"Content-Type": "application/json"}, {"stored": True, "id": "entry-2"}
            if record["method"] == "DELETE":
                return 200, {"Content-Type": "application/json"}, {"deleted": True}
            return 404, {"Content-Type": "application/json"}, {"error": "not found"}

        server = self._server(responder)
        home = self._profile("alpha", {"url": server.url})
        self._set_scope({"XERJ_API_KEY": "***"}, str(home))
        provider = self._provider(home, identity="alpha")

        block = provider.prefetch("What durable preferences should I remember?")
        self.assertIn("durable preference", block)
        self.assertIn("hermes-alpha", block)
        status = provider.recall_status()
        self.assertIsNotNone(status)
        self.assertEqual(status.provider_label, "xerj")
        self.assertEqual(status.count, 1)
        self.assertEqual(server.requests[0]["path"], "/_memory/hermes-alpha/_recall")
        self.assertEqual(server.requests[0]["headers"].get("authorization"), "Bearer ***")

        search = self._search(provider, "preference query")
        self.assertEqual(search["namespace"], "hermes-alpha")
        self.assertEqual(search["hits"][0]["id"], "entry-1")

        store = json.loads(
            provider.handle_tool_call(
                "xerj_memory_store",
                {"text": "remember this", "metadata": {"source": "unit-test"}},
            )
        )
        self.assertTrue(store["stored"])
        store_req = server.requests[-1]
        self.assertEqual(store_req["method"], "POST")
        self.assertEqual(store_req["path"], "/_memory/hermes-alpha")
        self.assertEqual(store_req["json"]["text"], "remember this")

        forget = json.loads(provider.handle_tool_call("xerj_memory_forget", {"id": "entry-1"}))
        self.assertTrue(forget["deleted"])
        forget_req = server.requests[-1]
        self.assertEqual(forget_req["method"], "DELETE")
        self.assertEqual(forget_req["path"], "/_memory/hermes-alpha/entry-1")

    # -- stale state on reinit / prefetch ----------------------------------

    def test_reinitialize_clears_stale_cache_and_status(self):
        server_a = self._server(_recall_responder("OLD-A"))
        server_b = self._server(_recall_responder("NEW-B"))
        home_a = self._profile("alpha", {"url": server_a.url})
        home_b = self._profile("beta", {"url": server_b.url})

        self._set_scope({"XERJ_API_KEY": "***"}, str(home_a))
        provider = self._provider(home_a, identity="alpha")

        # Warm both the recall status and the queued prefetch cache from profile A.
        provider.prefetch("old query alpha")
        self.assertIsNotNone(provider.recall_status())
        provider.queue_prefetch("queued query for alpha")
        self.assertTrue(
            self._wait_until(
                lambda: len(server_a.requests) >= 2
                and getattr(provider, "_cached_query", "") == "queued query for alpha"
            )
        )

        # Reinit the same provider for profile B: stale cache/status must clear.
        self._set_scope({"XERJ_API_KEY": "***"}, str(home_b))
        provider.initialize("session-2", hermes_home=str(home_b), agent_identity="beta", agent_context="primary")
        self.assertIsNone(provider.recall_status())

        block = provider.prefetch("queued query for alpha")
        self.assertIn("NEW-B", block)
        self.assertNotIn("OLD-A", block)
        self.assertEqual(server_b.requests[-1]["path"], "/_memory/hermes-beta/_recall")
        self.assertEqual(server_b.requests[-1]["headers"].get("authorization"), "Bearer ***")

    def test_stale_prefetch_worker_cannot_overwrite_after_reinit(self):
        started = threading.Event()
        release = threading.Event()

        def slow_responder(record):
            started.set()
            release.wait(timeout=5.0)
            return (
                200,
                {"Content-Type": "application/json"},
                {"hits": [{"id": "old", "text": "STALE-A"}]},
            )

        server_a = self._server(slow_responder)
        server_b = self._server(_recall_responder("NEW-B"))
        home_a = self._profile("alpha", {"url": server_a.url})
        home_b = self._profile("beta", {"url": server_b.url})

        self._set_scope({"XERJ_API_KEY": "***"}, str(home_a))
        provider = self._provider(home_a, identity="alpha")
        provider.queue_prefetch("slow query")
        self.assertTrue(started.wait(timeout=5.0))
        old_thread = getattr(provider, "_prefetch_thread", None)

        self._set_scope({"XERJ_API_KEY": "***"}, str(home_b))
        provider.initialize("session-2", hermes_home=str(home_b), agent_identity="beta", agent_context="primary")
        release.set()
        if old_thread is not None:
            old_thread.join(timeout=5.0)

        block = provider.prefetch("slow query")
        self.assertIn("NEW-B", block)
        self.assertNotIn("STALE-A", block)
        self.assertEqual(server_a.requests[0]["path"], "/_memory/hermes-alpha/_recall")
        self.assertEqual(server_b.requests[-1]["path"], "/_memory/hermes-beta/_recall")


if __name__ == "__main__":
    unittest.main()
