"""Loads the provider the way Hermes does (a package from the repo directory) and offers a fake
Kijito API plus an isolated HERMES_HOME. Runs against a real Hermes Agent install when one is
importable; otherwise against minimal stand-ins for the four Hermes names the provider imports."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import threading
import types
from dataclasses import dataclass
from pathlib import Path

import pytest

# Never let an import reach the real ~/.hermes: some Hermes modules create their home on import, so
# a throwaway home is set before anything from Hermes is imported. Each test then gets its own.
os.environ["HERMES_HOME"] = tempfile.mkdtemp(prefix="kijito-tests-hermes-home-")
os.environ.pop("KIJITO_API_KEY", None)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
PKG = "hermes_kijito_under_test"

from helpers import TEST_KEY, write_config  # noqa: E402


def _install_stubs() -> bool:
    """True when the real Hermes is importable; else registers stand-ins and returns False."""
    try:
        import agent.memory_provider  # noqa: F401
        import agent.secret_scope  # noqa: F401
        import hermes_constants  # noqa: F401
        return True
    except ImportError:
        pass
    from abc import ABC, abstractmethod

    agent_pkg = types.ModuleType("agent")
    agent_pkg.__path__ = []
    mp = types.ModuleType("agent.memory_provider")

    @dataclass(frozen=True)
    class RecallStatus:
        provider_label: str
        count: int
        glyph: str = "🧠"

    class MemoryProvider(ABC):
        @property
        @abstractmethod
        def name(self) -> str: ...

        @abstractmethod
        def is_available(self) -> bool: ...

        @abstractmethod
        def initialize(self, session_id: str, **kwargs) -> None: ...

        @abstractmethod
        def get_tool_schemas(self): ...

    def spawn_context_thread(target, *, name, daemon=True, args=(), kwargs=None):
        return threading.Thread(target=target, args=args, kwargs=kwargs, name=name, daemon=daemon)

    mp.MemoryProvider, mp.RecallStatus, mp.spawn_context_thread = MemoryProvider, RecallStatus, spawn_context_thread
    ss = types.ModuleType("agent.secret_scope")
    ss.get_secret = lambda name, default=None: os.environ.get(name, default)
    hc = types.ModuleType("hermes_constants")
    hc.get_hermes_home = lambda: Path(os.environ.get("HERMES_HOME", str(Path.home() / ".hermes")))
    sys.modules.update({"agent": agent_pkg, "agent.memory_provider": mp, "agent.secret_scope": ss,
                        "hermes_constants": hc})
    return False


REAL_HERMES = _install_stubs()


def _load_plugin():
    if PKG in sys.modules:
        return sys.modules[PKG]
    spec = importlib.util.spec_from_file_location(PKG, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[PKG] = module
    spec.loader.exec_module(module)
    return module


plugin_module = _load_plugin()


@pytest.fixture
def plugin():
    return plugin_module


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "hermes-home"
    h.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(h))
    monkeypatch.delenv("KIJITO_API_KEY", raising=False)
    return h


@pytest.fixture
def fake():
    from fake_kijito import FakeKijito

    with FakeKijito() as server:
        yield server


@pytest.fixture
def make_provider(plugin, home, fake, monkeypatch):
    """A provider initialized for ``ctx`` (Hermes initialize() keywords) against the fake API."""

    def _make(ctx=None, *, key=TEST_KEY, session_id="s-1", **config):
        if key:
            monkeypatch.setenv("KIJITO_API_KEY", key)
        cfg = {"base_url": fake.base_url, "persona": "testbot", **config}
        write_config(home, **cfg)
        provider = plugin.KijitoMemoryProvider()
        kwargs = {"platform": "cli", "hermes_home": str(home), "agent_context": "primary", **(ctx or {})}
        provider.initialize(session_id, **kwargs)
        return provider

    return _make
