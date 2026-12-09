"""The provider inside Hermes's own MemoryManager: registration, prefetch fan-out, tool routing
with the host's scope keywords, and Hermes's memory-context fence. Skipped without Hermes."""

from __future__ import annotations

import json

import pytest
from fake_kijito import Reply, mcp_text_reply
from helpers import OWNER_TG, TG_GROUP, recall_items, write_config

hermes = pytest.importorskip("agent.memory_manager")


@pytest.fixture
def manager(plugin, home, fake, monkeypatch):
    def _make(platform="cli", **init):
        monkeypatch.setenv("KIJITO_API_KEY", "kjt_MANAGERKEY_abcdefghijkl")
        write_config(home, base_url=fake.base_url, persona="testbot", owner_ids=[f"telegram:{OWNER_TG}"])
        m = hermes.MemoryManager()
        p = plugin.KijitoMemoryProvider()
        assert p.is_available()
        m.add_provider(p)
        m.initialize_all(session_id="s-1", platform=platform, hermes_home=str(home), **init)
        return m, p
    return _make


def test_manager_prefetch_and_tools(manager, fake):
    fake.on("POST", "/api/recall", Reply(200, {"result": recall_items("Deploys need NODE_ENV=production")}))
    fake.on("POST", "/mcp", mcp_text_reply("Now: shipping the release"))
    m, p = manager()
    assert set(m.get_all_tool_names()) >= {"kijito_remember", "kijito_recall", "kijito_get", "kijito_correct",
                                            "kijito_fade", "kijito_startup"}
    assert "Kijito memory" in m.build_system_prompt()
    m.on_turn_start(1, "how do we deploy", author_id=None, author_name=None, author_is_bot=False)
    injected = m.prefetch_all("how do we deploy", session_id="s-1")
    assert "Deploys need NODE_ENV=production" in injected and "Now: shipping the release" in injected
    assert "recalled 1 memory" in m.describe_recall()
    fenced = hermes.build_memory_context_block(injected)
    assert fenced.startswith("<memory-context>") and "<kijito-memories>" in fenced
    out = json.loads(m.handle_tool_call("kijito_recall", {"query": "deploy"}))
    assert out["ok"] is True and out["ids"] == ["100"]


def test_manager_group_chat_gets_nothing(manager, fake):
    fake.on("POST", "/api/recall", Reply(200, {"result": recall_items("private")}))
    m, p = manager(platform="telegram", chat_type="group", user_id=OWNER_TG, chat_id="-100500",
                   gateway_session_key=TG_GROUP["gateway_session_key"])
    m.on_turn_start(1, "what is private", author_id=OWNER_TG, author_name="o", author_is_bot=False)
    assert m.prefetch_all("what is private", session_id="s-1") == ""
    out = json.loads(m.handle_tool_call("kijito_recall", {"query": "x"}, caller_gsk=TG_GROUP["gateway_session_key"]))
    assert out["denied"] is True
    assert fake.seen("POST", "/api/recall") == []


def test_manager_subagent_context_writes_nothing(manager, fake):
    fake.on("POST", "/api/remember", Reply(200, {"result": "Stored [1]"}))
    m, p = manager(agent_context="subagent")
    out = json.loads(m.handle_tool_call("kijito_remember", {"content": "x"}))
    assert out["ok"] is False
    assert fake.seen("POST", "/api/remember") == []
