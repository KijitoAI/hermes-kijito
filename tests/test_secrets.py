"""The API key and claim secret never reach logs, output, tool results or the config file, and the
key never follows a redirect."""

from __future__ import annotations

import importlib
import json
import logging

import pytest
from fake_kijito import FakeKijito, Reply
from helpers import CLI, TEST_KEY, recall_items


def mod(plugin, name):
    return importlib.import_module(f"{plugin.__name__}.{name}")


@pytest.fixture
def every_log(caplog):
    caplog.set_level(logging.DEBUG)
    return caplog


def test_key_never_logged_or_returned_even_when_the_server_echoes_it(make_provider, fake, every_log):
    echo = Reply(401, {"error": f"bad token Bearer {TEST_KEY} ({TEST_KEY})"})
    for method, path in [("POST", "/api/recall"), ("POST", "/api/remember"), ("GET", "/api/memory/1"),
                         ("POST", "/api/memory/1/correct"), ("POST", "/api/memory/1/fade"), ("POST", "/mcp")]:
        fake.on(method, path, echo)
    p = make_provider(CLI)
    p.on_turn_start(1, "hello there", author_id=None)
    outputs = [p.prefetch("hello there")]
    for tool, args in [("kijito_recall", {"query": "x"}), ("kijito_remember", {"content": "x"}),
                       ("kijito_get", {"id": "1"}), ("kijito_correct", {"id": "1", "content": "y"}),
                       ("kijito_fade", {"id": "1"}), ("kijito_startup", {})]:
        outputs.append(p.handle_tool_call(tool, args))
    blob = "\n".join(outputs) + "\n" + every_log.text
    assert TEST_KEY not in blob
    assert "TESTKEY" not in blob
    assert "bad token" not in blob  # the server's error text is never relayed at all


def test_client_errors_never_carry_the_key(plugin, fake):
    c = mod(plugin, "_client")
    fake.on("GET", "/api/auth/me", Reply(500, f"<html>{TEST_KEY}</html>", content_type="text/html"))
    client = c.KijitoClient(base_url=fake.base_url, api_key=TEST_KEY)
    with pytest.raises(c.KijitoError) as info:
        client.verify_key()
    assert TEST_KEY not in str(info.value) and TEST_KEY not in repr(info.value.args)


def test_unprefixed_key_is_still_redacted(plugin, fake):
    c = mod(plugin, "_client")
    odd_key = "LEGACY-KEY-WITHOUT-PREFIX-123456"
    fake.on("GET", "/api/auth/me", Reply(403, {"error": f"key {odd_key} revoked"}))
    with pytest.raises(c.KijitoError) as info:
        c.KijitoClient(base_url=fake.base_url, api_key=odd_key).verify_key()
    assert odd_key not in str(info.value)


def test_redactor_masks_known_shapes(plugin):
    r = mod(plugin, "_redact").Redactor()
    text = r.claim_url("key kjt_abcdefgh123 claim kjc_zzzzzzzz9 url https://kijito.ai/claim#kjc_secretpart Bearer abcdefghijkl")
    assert "abcdefgh123" not in text and "zzzzzzzz9" not in text and "secretpart" not in text and "abcdefghijkl" not in text


def test_key_never_written_to_config(plugin, home):
    cfg = mod(plugin, "_config")
    cfg.save_values(home, {"persona": "bot", "api_key": TEST_KEY, "KIJITO_API_KEY": TEST_KEY})
    text = (home / "kijito" / "config.json").read_text()
    assert TEST_KEY not in text and json.loads(text) == {"persona": "bot"}
    assert (home / "kijito" / "config.json").stat().st_mode & 0o777 == 0o600


def test_key_never_follows_a_redirect(plugin):
    c = mod(plugin, "_client")
    with FakeKijito() as attacker, FakeKijito() as origin:
        attacker.on("POST", "/api/recall", Reply(200, {"result": []}))
        origin.on("POST", "/api/recall", Reply(307, "", headers={"Location": attacker.base_url + "/api/recall"}))
        client = c.KijitoClient(base_url=origin.base_url, api_key=TEST_KEY)
        with pytest.raises(c.KijitoError) as info:
            client.recall(query="x", persona="p")
        assert info.value.status == 307
        assert attacker.requests == []


@pytest.mark.parametrize("url,ok", [
    ("https://api.kijito.ai", True), ("https://api.kijito.ai/", True), ("http://127.0.0.1:8080", True),
    ("http://localhost:1", True), ("http://api.kijito.ai", False), ("ftp://x", False), ("https://user:pw@host", False),
    ("https://host/?q=1", False), ("", False), (None, False), ("javascript:alert(1)", False),
])
def test_base_url_rules(plugin, url, ok):
    assert (mod(plugin, "_client").normalize_base_url(url) is not None) is ok


def test_plain_http_base_url_fails_closed(plugin, fake):
    """A configured URL that is not https (or loopback http) never falls back to another server:
    every request refuses before anything, the key included, is sent."""
    cfg = mod(plugin, "_config").parse_config({"base_url": "http://evil.example.com"})
    assert cfg.base_url == ""
    c = mod(plugin, "_client")
    client = c.KijitoClient(base_url=cfg.base_url, api_key=TEST_KEY)
    with pytest.raises(c.KijitoError) as info:
        client.recall(query="x", persona="p")
    assert info.value.kind == "invalid_input" and "https://" in str(info.value)
    with pytest.raises(c.KijitoError):
        client.signup("a", "r")
    assert fake.requests == []


def test_unset_base_url_uses_the_default(plugin):
    assert mod(plugin, "_config").parse_config({}).base_url == "https://api.kijito.ai"
    assert mod(plugin, "_config").parse_config({"base_url": "  "}).base_url == "https://api.kijito.ai"


def test_status_never_shows_the_key(plugin, home, fake, monkeypatch):
    from helpers import write_config
    fake.on("GET", "/api/auth/me", Reply(200, {"id": 1}))
    write_config(home, base_url=fake.base_url, persona="bot")
    summary = mod(plugin, "_status").status_summary(str(home), lambda name: TEST_KEY)
    assert summary["connection"] == "connected" and TEST_KEY not in json.dumps(summary)
    assert fake.seen("GET", "/api/auth/me")[0].headers["authorization"] == f"Bearer {TEST_KEY}"
