"""The owner-only authorization policy: the decision matrix, then the same rules end to end through
the provider (tools, prefetch, auto-capture), including spoofing attempts and re-checks after I/O."""

from __future__ import annotations

import json

import pytest
from fake_kijito import Reply, mcp_text_reply
from helpers import (API_SERVER, CLI, CRON, DISCORD_CHANNEL, NO_CONTEXT, OWNER_TG, TG_DM_OWNER, TG_DM_STRANGER, TG_GROUP,
                     TUI, recall_items, startup_text)

OWNERS = [f"telegram:{OWNER_TG}"]


def _policy(plugin):
    import importlib
    return importlib.import_module(f"{plugin.__name__}._policy")


def _cfg(plugin, **kw):
    import importlib
    return importlib.import_module(f"{plugin.__name__}._config").parse_config(kw)


def _ctx(plugin, init, author=None, bot=False):
    pol = _policy(plugin)
    ctx = pol.CallerContext.from_init(init)
    return ctx.with_author(author, bot) if author is not None else ctx


# ---- the decision matrix ---------------------------------------------------------------------

MATRIX = [
    # (name, init ctx, author, config, read allowed, write allowed)
    ("cli", CLI, None, {}, True, True),
    ("tui", TUI, None, {}, True, True),
    ("desktop", {"platform": "desktop"}, None, {}, True, True),
    ("acp", {"platform": "acp"}, None, {}, True, True),
    ("dm owner, owner named", TG_DM_OWNER, OWNER_TG, {"owner_ids": OWNERS}, True, True),
    ("dm owner, author unknown", TG_DM_OWNER, None, {"owner_ids": OWNERS}, True, True),
    ("dm, owner not named", TG_DM_OWNER, OWNER_TG, {}, False, False),
    ("dm stranger", TG_DM_STRANGER, "999888777", {"owner_ids": OWNERS}, False, False),
    ("dm stranger, shared reads on", TG_DM_STRANGER, "999888777",
     {"owner_ids": OWNERS, "recall_in_shared_conversations": True}, True, False),
    ("dm stranger, every opt-in on", TG_DM_STRANGER, "999888777",
     {"owner_ids": OWNERS, "recall_in_shared_conversations": True, "allow_unknown_audience": True}, True, False),
    ("group", TG_GROUP, OWNER_TG, {"owner_ids": OWNERS}, False, False),
    ("group, shared reads on", TG_GROUP, OWNER_TG, {"owner_ids": OWNERS, "recall_in_shared_conversations": True},
     True, False),
    ("group, every opt-in on", TG_GROUP, OWNER_TG,
     {"owner_ids": OWNERS, "recall_in_shared_conversations": True, "allow_unknown_audience": True}, True, False),
    ("discord channel", DISCORD_CHANNEL, "42", {"owner_ids": ["discord:42"]}, False, False),
    ("no context", NO_CONTEXT, None, {}, False, False),
    ("no context, unknown allowed", NO_CONTEXT, None, {"allow_unknown_audience": True}, True, True),
    ("api server", API_SERVER, None, {}, False, False),
    ("cron", CRON, None, {}, False, False),
    ("cron, unknown allowed", CRON, None, {"allow_unknown_audience": True}, True, False),
    ("dm owner session, another author this turn", TG_DM_OWNER, "555", {"owner_ids": OWNERS}, False, False),
    ("owner id on another platform", {**TG_DM_OWNER, "platform": "discord"}, OWNER_TG, {"owner_ids": OWNERS},
     False, False),
    ("cli reporting a group chat", {"platform": "cli", "chat_type": "group"}, None, {}, False, False),
]


@pytest.mark.parametrize("name,init,author,config,read_ok,write_ok", MATRIX, ids=[m[0] for m in MATRIX])
def test_decision_matrix(plugin, name, init, author, config, read_ok, write_ok):
    pol = _policy(plugin)
    ctx = _ctx(plugin, init, author)
    cfg = _cfg(plugin, **config)
    assert pol.decide(pol.READ, ctx, cfg).allowed is read_ok
    assert pol.decide(pol.WRITE, ctx, cfg).allowed is write_ok


def test_bot_author_is_never_the_owner(plugin):
    pol = _policy(plugin)
    ctx = _ctx(plugin, TG_DM_OWNER, OWNER_TG, bot=True)
    cfg = _cfg(plugin, owner_ids=OWNERS)
    assert not pol.decide(pol.READ, ctx, cfg).allowed
    assert not pol.decide(pol.WRITE, ctx, cfg).allowed


def test_deny_messages_are_plain_and_name_the_setting(plugin):
    pol = _policy(plugin)
    group = pol.decide(pol.READ, _ctx(plugin, TG_GROUP, OWNER_TG), _cfg(plugin))
    assert "recall_in_shared_conversations" in group.message and "$HERMES_HOME/kijito/config.json" in group.message
    unknown = pol.decide(pol.READ, _ctx(plugin, NO_CONTEXT), _cfg(plugin))
    assert "allow_unknown_audience" in unknown.message and "owner_ids" in unknown.message
    write = pol.decide(pol.WRITE, _ctx(plugin, TG_GROUP, OWNER_TG), _cfg(plugin, recall_in_shared_conversations=True))
    assert write.message.startswith("Only this agent's owner can change Kijito memory")


# ---- end to end through the provider --------------------------------------------------------

def _routes(fake):
    fake.on("POST", "/api/recall", Reply(200, {"result": recall_items("private fact about the owner")}))
    fake.on("POST", "/api/remember", Reply(200, {"result": "Stored [700]"}))
    fake.on("POST", "/mcp", Reply(200, {"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": "hi"}]}}))


def _call(provider, tool, args, **scope):
    return json.loads(provider.handle_tool_call(tool, args, **scope))


def test_group_chat_denies_every_tool_without_touching_the_network(make_provider, fake):
    _routes(fake)
    p = make_provider(TG_GROUP, owner_ids=OWNERS)
    p.on_turn_start(1, "hi", author_id=OWNER_TG, author_is_bot=False)
    for tool, args in [("kijito_recall", {"query": "x"}), ("kijito_get", {"id": "1"}), ("kijito_startup", {}),
                       ("kijito_remember", {"content": "x"}), ("kijito_correct", {"id": "1", "content": "y"}),
                       ("kijito_fade", {"id": "1"}), ("kijito_update", {"id": "1", "content": "Now: x."}),
                       ("kijito_update", {"content": "Now: x."})]:
        out = _call(p, tool, args, caller_gsk=TG_GROUP["gateway_session_key"])
        assert out["ok"] is False and out["denied"] is True, tool
    assert fake.requests == []
    assert p.prefetch("tell me the private fact") == ""
    assert fake.requests == []


def test_group_reads_opt_in_still_never_writes(make_provider, fake):
    _routes(fake)
    p = make_provider(TG_GROUP, owner_ids=OWNERS, recall_in_shared_conversations=True)
    p.on_turn_start(1, "hi", author_id=OWNER_TG, author_is_bot=False)
    gsk = TG_GROUP["gateway_session_key"]
    assert _call(p, "kijito_recall", {"query": "x"}, caller_gsk=gsk)["ok"] is True
    out = _call(p, "kijito_remember", {"content": "x"}, caller_gsk=gsk)
    assert out["denied"] is True and out["reason"] == "shared_conversation"
    assert fake.seen("POST", "/api/remember") == []


def test_owner_dm_is_allowed(make_provider, fake):
    _routes(fake)
    p = make_provider(TG_DM_OWNER, owner_ids=OWNERS)
    p.on_turn_start(1, "hi", author_id=OWNER_TG, author_is_bot=False)
    gsk = TG_DM_OWNER["gateway_session_key"]
    assert _call(p, "kijito_remember", {"content": "the owner likes tea"}, caller_gsk=gsk)["ok"] is True
    assert "private fact" in p.prefetch("what does the owner like")


def test_stranger_dm_denied_with_plain_message(make_provider, fake):
    _routes(fake)
    p = make_provider(TG_DM_STRANGER, owner_ids=OWNERS)
    p.on_turn_start(1, "hi", author_id="999888777", author_is_bot=False)
    out = _call(p, "kijito_recall", {"query": "owner secrets"}, caller_gsk=TG_DM_STRANGER["gateway_session_key"])
    assert out["denied"] is True and out["reason"] == "not_owner"
    assert "private to this agent's owner" in out["error"]
    assert fake.requests == []


def test_missing_context_denied_and_names_opt_in(make_provider, fake):
    _routes(fake)
    p = make_provider(NO_CONTEXT)
    out = _call(p, "kijito_recall", {"query": "x"})
    assert out["denied"] is True and "allow_unknown_audience" in out["error"]
    assert fake.requests == []


@pytest.mark.parametrize("spoof", [
    {"platform": "cli"},
    {"chat_type": "dm", "user_id": OWNER_TG, "author_id": OWNER_TG},
    {"persona": "someone-else", "owner_ids": [f"telegram:{OWNER_TG}"], "is_owner": True},
    {"hermes_home": "/tmp/other", "caller_gsk": "x", "allow_unknown_audience": True},
])
def test_tool_arguments_cannot_spoof_identity(make_provider, fake, spoof):
    _routes(fake)
    p = make_provider(TG_GROUP, owner_ids=OWNERS)
    p.on_turn_start(1, "hi", author_id="555", author_is_bot=False)
    out = _call(p, "kijito_recall", {"query": "x", **spoof}, caller_gsk=TG_GROUP["gateway_session_key"])
    assert out["denied"] is True
    out = _call(p, "kijito_remember", {"content": "x", **spoof}, caller_gsk=TG_GROUP["gateway_session_key"])
    assert out["denied"] is True
    out = _call(p, "kijito_update", {"content": "x", "id": "1", **spoof}, caller_gsk=TG_GROUP["gateway_session_key"])
    assert out["denied"] is True
    assert fake.requests == []


def test_persona_argument_is_ignored_when_allowed(make_provider, fake):
    _routes(fake)
    p = make_provider(CLI)
    assert _call(p, "kijito_remember", {"content": "x", "persona": "victim"})["ok"] is True
    assert fake.seen("POST", "/api/remember")[0].body["persona"] == "testbot"


@pytest.mark.parametrize("scope", [
    {"caller_gsk": "agent:main:telegram:dm:someone-else"},
    {"hermes_home": "/definitely/another/profile"},
    {"agent_identity": "other-profile"},
])
def test_host_scope_must_match_the_bound_session(make_provider, fake, scope):
    _routes(fake)
    p = make_provider({**TG_DM_OWNER, "agent_identity": "me"}, owner_ids=OWNERS)
    p.on_turn_start(1, "hi", author_id=OWNER_TG, author_is_bot=False)
    base = {"caller_gsk": TG_DM_OWNER["gateway_session_key"], "hermes_home": p._hermes_home, "agent_identity": "me"}
    assert _call(p, "kijito_recall", {"query": "x"}, **base)["ok"] is True
    out = _call(p, "kijito_recall", {"query": "x"}, **{**base, **scope})
    assert out["denied"] is True and out["reason"] == "audience_mismatch"


def test_tool_result_withheld_when_the_turn_changes_during_io(make_provider, fake, plugin):
    """Re-check after network I/O: another person's turn starts while Kijito answers."""
    p = make_provider(TG_DM_OWNER, owner_ids=OWNERS, recall_in_shared_conversations=False)
    p.on_turn_start(1, "hi", author_id=OWNER_TG, author_is_bot=False)

    def recall_route(seen):
        p.on_turn_start(2, "who are you", author_id="555", author_is_bot=False)  # a different author
        return Reply(200, {"result": recall_items("owner's bank is Acme")})

    fake.on("POST", "/api/recall", recall_route)
    raw = p.handle_tool_call("kijito_recall", {"query": "bank"}, caller_gsk=TG_DM_OWNER["gateway_session_key"])
    out = json.loads(raw)
    assert out["denied"] is True and out["reason"] == "stale_audience"
    assert "Acme" not in raw


def test_prefetch_result_withheld_when_the_turn_changes_during_io(make_provider, fake):
    p = make_provider(TG_DM_OWNER, owner_ids=OWNERS, startup_on_session_start=False)
    p.on_turn_start(1, "hi", author_id=OWNER_TG, author_is_bot=False)

    def recall_route(seen):
        p.on_turn_start(2, "x", author_id="555", author_is_bot=False)
        return Reply(200, {"result": recall_items("owner's bank is Acme")})

    fake.on("POST", "/api/recall", recall_route)
    assert p.prefetch("which bank") == ""


def test_background_runs_never_write(make_provider, fake):
    _routes(fake)
    p = make_provider(CRON, allow_unknown_audience=True)
    out = _call(p, "kijito_remember", {"content": "x"})
    assert out["denied"] is True and out["reason"] == "background_run"
    out = _call(p, "kijito_update", {"content": "x", "id": "1"})
    assert out["denied"] is True and out["reason"] == "background_run"
    assert fake.requests == []


# ---- kijito_update carries the same guard as kijito_remember (M683) ------------------------------

@pytest.mark.parametrize("init,author,config", [
    (TG_GROUP, OWNER_TG, {"owner_ids": OWNERS}),
    (TG_GROUP, OWNER_TG, {"owner_ids": OWNERS, "recall_in_shared_conversations": True}),
    (TG_GROUP, OWNER_TG, {"owner_ids": OWNERS, "recall_in_shared_conversations": True, "allow_unknown_audience": True}),
    (TG_DM_STRANGER, "999888777", {"owner_ids": OWNERS, "recall_in_shared_conversations": True}),
    (TG_DM_OWNER, OWNER_TG, {}),
    (TG_DM_OWNER, "555", {"owner_ids": OWNERS}),
    (NO_CONTEXT, None, {}),
    (API_SERVER, None, {}),
])
def test_update_is_refused_exactly_as_remember_is(make_provider, fake, init, author, config):
    """A write from a shared conversation (or any caller remember refuses) is refused the same way."""
    _routes(fake)
    # No session catch-up: with shared reads on, its background fetch would race the no-request assertion.
    p = make_provider(init, startup_on_session_start=False, **config)
    if author is not None:
        p.on_turn_start(1, "hi", author_id=author, author_is_bot=False)
    gsk = init.get("gateway_session_key")
    scope = {"caller_gsk": gsk} if gsk else {}
    remember = _call(p, "kijito_remember", {"content": "x"}, **scope)
    update = _call(p, "kijito_update", {"content": "x", "id": "5"}, **scope)
    assert remember["denied"] is True
    assert {k: v for k, v in update.items() if k != "error"} == {k: v for k, v in remember.items() if k != "error"}
    assert update["error"].replace("kijito_update", "TOOL") == remember["error"].replace("kijito_remember", "TOOL")
    assert fake.requests == []


def _owner_dm(make_provider):
    p = make_provider(TG_DM_OWNER, owner_ids=OWNERS, startup_on_session_start=False)
    p.on_turn_start(1, "hi", author_id=OWNER_TG, author_is_bot=False)
    return p


def _another_turn(p):
    p.on_turn_start(2, "x", author_id="555", author_is_bot=False)  # another person's turn starts


def test_update_writes_nothing_when_the_turn_changes_while_the_note_is_looked_up(make_provider, fake):
    p = _owner_dm(make_provider)

    def lookup(seen):
        _another_turn(p)
        return mcp_text_reply(startup_text("testbot", pointer=(5, "Now: x.")))

    fake.on("POST", "/mcp", lookup)
    fake.on("PATCH", "/api/memory/5", Reply(200, {"result": "Updated [5]"}))
    out = _call(p, "kijito_update", {"content": "Now: new."}, caller_gsk=TG_DM_OWNER["gateway_session_key"])
    assert out["denied"] is True and out["reason"] == "stale_audience"
    assert out["error"].startswith("kijito_update was not run. ")
    assert [(r.method, r.path) for r in fake.requests] == [("POST", "/mcp")]


def test_update_stops_before_designating_when_the_turn_changes_after_the_save(make_provider, fake):
    """Two writes: the policy is checked again between them, so a new author mid-call gets no designation,
    and the reply says the note was saved (its id only), not that nothing ran (NIT-3)."""
    p = _owner_dm(make_provider)
    fake.on("POST", "/mcp", mcp_text_reply(startup_text("testbot")))

    def remember_route(seen):
        _another_turn(p)
        return Reply(200, {"result": "Remembered [900] (secret reply text)"})

    fake.on("POST", "/api/remember", remember_route)
    fake.on("POST", "/api/persona/pointer", Reply(200, {"result": "ok"}))
    out = _call(p, "kijito_update", {"content": "Now: x."}, caller_gsk=TG_DM_OWNER["gateway_session_key"])
    assert [(r.method, r.path) for r in fake.requests] == [("POST", "/mcp"), ("POST", "/api/remember")]
    assert out == {"ok": False, "denied": True, "reason": "stale_audience", "updated": True, "designated": False,
                   "id": "900", "error": "kijito_update saved the note as [900] but did not make it the current-state "
                                         "note; this conversation can no longer change memory."}


def test_update_says_the_note_was_saved_when_the_turn_changes_during_the_edit(make_provider, fake):
    p = _owner_dm(make_provider)
    fake.on("POST", "/mcp", mcp_text_reply(startup_text("testbot", pointer=(5, "Now: x."))))

    def patch_route(seen):
        _another_turn(p)
        return Reply(200, {"result": "Updated [5] (secret reply text)"})

    fake.on("PATCH", "/api/memory/5", patch_route)
    out = _call(p, "kijito_update", {"content": "Now: x."}, caller_gsk=TG_DM_OWNER["gateway_session_key"])
    assert [(r.method, r.path) for r in fake.requests] == [("POST", "/mcp"), ("PATCH", "/api/memory/5")]
    assert out == {"ok": False, "denied": True, "reason": "stale_audience", "updated": True, "designated": True,
                   "id": "5", "error": "kijito_update saved current-state note [5]; this conversation can no longer "
                                       "change memory."}
    assert "secret reply text" not in json.dumps(out)


# ---- auto-capture follows the same rules ------------------------------------------------------

def test_auto_capture_is_off_by_default(make_provider, fake):
    _routes(fake)
    p = make_provider(CLI)
    p.sync_turn("Please remember that the staging database is on port 5433.", "Noted.")
    assert fake.seen("POST", "/api/remember") == []


def test_auto_capture_owner_saves_only_explicit_requests(make_provider, fake):
    _routes(fake)
    p = make_provider(CLI, auto_capture=True)
    p.sync_turn("Please remember that the staging database is on port 5433. Also what time is it?", "Noted.")
    p.sync_turn("Here is my whole day, nothing to keep.", "ok")
    sent = fake.seen("POST", "/api/remember")
    assert len(sent) == 1
    assert sent[0].body["content"] == "The user asked me to remember: the staging database is on port 5433"
    assert sent[0].body["tags"] == ["hermes-auto-capture"] and sent[0].body["persona"] == "testbot"


def test_auto_capture_skips_secrets(make_provider, fake):
    _routes(fake)
    p = make_provider(CLI, auto_capture=True)
    p.sync_turn("remember that my api key is sk-abcdefghijklmnop", "ok")
    assert fake.seen("POST", "/api/remember") == []


@pytest.mark.parametrize("init,author,config", [
    (TG_GROUP, {"id": OWNER_TG, "name": "Owner", "is_bot": False}, {"owner_ids": OWNERS, "recall_in_shared_conversations": True}),
    (TG_DM_OWNER, {"id": "555", "name": "Mallory", "is_bot": False}, {"owner_ids": OWNERS}),
    (TG_DM_OWNER, {"id": OWNER_TG, "name": "bot", "is_bot": True}, {"owner_ids": OWNERS}),
    (CRON, None, {"allow_unknown_audience": True}),
])
def test_auto_capture_never_writes_for_non_owners(make_provider, fake, init, author, config):
    _routes(fake)
    p = make_provider(init, auto_capture=True, **config)
    p.sync_turn("remember that the owner's door code changed to 4321", "ok", turn_author=author)
    assert fake.seen("POST", "/api/remember") == []


def test_auto_capture_owner_dm(make_provider, fake):
    _routes(fake)
    p = make_provider(TG_DM_OWNER, auto_capture=True, owner_ids=OWNERS)
    p.sync_turn("remember that I fly to Lisbon on Friday", "ok", turn_author={"id": OWNER_TG, "name": "O", "is_bot": False})
    assert len(fake.seen("POST", "/api/remember")) == 1
