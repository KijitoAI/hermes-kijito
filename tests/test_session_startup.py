"""River's ruling on the fold (2026-12-16): the provider calls kijito_startup at most once per conversation,
and that call is the conversation's own catch-up. kijito_update reads the current-state note from it, or
from its own designation; if it runs before the catch-up, it runs that one startup itself. (Kijito's
startup records second_session_at whenever it sees an earlier memory of the person's own, so a second
startup in one conversation reads as a second session.)"""

from __future__ import annotations

import json
import threading

from fake_kijito import Reply, mcp_text_reply
from helpers import CLI, startup_text


def stateful(fake, *, fail_startups: int = 0, startup_delay: float = 0.0):
    """A small stateful Kijito: notes get ids, set_pointer designates one, startup shows it like Kijito does."""
    state = {"notes": {}, "pointers": {}, "next": 900, "fail": fail_startups, "startups": []}
    lock = threading.Lock()

    def startup(seen):
        persona = seen.body["params"]["arguments"]["persona"]
        with lock:
            state["startups"].append(persona)
            if state["fail"]:
                state["fail"] -= 1
                return Reply(503, {"error": "restarting"}, delay=startup_delay)
            note = state["pointers"].get(persona)
            pointer = (note, state["notes"][note]) if note else None
        reply = mcp_text_reply(startup_text(persona, pointer=pointer))
        reply.delay = startup_delay
        return reply

    def remember(seen):
        with lock:
            memory_id = state["next"]
            state["next"] += 1
            state["notes"][memory_id] = seen.body["content"]
        return Reply(200, {"result": f"Remembered [{memory_id}] (persona={seen.body['persona']})"})

    def set_pointer(seen):
        state["pointers"][seen.body["persona"]] = int(seen.body["memory_id"])
        return Reply(200, {"result": f"Designated memory [{seen.body['memory_id']}] as the current-state pointer."})

    def patch(seen):
        memory_id = int(seen.path.rsplit("/", 1)[1])
        state["notes"][memory_id] = seen.body["content"]
        return Reply(200, {"result": f"Updated [{memory_id}]"})

    fake.on("POST", "/mcp", startup)
    fake.on("POST", "/api/recall", Reply(200, {"result": []}))
    fake.on("POST", "/api/remember", remember)
    fake.on("POST", "/api/persona/pointer", set_pointer)
    for memory_id in range(900, 920):
        fake.on("PATCH", f"/api/memory/{memory_id}", patch)
    return state


def update(p, args):
    return json.loads(p.handle_tool_call("kijito_update", args, hermes_home=p._hermes_home))


def turn(p, n, text="where were we"):
    p.on_turn_start(n, text, author_id=None, author_is_bot=False)
    return p.prefetch(text)


def writes(fake):
    return [(r.method, r.path) for r in fake.requests
            if r.method == "PATCH" or r.path in ("/api/remember", "/api/persona/pointer")]


def test_a_catch_up_then_three_updates_make_exactly_one_startup(make_provider, fake):
    state = stateful(fake)
    p = make_provider(CLI)
    assert "<kijito-catch-up>" in turn(p, 1)
    a = update(p, {"content": "Now: one."})
    b = update(p, {"content": "Now: two."})
    c = update(p, {"id": a["id"], "content": "Now: three."})
    assert state["startups"] == ["testbot"]
    assert [(r["ok"], r["created"]) for r in (a, b, c)] == [(True, True), (True, False), (True, False)]
    assert writes(fake) == [("POST", "/api/remember"), ("POST", "/api/persona/pointer"),
                            ("PATCH", "/api/memory/900"), ("PATCH", "/api/memory/900")]
    assert state["notes"][900] == "Now: three."
    turn(p, 2, "and now")
    assert len(state["startups"]) == 1  # later turns do not run it again


def test_update_before_the_catch_up_runs_the_one_startup_and_the_catch_up_is_not_rerun(make_provider, fake):
    state = stateful(fake)
    p = make_provider(CLI)
    first = update(p, {"content": "Now: one."})
    assert first["ok"] is True and first["created"] is True
    assert len(state["startups"]) == 1
    later = turn(p, 1)
    assert "<kijito-catch-up>" not in later
    second = update(p, {"content": "Now: two."})
    assert second["ok"] is True and second["created"] is False and second["id"] == "900"
    assert len(state["startups"]) == 1


def test_a_second_conversation_makes_its_own_one_call(make_provider, fake):
    state = stateful(fake)
    p = make_provider(CLI)
    turn(p, 1)
    update(p, {"content": "Now: one."})
    assert len(state["startups"]) == 1
    p.on_session_switch("s-2", reset=True)
    second = turn(p, 1, "a new conversation")
    assert len(state["startups"]) == 2
    assert second.split("\n")[2] == "Current-state note: [900]"
    out = update(p, {"content": "Now: from conversation two."})
    assert out["ok"] is True and out["id"] == "900" and out["created"] is False
    assert len(state["startups"]) == 2


def test_an_update_during_a_running_catch_up_waits_for_that_same_call(make_provider, fake):
    state = stateful(fake, startup_delay=0.6)
    p = make_provider(CLI, recall_timeout_ms=300)
    assert "<kijito-catch-up>" not in turn(p, 1, "first question here")  # the catch-up is still running
    out = update(p, {"content": "Now: x."})
    assert out["ok"] is True and out["created"] is True
    assert len(state["startups"]) == 1


def test_after_a_failed_catch_up_update_runs_the_startup_again(make_provider, fake):
    state = stateful(fake, fail_startups=1)
    p = make_provider(CLI)
    assert "<kijito-catch-up>" not in turn(p, 1)
    out = update(p, {"content": "Now: x."})
    assert out["ok"] is True and out["created"] is True
    assert len(state["startups"]) == 2  # the failed one returned nothing
    update(p, {"content": "Now: y."})
    assert len(state["startups"]) == 2


def test_a_failed_look_up_writes_nothing(make_provider, fake):
    stateful(fake, fail_startups=5)
    p = make_provider(CLI, startup_on_session_start=False)
    out = update(p, {"content": "Now: x."})
    assert out["ok"] is False and out["reason"] == "pointer_unreadable" and out["status"] == 503
    assert writes(fake) == []


def test_each_persona_makes_its_own_call(plugin, home, fake, monkeypatch):
    from helpers import TEST_KEY, write_config
    state = stateful(fake)
    monkeypatch.setenv("KIJITO_API_KEY", TEST_KEY)
    providers = []
    for persona in ("alpha", "beta"):
        write_config(home, base_url=fake.base_url, persona=persona, startup_on_session_start=False)
        provider = plugin.KijitoMemoryProvider()
        provider.initialize("s-1", platform="cli", hermes_home=str(home), agent_context="primary")
        providers.append(provider)
    for provider in providers + providers:
        assert update(provider, {"content": "Now: x."})["ok"] is True
    assert state["startups"] == ["alpha", "beta"]
    assert state["pointers"] == {"alpha": 900, "beta": 901}


def test_two_updates_at_once_save_one_note_not_two(make_provider, fake):
    state = stateful(fake, startup_delay=0.2)
    p = make_provider(CLI, startup_on_session_start=False)
    results = []
    threads = [threading.Thread(target=lambda c=c: results.append(update(p, {"content": c})))
               for c in ("Now: one.", "Now: two.")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(r["created"] for r in results) == [False, True]
    assert [w for w in writes(fake) if w == ("POST", "/api/remember")] == [("POST", "/api/remember")]
    assert len(state["startups"]) == 1
