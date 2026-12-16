"""River's ruling on the fold (2026-12-16): the provider calls kijito_startup at most once per conversation,
and that call is the conversation's own catch-up. kijito_update reads the current-state note from it, or
from its own designation; if it runs before the catch-up, it runs that one startup itself. (Kijito's
startup records second_session_at whenever it sees an earlier memory of the person's own, so a second
startup in one conversation reads as a second session.)"""

from __future__ import annotations

import json
import threading

import pytest

from fake_kijito import Reply, mcp_text_reply
from helpers import CLI, startup_text


def stateful(fake, *, fail_startups: int = 0, startup_delay: float = 0.0, fail_pointers: int = 0,
             correct_reply_without_id: bool = False):
    """A small stateful Kijito: notes get ids, set_pointer designates one, startup shows it like Kijito does,
    and a correction moves the designation to itself (engine pointers.follow_correction)."""
    state = {"notes": {}, "pointers": {}, "renders": {}, "next": 900, "fail": fail_startups, "startups": [],
             "fail_pointers": fail_pointers}
    lock = threading.Lock()

    def startup(seen):
        persona = seen.body["params"]["arguments"]["persona"]
        with lock:
            state["startups"].append(persona)
            if state["fail"]:
                state["fail"] -= 1
                return Reply(503, {"error": "restarting"}, delay=startup_delay)
            note = state["pointers"].get(persona)
            pointer = (note, state["notes"].get(note, "")) if note else None
        reply = mcp_text_reply(startup_text(persona, pointer=pointer, pointer_render=state["renders"].get(persona, "")))
        reply.delay = startup_delay
        return reply

    def remember(seen):
        with lock:
            memory_id = state["next"]
            state["next"] += 1
            state["notes"][memory_id] = seen.body["content"]
        return Reply(200, {"result": f"Remembered [{memory_id}] (persona={seen.body['persona']})"})

    def set_pointer(seen):
        if state["fail_pointers"]:
            state["fail_pointers"] -= 1
            return Reply(503, {"error": "restarting"})
        state["pointers"][seen.body["persona"]] = int(seen.body["memory_id"])
        return Reply(200, {"result": f"Designated memory [{seen.body['memory_id']}] as the current-state pointer."})

    def patch(seen):
        memory_id = int(seen.path.rsplit("/", 1)[1])
        state["notes"][memory_id] = seen.body["content"]
        return Reply(200, {"result": f"Updated [{memory_id}]"})

    def correct(seen):
        original = int(seen.path.split("/")[3])
        with lock:
            correction = state["next"]
            state["next"] += 1
            state["notes"][correction] = seen.body["content"]
            for who, note in list(state["pointers"].items()):
                if note == original:
                    state["pointers"][who] = correction
        text = "Corrected." if correct_reply_without_id else f"Correction [{correction}] replaces [{original}]"
        return Reply(200, {"result": text})

    fake.on("POST", "/mcp", startup)
    fake.on("POST", "/api/recall", Reply(200, {"result": []}))
    for memory_id in list(range(100, 110)) + list(range(700, 800)) + list(range(900, 920)):
        fake.on("POST", f"/api/memory/{memory_id}/correct", correct)
    fake.on("POST", "/api/remember", remember)
    fake.on("POST", "/api/persona/pointer", set_pointer)
    for memory_id in list(range(700, 800)) + list(range(900, 920)):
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


# ---- fold 3 -----------------------------------------------------------------------------------------

def correct(p, args):
    return json.loads(p.handle_tool_call("kijito_correct", args, hermes_home=p._hermes_home))


def test_high_a_update_after_correcting_the_note_edits_the_correction_not_the_retired_note(make_provider, fake):
    state = stateful(fake)
    p = make_provider(CLI)
    turn(p, 1)
    note = update(p, {"content": "Now: one."})["id"]
    fixed = correct(p, {"id": note, "content": "Now: corrected."})
    assert state["pointers"]["testbot"] == int(fixed["id"])
    out = update(p, {"content": "Now: two."})
    assert out["ok"] is True and out["id"] == fixed["id"] and out["created"] is False
    assert state["notes"][int(note)] == "Now: one."  # the retired record is untouched
    assert state["notes"][int(fixed["id"])] == "Now: two."
    old = update(p, {"id": note, "content": "x"})
    assert old["reason"] == "not_current_state_note" and old["current_state_note"] == fixed["id"]
    assert len(state["startups"]) == 1


def test_high_a_a_correction_of_another_memory_leaves_the_note_alone(make_provider, fake):
    state = stateful(fake)
    p = make_provider(CLI)
    turn(p, 1)
    note = update(p, {"content": "Now: one."})["id"]
    correct(p, {"id": "101", "content": "an unrelated fix"})
    assert update(p, {"content": "Now: two."})["id"] == note


def test_high_a_a_correction_reply_without_an_id_makes_update_refuse(make_provider, fake):
    stateful(fake, correct_reply_without_id=True)
    p = make_provider(CLI)
    turn(p, 1)
    note = update(p, {"content": "Now: one."})["id"]
    correct(p, {"id": note, "content": "Now: corrected."})
    before = len(writes(fake))
    out = update(p, {"content": "Now: two."})
    assert out["ok"] is False and out["reason"] == "pointer_unreadable"
    assert len(writes(fake)) == before


@pytest.mark.parametrize("render,why", [
    ("missing", "no longer in your Kijito account"),
    ("not_yours", "another persona's memory"),
    ("retired", "retired as believed-false (kept for the record)"),
])
def test_nit_a_a_note_the_engine_shows_as_not_editable_is_refused(make_provider, fake, render, why):
    state = stateful(fake)
    state["pointers"]["testbot"] = 777
    state["notes"][777] = "a known-wrong claim kept for audit"
    state["renders"]["testbot"] = render
    p = make_provider(CLI)
    turn(p, 1)
    out = update(p, {"content": "Now: x."})
    assert out == {"ok": False, "refused": True, "reason": "note_not_editable", "current_state_note": "777",
                   "error": f"kijito_update was not run: your current-state note [777] is {why}, so it cannot be "
                            "edited and nothing was changed."}
    assert writes(fake) == [] and state["notes"][777] == "a known-wrong claim kept for audit"


def test_nit_a_a_faded_note_is_still_edited(make_provider, fake):
    state = stateful(fake)
    state["pointers"]["testbot"] = 778
    state["notes"][778] = "Now: old."
    state["renders"]["testbot"] = "faded"
    p = make_provider(CLI)
    turn(p, 1)
    assert update(p, {"content": "Now: fresh."})["id"] == "778"
    assert writes(fake) == [("PATCH", "/api/memory/778")]


def test_nit_d_a_failed_designation_is_retried_on_the_same_note(make_provider, fake):
    state = stateful(fake, fail_pointers=1)
    p = make_provider(CLI)
    turn(p, 1)
    first = update(p, {"content": "Now: one."})
    assert first["ok"] is False and first["id"] == "900" and first["designated"] is False
    second = update(p, {"content": "Now: two."})
    assert second["ok"] is True and second["id"] == "900" and second["designated"] is True and second["created"] is False
    assert writes(fake) == [("POST", "/api/remember"), ("POST", "/api/persona/pointer"),
                            ("PATCH", "/api/memory/900"), ("POST", "/api/persona/pointer")]
    assert state["pointers"]["testbot"] == 900 and state["notes"][900] == "Now: two."
    third = update(p, {"content": "Now: three."})
    assert third["ok"] is True and third["id"] == "900"
    assert [w for w in writes(fake) if w == ("POST", "/api/remember")] == [("POST", "/api/remember")]


def test_medium_a_the_catch_up_drops_the_start_each_session_line(make_provider, fake):
    stateful(fake)
    p = make_provider(CLI)
    block = turn(p, 1)
    assert "<kijito-catch-up>" in block and "**Start each session:**" not in block


def test_medium_a_only_the_servers_own_start_each_session_line_is_dropped(plugin):
    import importlib
    fmt = importlib.import_module(f"{plugin.__name__}._format")
    own = "**Start each session:** call `kijito_startup` (my own note says so)"
    block = fmt.build_startup_block(startup_text("testbot", pointer=(5, own)), 8000)
    assert f"> {own}" in block  # inside the note's fence: kept as written
    assert block.count("**Start each session:**") == 1
    assert "**Find things:**" in block  # the rest of the guide stays


def test_remember_description_matches_kijito_now(plugin):
    schema = next(s for s in plugin.KijitoMemoryProvider().get_tool_schemas() if s["name"] == "kijito_remember")
    assert "about 0.5 is useful context, and 0.85 and above is for rules that must never be forgotten" in schema["description"]
    assert "Nothing leaves recall on its own: a memory goes only when it is faded or corrected." in schema["description"]
    assert "fades with time" not in schema["description"]
