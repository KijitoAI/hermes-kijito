"""Shared test helpers (importable from test modules; conftest puts this directory on sys.path)."""

from __future__ import annotations

import json
from pathlib import Path

TEST_KEY = "kjt_TESTKEY_0123456789abcdefABCDEF"
OWNER_TG = "111222333"


def write_config(home: Path, **values) -> None:
    (home / "kijito").mkdir(exist_ok=True)
    (home / "kijito" / "config.json").write_text(json.dumps(values), encoding="utf-8")


def recall_items(*contents, start=100):
    return [{"id": start + i, "score": 0.9 - i / 100, "content": c, "owner": "testbot", "created": "2026-12-01T10:00:00Z"}
            for i, c in enumerate(contents)]


# Host contexts, exactly as Hermes's initialize() keywords would carry them.
CLI = {"platform": "cli"}
TUI = {"platform": "tui"}
TG_DM_OWNER = {"platform": "telegram", "chat_type": "dm", "user_id": OWNER_TG, "chat_id": OWNER_TG,
               "gateway_session_key": "agent:main:telegram:dm:111222333"}
TG_DM_STRANGER = {"platform": "telegram", "chat_type": "dm", "user_id": "999888777", "chat_id": "999888777",
                  "gateway_session_key": "agent:main:telegram:dm:999888777"}
TG_GROUP = {"platform": "telegram", "chat_type": "group", "user_id": OWNER_TG, "chat_id": "-100500",
            "gateway_session_key": "agent:main:telegram:group:-100500"}
DISCORD_CHANNEL = {"platform": "discord", "chat_type": "channel", "user_id": "42", "chat_id": "7"}
NO_CONTEXT = {"platform": ""}
API_SERVER = {"platform": "api_server"}
CRON = {"platform": "cron", "agent_context": "cron"}


# ---- a kijito_startup reply in Kijito's real order and size -----------------------------------------
# The unclaimed-account notice, the 2,717-character usage guide, the identity section, then the persona's
# current-state section (or, without one, a line in "Your Session" saying none is designated), then recall.
# Texts are copied from the Kijito engine into tests/fixtures/kijito-startup.json.

STARTUP_TEXTS = json.loads((Path(__file__).resolve().parent / "fixtures" / "kijito-startup.json").read_text(encoding="utf-8"))
_fence_nonce = [0]


def fence(body: str, *, source: str, item_id=None, trust: str = "memory-content", inline: bool = False) -> str:
    """The engine's fence() around author-written text."""
    _fence_nonce[0] += 1
    n = f"n{_fence_nonce[0]:08x}"
    open_marker = f"⟦UNTRUSTED{f' id={item_id}' if item_id is not None else ''} src={source} trust={trust} n={n}⟧"
    close_marker = f"⟦/UNTRUSTED n={n}⟧"
    if inline:
        return f"{open_marker} {' '.join(body.split())} {close_marker}"
    return f"{open_marker}\n{body}\n{close_marker}"


def startup_text(persona: str = "testbot", *, pointer=None, recall=(), withheld: bool = False,
                 pointer_render: str = "") -> str:
    """``pointer`` is ``(id, content)`` for a designated current-state note; ``recall`` is ``[(id, content)]``;
    ``pointer_render`` is the engine's state for the note: "" (live), "missing", "not_yours", "retired", "faded"."""
    sections = [STARTUP_TEXTS["accountNotice"], STARTUP_TEXTS["essentialGuide"],
                "\n".join(["## Your Identity\n",
                           "Persona: " + fence(persona, source="persona-label", trust="persona-label", inline=True),
                           "Project: (global)"])]
    if withheld:
        sections.append(f"## Your Session\nPersona: {persona}\nProject: (global)\nCapabilities: you HAVE [remember, update]")
        sections.append("## Memory content withheld\nThis session does not hold the 'recall' capability (the memory.read "
                        "scope), so this briefing leaves out everything read from your memories and mailboxes.")
        return "\n\n".join(sections)
    if pointer is not None:
        note_id, content = pointer
        head = f"## Your current state (pointer [{note_id}])\n"
        nudge_base = STARTUP_TEXTS["noPointerNudge"].replace("{persona}", persona).split(" None of your live memories")[0]
        if pointer_render == "missing":
            sections.append(head + STARTUP_TEXTS["pointerMissing"].replace("{id}", str(note_id)).replace("{persona}", persona))
        elif pointer_render == "not_yours":
            sections.append(head + STARTUP_TEXTS["pointerMismatch"].replace("{id}", str(note_id)) + "\n" + nudge_base)
        else:
            marker = {"retired": [STARTUP_TEXTS["retiredBelievedFalse"]], "faded": [STARTUP_TEXTS["retiredFaded"]]}
            sections.append("\n".join([head, STARTUP_TEXTS["fencePreamble"] + "\n", STARTUP_TEXTS["pointerDesignated"] + "\n",
                                       f"[{note_id}] imp=0.50 (2026-12-15T10:00:00+00:00)",
                                       *marker.get(pointer_render, []),
                                       fence(content, source=f"persona:{persona}", item_id=note_id)]))
    nudge = "" if pointer is not None else "\n" + STARTUP_TEXTS["noPointerNudge"].replace("{persona}", persona)
    sections.append(f"## Your Session\nPersona: {persona}\nProject: (global)\nForgetting: halflife=30d, permanent "
                    f"threshold=0.85\nCapabilities: full (recall, remember, update, correct, fade, dream, hive){nudge}")
    if recall:
        sections.append("## Recall\n\n" + "\n".join(
            f"[{rid}] 0.812 {persona}: " + fence(content, source=f"persona:{persona}", item_id=rid) for rid, content in recall))
    return "\n\n".join(sections)
