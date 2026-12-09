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
