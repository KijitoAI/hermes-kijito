"""What `hermes memory status` and `hermes kijito status` show. Never the key."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Optional

from ._client import KijitoClient, KijitoError
from ._config import KEY_ENV_VAR, default_persona, load_config
from ._redact import Redactor


def status_summary(home: str, get_secret: Callable[[str], Optional[str]]) -> Dict[str, Any]:
    cfg = load_config(home)
    try:
        api_key = (get_secret(KEY_ENV_VAR) or "").strip()
    except Exception:
        api_key = ""
    if not api_key:
        connection = "no API key (run `hermes memory setup kijito`)"
    else:
        redactor = Redactor()
        try:
            KijitoClient(base_url=cfg.base_url, api_key=api_key, timeout=5.0, redactor=redactor).verify_key()
            connection = "connected"
        except KijitoError as exc:
            connection = "key refused" if exc.status in (401, 403) else f"unreachable ({redactor(exc)[:120]})"
    return {
        "connection": connection,
        "persona": cfg.persona or f"{default_persona(profile_name(home))} (default)",
        "base_url": cfg.base_url,
        "auto_recall": "on" if cfg.auto_recall else "off",
        "auto_capture": "on" if cfg.auto_capture else "off",
        "owner_ids": ", ".join(cfg.owner_ids) or "(none: messaging chats are denied until set)",
        "recall_in_shared_conversations": cfg.recall_in_shared_conversations,
        "allow_unknown_audience": cfg.allow_unknown_audience,
    }


def profile_name(home: str) -> str:
    """``<name>`` for a ``.../profiles/<name>`` home (a named Hermes profile), else ``""``."""
    path = Path(home)
    return path.name if path.parent.name == "profiles" else ""
