"""Provider config: ``$HERMES_HOME/kijito/config.json`` (also the dashboard panel's file).

The API key is never here: it lives in the profile's ``.env`` as ``KIJITO_API_KEY`` and is read
through Hermes's secret scope.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from ._client import DEFAULT_BASE_URL, normalize_base_url

PROVIDER_NAME = "kijito"
KEY_ENV_VAR = "KIJITO_API_KEY"
FALLBACK_PERSONA = "hermes"
# The tag Kijito's own setup text puts on its setup records and on a current-state note (engine
# config.SETUP_RECORD_TAG): a record the agent keeps about itself, which recall ranks below the person's
# own memories and the onboarding steps never count as the person's first memory.
SETUP_RECORD_TAG = "kijito-setup"
CONFIG_DIR = "kijito"
CONFIG_FILE = "config.json"

_TRUE = {"true", "1", "yes", "y", "on"}
_FALSE = {"false", "0", "no", "n", "off"}


@dataclass(frozen=True)
class KijitoConfig:
    persona: Optional[str] = None
    base_url: str = DEFAULT_BASE_URL
    auto_recall: bool = True
    top_k: int = 5
    max_inject_chars: int = 1500
    recall_timeout_ms: int = 2500
    startup_on_session_start: bool = True
    startup_max_chars: int = 1200
    auto_capture: bool = False
    # "<platform>:<user id>" of the people who own this agent on messaging platforms.
    owner_ids: tuple[str, ...] = field(default_factory=tuple)
    # Operator opt-ins. Writes never happen in a shared conversation, whatever these say.
    recall_in_shared_conversations: bool = False
    allow_unknown_audience: bool = False


def config_path(hermes_home: str | Path) -> Path:
    return Path(hermes_home) / CONFIG_DIR / CONFIG_FILE


def read_raw(hermes_home: str | Path) -> dict:
    path = config_path(hermes_home)
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def load_config(hermes_home: Optional[str | Path]) -> KijitoConfig:
    return parse_config(read_raw(hermes_home) if hermes_home else {})


def _base_url(raw: Any) -> str:
    """The default when unset; "" (every request refuses) when set but not https/loopback-http."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return DEFAULT_BASE_URL
    return normalize_base_url(raw) or ""


def parse_config(raw: Any) -> KijitoConfig:
    c = raw if isinstance(raw, dict) else {}
    d = KijitoConfig()
    persona = c.get("persona")
    return KijitoConfig(
        persona=sanitize_persona(persona) if isinstance(persona, str) and persona.strip() else None,
        base_url=_base_url(c.get("base_url")),
        auto_recall=_bool(c.get("auto_recall"), d.auto_recall),
        top_k=_int(c.get("top_k"), d.top_k, 1, 20),
        max_inject_chars=_int(c.get("max_inject_chars"), d.max_inject_chars, 200, 8000),
        recall_timeout_ms=_int(c.get("recall_timeout_ms"), d.recall_timeout_ms, 250, 7000),
        startup_on_session_start=_bool(c.get("startup_on_session_start"), d.startup_on_session_start),
        startup_max_chars=_int(c.get("startup_max_chars"), d.startup_max_chars, 200, 8000),
        auto_capture=_bool(c.get("auto_capture"), d.auto_capture),
        owner_ids=parse_owner_ids(c.get("owner_ids")),
        recall_in_shared_conversations=_bool(c.get("recall_in_shared_conversations"), d.recall_in_shared_conversations),
        allow_unknown_audience=_bool(c.get("allow_unknown_audience"), d.allow_unknown_audience),
    )


def save_values(hermes_home: str | Path, values: dict) -> None:
    """Merges ``values`` into the config file (0600). Secrets are refused: they belong in .env."""
    clean = {k: v for k, v in (values or {}).items() if k not in ("api_key", KEY_ENV_VAR)}
    path = config_path(hermes_home)
    merged = {**read_raw(hermes_home), **clean}
    try:
        from utils import atomic_json_write  # Hermes's documented helper for provider sidecars
    except ImportError:  # outside Hermes (unit tests without it)
        atomic_json_write = None
    path.parent.mkdir(parents=True, exist_ok=True)
    if atomic_json_write is not None:
        atomic_json_write(path, merged, mode=0o600, sort_keys=True)
    else:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(merged, indent=2, sort_keys=True), encoding="utf-8")
        tmp.chmod(0o600)
        tmp.replace(path)


def sanitize_persona(name: str) -> str:
    """Kijito persona names: lower-case letters, digits, ``-`` and ``_``, at most 64 characters."""
    folded = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii").lower()
    cleaned = re.sub(r"[^a-z0-9_-]+", "-", folded)
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip("-_")[:64].rstrip("-_")
    return cleaned or FALLBACK_PERSONA


def default_persona(agent_identity: Any) -> str:
    """The agent's name: its Hermes profile name, unless that is the generic default."""
    name = str(agent_identity or "").strip()
    if not name or name.lower() in ("default", "custom", "main"):
        return FALLBACK_PERSONA
    return sanitize_persona(name)


def parse_owner_ids(value: Any) -> tuple[str, ...]:
    """``["telegram:123", "discord:456"]`` (or one comma-separated string) -> normalized tuple."""
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("["):
            try:
                value = json.loads(stripped)
            except ValueError:
                value = []
        else:
            value = stripped.split(",")
    if not isinstance(value, (list, tuple)):
        return ()
    out = []
    for entry in value:
        if not isinstance(entry, (str, int)) or isinstance(entry, bool):
            continue
        text = str(entry).strip()
        platform, sep, user = text.partition(":")
        platform, user = platform.strip().lower(), user.strip()
        if sep and platform and user and re.match(r"^[a-z0-9_.-]{1,40}$", platform) and len(user) <= 256:
            item = f"{platform}:{user}"
            if item not in out:
                out.append(item)
    return tuple(out)


def _bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low in _TRUE:
            return True
        if low in _FALSE:
            return False
    return default


def _int(value: Any, default: int, lo: int, hi: int) -> int:
    if isinstance(value, bool):
        return default
    try:
        number = int(float(value))
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, number))
