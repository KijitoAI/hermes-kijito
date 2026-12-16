"""One authorization policy for every path into Kijito memory: auto-recall, catch-up, auto-capture
and all seven tools.

Kijito memory belongs to the agent's owner. Who is asking is read only from context HERMES hands
the provider (``initialize()`` keywords, ``on_turn_start()`` keywords, ``sync_turn()``'s
``turn_author`` and ``handle_tool_call()``'s scope keywords), never from tool arguments, which
the model writes.

What Hermes tells a provider, and how it is read here:

* ``platform``: ``cli``, ``tui``, ``desktop`` and ``acp`` are the owner's own local surfaces
  (Hermes is single-user: those run as the machine owner's OS account). Any other value is a
  messaging gateway (``telegram``, ``discord``, ``slack``, ...) or a server surface
  (``api_server``, ``webhook``) where other people can reach the agent.
* ``chat_type``: ``dm`` for a direct chat; ``group``, ``channel``, ``forum`` or ``thread`` for a
  shared one. Gateways send it; local surfaces do not.
* ``user_id`` / ``user_id_alt``: the session's sender on a gateway; ``author_id`` /
  ``author_is_bot``: who wrote THIS turn (a shared session has several authors).
* ``agent_context``: ``primary`` for a normal turn; ``cron``, ``subagent`` or ``flush`` for
  background runs, which Hermes asks providers not to write from.

Hermes's gateway allowlists say who may TALK to the agent, not who owns it, so on a messaging
platform the owner is named explicitly in the provider config (``owner_ids``, entries like
``telegram:123456789``). Until then a direct chat there is "unknown" and denied.

Rules (default deny):

  read    owner-private -> allow. shared conversation or a non-owner -> only with
          ``recall_in_shared_conversations``. unknown -> only with ``allow_unknown_audience``.
  write   owner-private -> allow. shared conversation or a non-owner -> never. unknown -> only
          with ``allow_unknown_audience``. Background runs (cron, subagent, flush) -> never.

Checks run at execution time on every call, and again after each network round trip (the turn
may have moved on to another author while Kijito answered).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Optional

from ._config import KijitoConfig

OWNER_SURFACES = frozenset({"cli", "tui", "desktop", "acp"})
SHARED_CHAT_TYPES = frozenset({"group", "channel", "forum", "thread", "supergroup"})
CONFIG_HINT = "$HERMES_HOME/kijito/config.json"

READ, WRITE = "read", "write"


@dataclass(frozen=True)
class CallerContext:
    """Host-provided facts about the current turn. Built only from Hermes keywords."""

    platform: str = ""
    chat_type: str = ""
    user_id: str = ""
    user_id_alt: str = ""
    author_id: Optional[str] = None
    author_is_bot: bool = False
    agent_context: str = "primary"
    gateway_session_key: str = ""

    @classmethod
    def from_init(cls, kwargs: dict) -> "CallerContext":
        return cls(
            platform=_s(kwargs.get("platform")).lower(),
            chat_type=_s(kwargs.get("chat_type")).lower(),
            user_id=_s(kwargs.get("user_id")),
            user_id_alt=_s(kwargs.get("user_id_alt")),
            agent_context=_s(kwargs.get("agent_context")).lower() or "primary",
            gateway_session_key=_s(kwargs.get("gateway_session_key")),
        )

    def with_author(self, author_id: Any, author_is_bot: Any = False) -> "CallerContext":
        author = _s(author_id) or None
        return replace(self, author_id=author, author_is_bot=bool(author_is_bot) and author is not None)


@dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: str = ""
    message: str = ""


ALLOW = Decision(True)


def audience(ctx: CallerContext, cfg: KijitoConfig) -> str:
    """owner-private | conversation | not-owner | unknown."""
    platform, chat_type = ctx.platform, ctx.chat_type
    if not platform:
        return "unknown"
    if chat_type in SHARED_CHAT_TYPES:
        return "conversation"
    if platform in OWNER_SURFACES:
        if chat_type and chat_type != "dm":
            return "unknown"
        return "owner-private"
    # A messaging gateway or server surface.
    if chat_type != "dm":
        return "unknown"
    senders = {s for s in (ctx.user_id, ctx.user_id_alt) if s}
    if ctx.author_id is not None and senders and ctx.author_id not in senders:
        return "conversation"  # someone other than the chat's own sender wrote this turn
    if ctx.author_is_bot:
        return "not-owner"
    candidates = {ctx.author_id} if ctx.author_id is not None else senders
    if not candidates:
        return "unknown"
    if not cfg.owner_ids:
        return "unknown"
    owners = set(cfg.owner_ids)
    return "owner-private" if any(f"{platform}:{c}" in owners for c in candidates) else "not-owner"


def decide(access: str, ctx: CallerContext, cfg: KijitoConfig, what: str = "Kijito memory") -> Decision:
    kind = audience(ctx, cfg)
    if access == READ:
        if kind == "owner-private":
            return ALLOW
        if kind in ("conversation", "not-owner"):
            if cfg.recall_in_shared_conversations:
                return ALLOW
            return Decision(False, "shared_conversation" if kind == "conversation" else "not_owner",
                            _shared_read_message(what))
        return ALLOW if cfg.allow_unknown_audience else Decision(False, "unknown_audience", _unknown_message(what))

    # write
    if ctx.agent_context not in ("", "primary"):
        return Decision(False, "background_run", f"{what} is not changed from background runs (cron jobs, subagents).")
    if kind == "owner-private":
        return ALLOW
    if kind in ("conversation", "not-owner"):
        return Decision(False, "shared_conversation" if kind == "conversation" else "not_owner", _write_message(what))
    return ALLOW if cfg.allow_unknown_audience else Decision(False, "unknown_audience", _unknown_message(what))


def mismatch(what: str = "Kijito memory") -> Decision:
    return Decision(False, "audience_mismatch",
                    f"{what} is not available: this call came from a different Hermes profile or chat than the one "
                    "this memory provider was started for.")


def stale(what: str = "Kijito memory") -> Decision:
    return Decision(False, "stale_audience",
                    f"{what} is not available: the conversation changed while the request was running.")


def _shared_read_message(what: str) -> str:
    return (f"{what} is private to this agent's owner and is not read in shared conversations (group chats, "
            "channels, or messages from someone other than the owner). The owner can allow it with "
            f"recall_in_shared_conversations in {CONFIG_HINT}.")


def _write_message(what: str) -> str:
    return (f"Only this agent's owner can change {what}, in a private conversation with the agent; "
            "this request did not come from the owner there.")


def _unknown_message(what: str) -> str:
    return (f"{what} is not available here: Hermes could not confirm that this conversation is private to the "
            "agent's owner. The owner can name themselves with owner_ids (for example \"telegram:123456789\"), "
            f"or allow it with allow_unknown_audience, in {CONFIG_HINT}.")


def _s(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return ""
    return str(value).strip()
