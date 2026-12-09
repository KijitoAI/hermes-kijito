"""Keeps Kijito credentials out of anything this provider logs, prints or returns.

A Kijito API key starts ``kjt_`` and a claim secret ``kjc_``. Both are replaced by a fixed
marker wherever they appear. Literal secrets registered on a ``Redactor`` (a key that does not
follow the prefix convention, say) are replaced too. Each provider instance owns its own
``Redactor``: nothing secret is kept at module level, so two Hermes profiles in one process
never share one.
"""

from __future__ import annotations

import re
import threading
from typing import Any

_PREFIXED_SECRET = re.compile(r"\b(kjt|kjc)_[A-Za-z0-9_\-.~+/=]{4,}")
_CLAIM_FRAGMENT = re.compile(r"(claim#)[^\s\"'<>]+")
_BEARER = re.compile(r"(?i)(bearer\s+)[A-Za-z0-9_\-.~+/=]{8,}")


class Redactor:
    """Replaces known secrets in text. Thread-safe; values are held only on this instance."""

    def __init__(self) -> None:
        self._secrets: set[str] = set()
        self._lock = threading.Lock()

    def register(self, value: Any) -> None:
        if isinstance(value, str) and len(value) >= 8:
            with self._lock:
                self._secrets.add(value)

    def __call__(self, value: Any) -> str:
        return redact(value, self._snapshot())

    def claim_url(self, value: Any) -> str:
        """For log lines only: the person-facing setup output prints the claim URL on purpose."""
        return _CLAIM_FRAGMENT.sub(r"\1[redacted]", self(value))

    def _snapshot(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._secrets, key=len, reverse=True))


def redact(value: Any, secrets: tuple[str, ...] = ()) -> str:
    text = value if isinstance(value, str) else _safe_str(value)
    for secret in secrets:
        if secret and secret in text:
            text = text.replace(secret, "[redacted]")
    text = _BEARER.sub(r"\1[redacted]", text)
    return _PREFIXED_SECRET.sub(r"\1_[redacted]", text)


def _safe_str(value: Any) -> str:
    if isinstance(value, BaseException):
        return f"{type(value).__name__}: {value}"
    try:
        return str(value)
    except Exception:  # pragma: no cover - a broken __str__
        return "<unprintable>"
