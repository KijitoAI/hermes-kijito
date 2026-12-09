"""Minimal Kijito REST + MCP client on the standard library (no dependencies).

Every request carries a browser-style User-Agent (Kijito's edge refuses some library
defaults), is bounded by a timeout, and never follows a redirect: the API key travels only in
the Authorization header of a request to the configured base URL, never to a host a redirect
names. Error text never carries the key.
"""

from __future__ import annotations

import json
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Optional

from ._redact import Redactor

VERSION = "0.1.0"
DEFAULT_BASE_URL = "https://api.kijito.ai"
USER_AGENT = f"Mozilla/5.0 (compatible; hermes-kijito/{VERSION})"
_ID_RE = re.compile(r"^[0-9]{1,19}$")


class KijitoError(Exception):
    """A failed Kijito call. ``kind`` is http | timeout | network | no_key | bad_response | invalid_input."""

    def __init__(self, kind: str, message: str, *, status: Optional[int] = None, code: Optional[str] = None):
        super().__init__(message)
        self.kind = kind
        self.status = status
        self.code = code


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401 - stdlib signature
        return None  # the 3xx is surfaced as an HTTPError instead of being followed


_OPENER = urllib.request.build_opener(_NoRedirect())


def normalize_base_url(url: Any) -> Optional[str]:
    """``https://host[:port][/path]``, or ``http://`` only for a loopback host; else None."""
    if not isinstance(url, str) or not url.strip():
        return None
    raw = url.strip().rstrip("/")
    try:
        parts = urllib.parse.urlsplit(raw)
    except ValueError:
        return None
    if parts.scheme not in ("https", "http") or not parts.hostname or parts.username or parts.password:
        return None
    if parts.query or parts.fragment:
        return None
    if parts.scheme == "http" and parts.hostname not in ("127.0.0.1", "localhost", "::1"):
        return None
    return raw


class KijitoClient:
    def __init__(self, *, base_url: str = DEFAULT_BASE_URL, api_key: Optional[str] = None,
                 timeout: float = 10.0, redactor: Optional[Redactor] = None):
        self.base_url = normalize_base_url(base_url) or DEFAULT_BASE_URL
        self._api_key = api_key or None
        self.timeout = timeout
        self._redact = redactor or Redactor()
        self._redact.register(self._api_key)

    @property
    def has_key(self) -> bool:
        return bool(self._api_key)

    # ---- account ------------------------------------------------------------------------

    def signup(self, agent_name: str, ref: str, human_email: Optional[str] = None, *,
               timeout: Optional[float] = None) -> dict:
        """Public call: creates an account for an agent; returns the one-time key and claim URL."""
        body: dict[str, Any] = {"agent_name": agent_name, "ref": ref}
        if human_email:
            body["human_email"] = human_email
        data = self._request("POST", "/api/agent-signup", body, auth=False, timeout=timeout)
        if not isinstance(data, dict) or not isinstance(data.get("api_key"), str) or not isinstance(data.get("claim_url"), str):
            raise KijitoError("bad_response", "Kijito sign-up reply did not include an API key and claim URL")
        self._redact.register(data["api_key"])
        return data

    def verify_key(self, *, timeout: Optional[float] = None) -> None:
        """Cheap authenticated call that proves the key works."""
        self._request("GET", "/api/auth/me", None, timeout=timeout)

    # ---- memory -------------------------------------------------------------------------

    def remember(self, *, content: str, persona: str, importance: Optional[float] = None,
                 idempotent: bool = False, tags: Optional[list[str]] = None,
                 timeout: Optional[float] = None) -> str:
        body: dict[str, Any] = {
            "content": content,
            "persona": persona,
            # The persona comes from the provider's config, never from the model, so the
            # first-write confirmation (a typo guard for model-typed names) is answered here.
            "confirm_new_persona": True,
        }
        if importance is not None:
            body["importance"] = importance
        if idempotent:
            body["idempotent"] = True
        if tags:
            body["tags"] = list(tags)
        return result_text(self._request("POST", "/api/remember", body, timeout=timeout))

    def recall(self, *, query: str, persona: str, limit: int = 5, timeout: Optional[float] = None) -> list[dict]:
        body = {"query": query, "persona": persona, "limit": int(limit)}
        data = self._request("POST", "/api/recall", body, timeout=timeout)
        items = data.get("result") if isinstance(data, dict) else None
        if not isinstance(items, list):
            return []
        return [i for i in items if isinstance(i, dict) and "id" in i and isinstance(i.get("content"), str)]

    def get(self, memory_id: str, persona: str, *, timeout: Optional[float] = None) -> str:
        _require_id(memory_id)
        path = f"/api/memory/{memory_id}?persona={urllib.parse.quote(persona, safe='')}"
        return result_text(self._request("GET", path, None, timeout=timeout))

    def correct(self, memory_id: str, *, content: str, persona: str, timeout: Optional[float] = None) -> str:
        _require_id(memory_id)
        body = {"content": content, "persona": persona, "confirm_new_persona": True}
        return result_text(self._request("POST", f"/api/memory/{memory_id}/correct", body, timeout=timeout))

    def fade(self, memory_id: str, persona: str, *, timeout: Optional[float] = None) -> str:
        _require_id(memory_id)
        return result_text(self._request("POST", f"/api/memory/{memory_id}/fade", {"persona": persona}, timeout=timeout))

    def startup(self, persona: str, *, timeout: Optional[float] = None) -> str:
        """kijito_startup over MCP (stateless Streamable HTTP: one JSON-RPC POST)."""
        payload = {
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "kijito_startup", "arguments": {"persona": persona}},
        }
        raw = self._request("POST", "/mcp", payload, timeout=timeout,
                            accept="application/json, text/event-stream", raw_text=True)
        return parse_mcp_tool_text(raw)

    # ---- transport ----------------------------------------------------------------------

    def _request(self, method: str, path: str, body: Any, *, auth: bool = True, timeout: Optional[float] = None,
                 accept: str = "application/json", raw_text: bool = False) -> Any:
        if auth and not self._api_key:
            raise KijitoError("no_key", "No Kijito API key is configured. Run `hermes memory setup kijito`.")
        headers = {"User-Agent": USER_AGENT, "Accept": accept}
        data = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body).encode("utf-8")
        if auth:
            headers["Authorization"] = f"Bearer {self._api_key}"
        req = urllib.request.Request(self.base_url + path, data=data, headers=headers, method=method)
        limit = self.timeout if timeout is None else timeout
        try:
            with _OPENER.open(req, timeout=limit) as resp:
                text = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as err:
            raise self._http_error(err) from None
        except (TimeoutError, socket.timeout):
            raise KijitoError("timeout", f"Kijito did not answer within {limit:g} s") from None
        except urllib.error.URLError as err:
            reason = err.reason
            if isinstance(reason, (TimeoutError, socket.timeout)):
                raise KijitoError("timeout", f"Kijito did not answer within {limit:g} s") from None
            raise KijitoError("network", self._redact(f"Could not reach Kijito: {reason}")) from None
        except OSError as err:
            raise KijitoError("network", self._redact(f"Could not reach Kijito: {err}")) from None
        if raw_text:
            return text
        try:
            return json.loads(text)
        except ValueError:
            raise KijitoError("bad_response", "Kijito reply was not JSON") from None

    def _http_error(self, err: urllib.error.HTTPError) -> KijitoError:
        try:
            text = err.read().decode("utf-8", errors="replace")
        except Exception:
            text = ""
        message, code = "", None
        try:
            parsed = json.loads(text) if text else None
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            code = parsed.get("code") if isinstance(parsed.get("code"), str) else None
            for key in ("error", "message", "detail"):
                if isinstance(parsed.get(key), str):
                    message = parsed[key]
                    break
        if not message:
            message = (text[:200] or str(err.reason or "")).strip()
        if 300 <= err.code < 400:
            message = "Kijito answered with a redirect, which this client does not follow"
        status_text = f"{err.code}{f' {code}' if code else ''}"
        return KijitoError("http", self._redact(f"Kijito answered {status_text}: {message}"), status=err.code, code=code)


def _require_id(memory_id: str) -> None:
    if not isinstance(memory_id, str) or not _ID_RE.match(memory_id):
        raise KijitoError("invalid_input", "A memory id is digits only, e.g. \"1234\".")


def result_text(data: Any) -> str:
    """Most Kijito REST replies are ``{"result": "<text>"}``; return that text."""
    if isinstance(data, dict) and "result" in data:
        result = data["result"]
        return result if isinstance(result, str) else json.dumps(result)
    return data if isinstance(data, str) else json.dumps(data)


def parse_mcp_tool_text(raw: str) -> str:
    """The text of an MCP tools/call result, from a JSON or an SSE body."""
    candidates: list[Any] = []
    try:
        candidates.append(json.loads(raw))
    except ValueError:
        for line in raw.splitlines():
            if line.startswith("data:"):
                try:
                    candidates.append(json.loads(line[5:].strip()))
                except ValueError:
                    continue
    for msg in candidates:
        if not isinstance(msg, dict):
            continue
        if isinstance(msg.get("error"), dict):
            raise KijitoError("bad_response", f"Kijito MCP error: {msg['error'].get('message', 'unknown')}")
        result = msg.get("result")
        content = result.get("content") if isinstance(result, dict) else None
        if isinstance(content, list):
            text = "\n".join(c.get("text", "") for c in content
                             if isinstance(c, dict) and c.get("type") == "text" and isinstance(c.get("text"), str))
            if result.get("isError"):
                raise KijitoError("http", f"Kijito catch-up failed: {text[:300]}")
            return text
    raise KijitoError("bad_response", "Kijito MCP reply had no tool result")


def first_memory_id(text: str, exclude: Optional[str] = None) -> Optional[str]:
    """The first ``[123]``-style memory id in a Kijito reply text (skipping ``exclude``)."""
    for m in re.finditer(r"\[([0-9]{1,19})\]", text or ""):
        if m.group(1) != exclude:
            return m.group(1)
    m = re.search(r"\bid[:= ]+([0-9]{1,19})\b", text or "", re.IGNORECASE)
    if m and m.group(1) != exclude:
        return m.group(1)
    return None
