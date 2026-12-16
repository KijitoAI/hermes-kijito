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
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Optional

from ._redact import Redactor

VERSION = "0.1.0"
DEFAULT_BASE_URL = "https://api.kijito.ai"
BASE_URL_RULE = "The Kijito URL must use https:// (plain http:// is allowed only for localhost)."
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
        # An invalid URL is kept as "" and every request refuses: never fall back to another server.
        self.base_url = normalize_base_url(base_url) or ""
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

    def update(self, memory_id: str, *, content: str, persona: str, timeout: Optional[float] = None) -> str:
        """Edits a memory's text in place (REST PATCH /api/memory/{id}); Kijito checks it is the persona's own."""
        _require_id(memory_id)
        body = {"content": content, "persona": persona}
        return result_text(self._request("PATCH", f"/api/memory/{memory_id}", body, timeout=timeout))

    def set_pointer(self, memory_id: str, persona: str, *, timeout: Optional[float] = None) -> str:
        """Makes a memory the persona's current-state note, which kijito_startup shows first."""
        _require_id(memory_id)
        body = {"action": "set_pointer", "persona": persona, "memory_id": int(memory_id)}
        return result_text(self._request("POST", "/api/persona/pointer", body, timeout=timeout))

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
        if not self.base_url:
            raise KijitoError("invalid_input", BASE_URL_RULE)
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
            deadline = time.monotonic() + limit
            with _OPENER.open(req, timeout=limit) as resp:
                text = _read_bounded(resp, deadline, limit).decode("utf-8", errors="replace")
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
        """Only the status is used. The body's error/message/code are remote text and are discarded:
        an error path is no place to relay remote text to the model. A code is kept for program
        logic only when it is a plain token, and is never shown."""
        code = None
        try:
            text = err.read(65536).decode("utf-8", errors="replace")
            parsed = json.loads(text) if text else None
        except Exception:
            parsed = None
        if isinstance(parsed, dict) and isinstance(parsed.get("code"), str) and _CODE_TOKEN.match(parsed["code"]):
            code = parsed["code"]
        return KijitoError("http", http_error_message(err.code), status=err.code, code=code)


MAX_REPLY_BYTES = 2 * 1024 * 1024


def _read_bounded(resp: Any, deadline: float, limit: float) -> bytes:
    """The whole body within the request's deadline (not just the headers) and at most
    MAX_REPLY_BYTES, so a stalled or endless reply cannot hold the agent or exhaust memory."""
    declared = resp.headers.get("Content-Length") if getattr(resp, "headers", None) else None
    if declared and declared.isdigit() and int(declared) > MAX_REPLY_BYTES:
        raise KijitoError("bad_response", f"Kijito reply is too large ({declared} bytes; limit {MAX_REPLY_BYTES})")
    sock = getattr(getattr(getattr(resp, "fp", None), "raw", None), "_sock", None)
    # read1 returns what has arrived (read(n) would block until n bytes, defeating the deadline).
    read_some = getattr(resp, "read1", None) or resp.read
    chunks: list[bytes] = []
    total = 0
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise KijitoError("timeout", f"Kijito did not finish answering within {limit:g} s")
        if sock is not None:
            try:
                sock.settimeout(remaining)  # bound each read by what is left of the deadline
            except OSError:
                pass
        chunk = read_some(65536)
        if not chunk:
            return b"".join(chunks)
        total += len(chunk)
        if total > MAX_REPLY_BYTES:
            raise KijitoError("bad_response", f"Kijito reply is too large (over {MAX_REPLY_BYTES} bytes)")
        chunks.append(chunk)


_CODE_TOKEN = re.compile(r"^[a-z][a-z0-9_]{0,47}\Z")


def http_error_message(status: int) -> str:
    """A fixed, locally written message for an HTTP failure."""
    if 300 <= status < 400:
        what = "a redirect, which this client does not follow"
    elif status in (400, 422):
        what = "the request was not accepted"
    elif status == 401:
        what = "the API key was refused"
    elif status == 403:
        what = "this key is not allowed to do that"
    elif status == 404:
        what = "not found"
    elif status == 409:
        what = "it conflicts with the current state"
    elif status == 410:
        what = "it no longer exists"
    elif status == 413:
        what = "the request is too large"
    elif status == 429:
        what = "too many requests; try again later"
    elif status >= 500:
        what = "Kijito is unavailable right now; try again shortly"
    else:
        what = "the request failed"
    return f"Kijito answered {status}: {what}"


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
            code = msg["error"].get("code")
            suffix = f" {code}" if isinstance(code, int) and not isinstance(code, bool) else ""
            raise KijitoError("bad_response", f"Kijito MCP error{suffix}")
        result = msg.get("result")
        content = result.get("content") if isinstance(result, dict) else None
        if isinstance(content, list):
            text = "\n".join(c.get("text", "") for c in content
                             if isinstance(c, dict) and c.get("type") == "text" and isinstance(c.get("text"), str))
            if result.get("isError"):
                raise KijitoError("http", "Kijito could not run the catch-up")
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
