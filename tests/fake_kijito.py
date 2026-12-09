"""A recording, scriptable stand-in for the Kijito API on 127.0.0.1 (real HTTP, no mocks of the client)."""

from __future__ import annotations

import json
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Optional


@dataclass
class Reply:
    status: int = 200
    body: Any = None  # dict/list -> JSON; str -> raw text
    delay: float = 0.0
    content_type: str = "application/json"
    headers: dict = field(default_factory=dict)


@dataclass
class Seen:
    method: str
    path: str
    query: dict
    headers: dict
    body: Any


Route = Callable[[Seen], Reply]


class FakeKijito:
    def __init__(self) -> None:
        self.requests: list[Seen] = []
        self.routes: dict[tuple[str, str], Route | Reply] = {}
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.lock = threading.Lock()

    # -- scripting ------------------------------------------------------------------------
    def on(self, method: str, path: str, reply: Route | Reply) -> "FakeKijito":
        self.routes[(method.upper(), path)] = reply
        return self

    def seen(self, method: Optional[str] = None, path: Optional[str] = None) -> list[Seen]:
        with self.lock:
            return [r for r in self.requests if (method is None or r.method == method) and (path is None or r.path == path)]

    # -- lifecycle ------------------------------------------------------------------------
    @property
    def base_url(self) -> str:
        assert self._server is not None
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def __enter__(self) -> "FakeKijito":
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(self))
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()


def _handler(fake: FakeKijito):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep test output quiet
            pass

        def _handle(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            try:
                body = json.loads(raw) if raw else None
            except ValueError:
                body = raw.decode("utf-8", "replace")
            seen = Seen(self.command, parsed.path, dict(urllib.parse.parse_qsl(parsed.query)),
                        {k.lower(): v for k, v in self.headers.items()}, body)
            with fake.lock:
                fake.requests.append(seen)
            route = fake.routes.get((self.command, parsed.path))
            reply = route(seen) if callable(route) else route
            if reply is None:
                reply = Reply(404, {"error": f"no route {self.command} {parsed.path}"})
            if reply.delay:
                time.sleep(reply.delay)
            payload = reply.body if isinstance(reply.body, str) else json.dumps(reply.body if reply.body is not None else {})
            data = payload.encode()
            try:
                self.send_response(reply.status)
                self.send_header("Content-Type", reply.content_type)
                self.send_header("Content-Length", str(len(data)))
                for k, v in reply.headers.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        do_GET = do_POST = do_PATCH = do_DELETE = _handle

    return Handler


def mcp_text_reply(text: str) -> Reply:
    return Reply(200, {"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": text}]}})
