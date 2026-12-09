"""Reply bounds: the request deadline covers the whole body, and a reply is capped at 2 MiB, whether
or not it declares its length (ClawScan MCP05 class: unbounded response consumption)."""

from __future__ import annotations

import http.server
import importlib
import threading
import time

import pytest
from fake_kijito import Reply
from helpers import TEST_KEY


def client_mod(plugin):
    return importlib.import_module(f"{plugin.__name__}._client")


class _RawServer:
    """A server whose replies declare no Content-Length, streamed by `body_writer(wfile)`."""

    def __init__(self, body_writer):
        writer = body_writer

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    self.rfile.read(length)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                try:
                    writer(self.wfile)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.base_url = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def __enter__(self):
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()


def test_declared_oversized_reply_is_refused(plugin, fake):
    c = client_mod(plugin)
    fake.on("POST", "/api/recall", Reply(200, "x" * (c.MAX_REPLY_BYTES + 10), content_type="text/plain"))
    client = c.KijitoClient(base_url=fake.base_url, api_key=TEST_KEY)
    with pytest.raises(c.KijitoError) as info:
        client.recall(query="x", persona="p")
    assert info.value.kind == "bad_response" and "too large" in str(info.value)


def test_undeclared_oversized_reply_is_cut_off_while_streaming(plugin):
    c = client_mod(plugin)

    def endless(wfile):
        block = b"x" * 65536
        for _ in range(200):  # 12.5 MiB if nobody stops reading
            wfile.write(block)

    with _RawServer(endless) as srv:
        client = c.KijitoClient(base_url=srv.base_url, api_key=TEST_KEY, timeout=10)
        with pytest.raises(c.KijitoError) as info:
            client.recall(query="x", persona="p")
    assert info.value.kind == "bad_response" and "too large" in str(info.value)


def test_deadline_covers_a_trickling_body(plugin):
    c = client_mod(plugin)

    def trickle(wfile):
        for _ in range(100):  # 1 byte every 0.1 s: each read succeeds, the whole never finishes
            wfile.write(b" ")
            wfile.flush()
            time.sleep(0.1)

    with _RawServer(trickle) as srv:
        client = c.KijitoClient(base_url=srv.base_url, api_key=TEST_KEY, timeout=1.0)
        started = time.monotonic()
        with pytest.raises(c.KijitoError) as info:
            client.recall(query="x", persona="p")
        elapsed = time.monotonic() - started
    assert info.value.kind == "timeout"
    assert elapsed < 2.5
