"""Negative checks for C1, C4, and C5.

Bad client requests must stop before the mock model.
Upstream error bodies must come back as short JSON, without the prompt.
"""

from __future__ import annotations

import contextlib
import io
import json
import socket
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import server  # noqa: E402


SECRET = "SECRET-PROMPT-XYZ"
CHAT = b'{"messages":[{"role":"user","content":"hi"}]}'


class CountingUpstream(BaseHTTPRequestHandler):
    hits = 0
    status = 200
    payload = b'{"message":{"role":"assistant","content":"ok"}}'
    last = b""

    def _reply(self) -> None:
        CountingUpstream.hits += 1
        body = self.payload
        self.send_response(self.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body:
            self.wfile.write(body)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0") or 0)
        CountingUpstream.last = self.rfile.read(length) if length else b""
        self._reply()

    def do_GET(self) -> None:
        self._reply()

    def log_message(self, fmt: str, *args) -> None:
        return


def listen(handler):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, thread


def stop(httpd, thread) -> None:
    httpd.shutdown()
    httpd.server_close()
    thread.join(timeout=2)


def raw_call(port: int, method: str, path: str, body: bytes | None = None, headers=None, timeout: float = 3):
    fields = dict(headers or {})
    host = fields.pop("Host", f"127.0.0.1:{port}")
    extra_lines = fields.pop("Extra", [])
    lines = [f"{method} {path} HTTP/1.1", f"Host: {host}"]
    payload = body or b""
    if body is not None and "Content-Length" not in fields:
        lines.append(f"Content-Length: {len(payload)}")
    for name, value in fields.items():
        lines.append(f"{name}: {value}")
    for extra in extra_lines:
        lines.append(extra)
    lines.append("Connection: close")
    blob = ("\r\n".join(lines) + "\r\n\r\n").encode("iso-8859-1")
    if body is not None:
        blob += payload
    sock = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    sock.settimeout(timeout)
    try:
        sock.sendall(blob)
        chunks = []
        while True:
            try:
                part = sock.recv(8192)
            except socket.timeout:
                break
            if not part:
                break
            chunks.append(part)
    finally:
        sock.close()
    raw = b"".join(chunks)
    if not raw:
        return None, {}, b""
    head, sep, resp = raw.partition(b"\r\n\r\n")
    if not sep:
        return None, {}, raw
    first, *rest = head.decode("iso-8859-1", "replace").split("\r\n")
    try:
        status = int(first.split()[1])
    except (IndexError, ValueError):
        status = None
    parsed = {}
    for line in rest:
        if ":" in line:
            key, value = line.split(":", 1)
            parsed[key.strip().lower()] = value.strip()
    length = parsed.get("content-length")
    if length and length.isdigit():
        resp = resp[: int(length)]
    return status, parsed, resp


class GuardFixture(unittest.TestCase):
    def setUp(self) -> None:
        CountingUpstream.hits = 0
        CountingUpstream.last = b""
        CountingUpstream.status = 200
        CountingUpstream.payload = b'{"message":{"role":"assistant","content":"ok"}}'
        self.upstream, self.upstream_thread = listen(CountingUpstream)
        self.config = server.Config(
            ollama_base=f"http://127.0.0.1:{self.upstream.server_address[1]}",
            model="qwen2.5:1.5b",
            host="127.0.0.1",
            port=8765,
            root=ROOT,
        )
        self.proxy, self.proxy_thread = listen(server.make_handler(self.config))
        self.port = self.proxy.server_address[1]

    def tearDown(self) -> None:
        stop(self.proxy, self.proxy_thread)
        stop(self.upstream, self.upstream_thread)

    def call(self, method, path, body=None, headers=None, token=None):
        fields = dict(headers or {})
        if path.split("?", 1)[0].startswith("/api/") and token is not False:
            if "X-Hub-Token" not in fields:
                fields["X-Hub-Token"] = self.config.token if token is None else token
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            status, response_headers, response_body = raw_call(
                self.port, method, path, body, fields
            )
        self.stderr = stderr.getvalue()
        return status, response_headers, response_body


class LocalRequestTests(GuardFixture):
    def test_foreign_host_does_not_reach_upstream(self) -> None:
        for host in (
            "evil.example",
            f"evil.example:{self.port}",
            f"127.0.0.1.evil.example:{self.port}",
            "127.0.0.1:9",
            f"localhost:{self.port + 1}",
        ):
            with self.subTest(host=host):
                CountingUpstream.hits = 0
                status, _, body = self.call(
                    "POST",
                    "/api/chat",
                    CHAT,
                    {"Host": host, "Content-Type": "application/json"},
                )
                self.assertEqual(status, 403)
                self.assertEqual(json.loads(body)["error"], "forbidden")
                self.assertNotIn(b"evil", body)
                self.assertEqual(CountingUpstream.hits, 0)

    def test_foreign_origin_does_not_reach_upstream(self) -> None:
        for origin in (
            "https://evil.example",
            "null",
            f"http://127.0.0.1:{self.port}/",
            f"http://user@127.0.0.1:{self.port}",
            f"https://127.0.0.1:{self.port}",
            "http://127.0.0.1:9",
        ):
            with self.subTest(origin=origin):
                CountingUpstream.hits = 0
                status, _, body = self.call(
                    "POST",
                    "/api/chat",
                    CHAT,
                    {
                        "Host": f"127.0.0.1:{self.port}",
                        "Origin": origin,
                        "Content-Type": "application/json",
                        "Sec-Fetch-Site": "cross-site",
                    },
                )
                self.assertEqual(status, 403)
                self.assertEqual(json.loads(body)["error"], "forbidden")
                self.assertEqual(CountingUpstream.hits, 0)
                self.assertNotIn(SECRET.encode(), body)

    def test_two_origin_headers_are_forbidden(self) -> None:
        good = f"http://127.0.0.1:{self.port}"
        bad = "https://evil.example"
        for first, second in ((bad, good), (good, bad)):
            with self.subTest(first=first, second=second):
                CountingUpstream.hits = 0
                status, _, body = self.call(
                    "POST",
                    "/api/chat",
                    CHAT,
                    {
                        "Host": f"127.0.0.1:{self.port}",
                        "Origin": first,
                        "Content-Type": "application/json",
                        "Extra": [f"Origin: {second}"],
                    },
                )
                self.assertEqual(status, 403)
                self.assertEqual(json.loads(body)["error"], "forbidden")
                self.assertEqual(CountingUpstream.hits, 0)

    def test_dotted_localhost_host_is_forbidden(self) -> None:
        status, _, body = self.call(
            "POST",
            "/api/chat",
            CHAT,
            {"Host": "localhost.", "Content-Type": "application/json"},
        )
        self.assertEqual(status, 403)
        self.assertEqual(json.loads(body)["error"], "forbidden")
        self.assertEqual(CountingUpstream.hits, 0)

    def test_ipv6_loopback_host_is_forbidden(self) -> None:
        status, _, body = self.call(
            "POST",
            "/api/chat",
            CHAT,
            {
                "Host": f"[::1]:{self.port}",
                "Content-Type": "application/json",
            },
        )
        self.assertEqual(status, 403)
        self.assertEqual(json.loads(body)["error"], "forbidden")
        self.assertEqual(CountingUpstream.hits, 0)

    def test_simple_content_types_do_not_reach_upstream(self) -> None:
        for content_type in (
            None,
            "text/plain",
            "application/x-www-form-urlencoded",
            "text/json",
        ):
            with self.subTest(content_type=content_type):
                CountingUpstream.hits = 0
                headers = {"Host": f"127.0.0.1:{self.port}"}
                if content_type is not None:
                    headers["Content-Type"] = content_type
                status, _, body = self.call("POST", "/api/chat", CHAT, headers)
                self.assertEqual(status, 415)
                self.assertEqual(json.loads(body)["error"], "unsupported type")
                self.assertEqual(CountingUpstream.hits, 0)

    def test_two_host_headers_are_forbidden(self) -> None:
        status, _, body = self.call(
            "POST",
            "/api/chat",
            CHAT,
            {
                "Host": f"127.0.0.1:{self.port}",
                "Content-Type": "application/json",
                "Extra": ["Host: evil.example"],
            },
        )
        self.assertEqual(status, 403)
        self.assertEqual(CountingUpstream.hits, 0)
        self.assertNotIn(b"evil.example", body)

    def test_config_is_hidden_from_a_foreign_host(self) -> None:
        status, _, body = self.call(
            "GET",
            "/api/config",
            headers={"Host": f"rebind.example:{self.port}"},
        )
        self.assertEqual(status, 403)
        self.assertNotIn(b"ollama_base", body)
        self.assertNotIn(str(self.upstream.server_address[1]).encode(), body)
        self.assertEqual(CountingUpstream.hits, 0)

    def test_health_is_not_probed_for_a_foreign_origin(self) -> None:
        status, _, body = self.call(
            "GET",
            "/api/health",
            headers={
                "Host": f"127.0.0.1:{self.port}",
                "Origin": "https://evil.example",
            },
        )
        self.assertEqual(status, 403)
        self.assertEqual(CountingUpstream.hits, 0)
        self.assertNotIn(b"ok", body)

    def test_browser_like_chat_still_works(self) -> None:
        pairs = (
            (f"127.0.0.1:{self.port}", f"http://127.0.0.1:{self.port}"),
            (f"localhost:{self.port}", f"http://localhost:{self.port}"),
        )
        for host, origin in pairs:
            with self.subTest(host=host):
                CountingUpstream.hits = 0
                status, headers, body = self.call(
                    "POST",
                    "/api/chat",
                    b'{"model":"qwen2.5:1.5b","messages":[{"role":"user","content":"hi"}]}',
                    {
                        "Host": host,
                        "Origin": origin,
                        "Content-Type": "application/json; charset=utf-8",
                        "X-Request-Id": "4",
                        "Sec-Fetch-Site": "same-origin",
                        "Sec-Fetch-Mode": "cors",
                    },
                )
                self.assertEqual(status, 200)
                self.assertEqual(headers.get("x-request-id"), "4")
                self.assertEqual(json.loads(body)["reply"], "ok")
                self.assertEqual(CountingUpstream.hits, 1)

    def test_portless_host_still_works(self) -> None:
        status, _, body = self.call(
            "POST",
            "/api/chat",
            CHAT,
            {"Host": "127.0.0.1", "Content-Type": "application/json"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["reply"], "ok")
        self.assertEqual(CountingUpstream.hits, 1)

    def test_missing_origin_still_works(self) -> None:
        status, headers, body = self.call(
            "POST",
            "/api/chat",
            CHAT,
            {
                "Host": f"127.0.0.1:{self.port}",
                "Content-Type": "application/json",
            },
        )
        self.assertEqual(status, 200)
        self.assertIsNone(headers.get("access-control-allow-origin"))
        self.assertEqual(json.loads(body)["reply"], "ok")
        self.assertEqual(CountingUpstream.hits, 1)

    def test_config_port_is_not_the_listen_port(self) -> None:
        if self.port == 8765:
            self.skipTest("ephemeral port collided with 8765")
        status, _, _ = self.call(
            "POST",
            "/api/chat",
            CHAT,
            {"Host": "127.0.0.1:8765", "Content-Type": "application/json"},
        )
        self.assertEqual(status, 403)
        self.assertEqual(CountingUpstream.hits, 0)

    def test_cross_site_navigation_can_open_the_page(self) -> None:
        status, headers, body = self.call(
            "GET",
            "/",
            headers={
                "Host": f"localhost:{self.port}",
                "Sec-Fetch-Site": "cross-site",
                "Sec-Fetch-Mode": "navigate",
                "Sec-Fetch-Dest": "document",
            },
        )
        self.assertEqual(status, 200)
        self.assertIn(b"text/html", headers.get("content-type", "").encode())
        self.assertIn("Отправить".encode(), body)


class BadClientJsonTests(GuardFixture):
    def _post(self, body: bytes):
        return self.call(
            "POST",
            "/api/chat",
            body,
            {"Host": f"127.0.0.1:{self.port}", "Content-Type": "application/json"},
        )

    def test_wrong_message_container_is_a_bad_message(self) -> None:
        for raw in (
            b'{"messages":"hi"}',
            b'{"messages":{"role":"user","content":"hi"}}',
            b'{"messages":1}',
            b'{"messages":true}',
        ):
            with self.subTest(raw=raw):
                CountingUpstream.hits = 0
                status, _, body = self._post(raw)
                self.assertEqual(status, 400)
                self.assertEqual(json.loads(body)["error"], "bad message")
                self.assertEqual(CountingUpstream.hits, 0)

    def test_null_model_uses_the_server_default(self) -> None:
        status, _, body = self._post(
            b'{"model":null,"messages":[{"role":"user","content":"hi"}]}'
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["reply"], "ok")
        self.assertEqual(CountingUpstream.hits, 1)
        sent = json.loads(CountingUpstream.last)
        self.assertEqual(sent["model"], "qwen2.5:1.5b")

    def test_null_and_empty_messages_stay_required(self) -> None:
        for raw in (b"{}", b'{"messages":null}', b'{"messages":[]}'):
            with self.subTest(raw=raw):
                status, _, body = self._post(raw)
                self.assertEqual(status, 400)
                self.assertEqual(json.loads(body)["error"], "messages required")
                self.assertEqual(CountingUpstream.hits, 0)

    def test_element_type_errors_stay_clear(self) -> None:
        samples = {
            b'{"messages":[{"role":"user","content":1}]}': "bad message",
            b'{"messages":[{"role":1,"content":"hi"}]}': "bad message",
            b'{"messages":[{"role":[],"content":"hi"}]}': "bad message",
            b'{"messages":[{"role":{},"content":"hi"}]}': "bad message",
            b'{"messages":[{"role":null,"content":"hi"}]}': "bad message",
            b'{"messages":[{"role":true,"content":"hi"}]}': "bad message",
            b'{"messages":[{"role":false,"content":"hi"}]}': "bad message",
            b'{"messages":[{"role":"tool","content":"hi"}]}': "bad message",
            b'{"model":1,"messages":[{"role":"user","content":"hi"}]}': "bad model",
            b"{": "bad json",
            b"[]": "bad json",
        }
        for raw, code in samples.items():
            with self.subTest(raw=raw):
                CountingUpstream.hits = 0
                status, _, body = self._post(raw)
                self.assertEqual(status, 400)
                self.assertEqual(json.loads(body)["error"], code)
                self.assertEqual(CountingUpstream.hits, 0)
                self.assertNotIn("Traceback", self.stderr)

    def test_lone_surrogate_is_a_bad_message(self) -> None:
        raw = '{"messages":[{"role":"user","content":"\\ud800%s"}]}' % SECRET
        status, _, body = self._post(raw.encode())
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(body)["error"], "bad message")
        self.assertNotIn(b"utf-8", body)
        self.assertNotIn(SECRET.encode(), body)
        self.assertEqual(CountingUpstream.hits, 0)

    def test_deep_json_is_bad_json_not_a_crash(self) -> None:
        raw = b"[" * 30000 + b"0" + b"]" * 30000
        try:
            server.parse_object(raw)
        except RecursionError:
            self.fail("deep json escaped as RecursionError")
        except ValueError as err:
            self.assertEqual(str(err), "bad json")
        else:
            self.fail("deep json was accepted")
        status, _, body = self._post(raw)
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(body)["error"], "bad json")
        self.assertNotIn("Traceback", self.stderr)
        self.assertEqual(CountingUpstream.hits, 0)

class UpstreamErrorTests(GuardFixture):
    def _chat(self):
        return self.call(
            "POST",
            "/api/chat",
            CHAT,
            {"Host": f"127.0.0.1:{self.port}", "Content-Type": "application/json"},
        )

    def test_plain_upstream_error_hides_the_prompt(self) -> None:
        CountingUpstream.status = 500
        CountingUpstream.payload = f"plain text blew up {SECRET}".encode()
        status, headers, body = self._chat()
        self.assertEqual(status, 500)
        self.assertIn("application/json", headers.get("content-type", ""))
        self.assertEqual(json.loads(body), {"error": "backend_error"})
        self.assertNotIn(SECRET.encode(), body)
        self.assertNotIn(b"blew up", body)
        self.assertEqual(CountingUpstream.hits, 1)

    def test_object_upstream_error_hides_the_prompt(self) -> None:
        CountingUpstream.status = 500
        CountingUpstream.payload = json.dumps(
            {"error": {"message": "nope", "prompt": SECRET}}
        ).encode()
        status, _, body = self._chat()
        self.assertEqual(status, 500)
        self.assertEqual(json.loads(body), {"error": "backend_error"})
        self.assertNotIn(SECRET.encode(), body)

    def test_oom_error_field_is_backend_error(self) -> None:
        CountingUpstream.status = 500
        CountingUpstream.payload = json.dumps(
            {"error": f"model requires more system memory ({SECRET})"}
        ).encode()
        status, _, body = self._chat()
        self.assertEqual(status, 500)
        self.assertEqual(json.loads(body), {"error": "backend_error"})
        self.assertNotIn(SECRET.encode(), body)
        self.assertNotIn(b"memory", body)

    def test_http_200_error_field_is_backend_error(self) -> None:
        CountingUpstream.status = 200
        CountingUpstream.payload = b'{"error":"oops"}'
        status, _, body = self._chat()
        self.assertEqual(status, 502)
        self.assertEqual(json.loads(body), {"error": "backend_error"})
        self.assertNotIn(b"oops", body)

    def test_model_not_found_is_kept_without_extra_fields(self) -> None:
        CountingUpstream.status = 404
        CountingUpstream.payload = json.dumps(
            {"error": "model not found", "prompt": SECRET}
        ).encode()
        status, _, body = self._chat()
        self.assertEqual(status, 404)
        self.assertEqual(json.loads(body), {"error": "model_not_found"})
        self.assertNotIn(b"model not found", body)
        self.assertNotIn(SECRET.encode(), body)

    def test_model_id_error_is_kept_and_a_sentence_is_not(self) -> None:
        CountingUpstream.status = 404
        CountingUpstream.payload = b'{"error":"model \'qwen2.5:1.5b\' not found"}'
        status, _, body = self._chat()
        self.assertEqual(status, 404)
        self.assertEqual(json.loads(body), {"error": "model_not_found"})
        self.assertNotIn(b"qwen2.5:1.5b", body)
        CountingUpstream.hits = 0
        CountingUpstream.payload = json.dumps(
            {"error": f"please repeat {SECRET}"}
        ).encode()
        status, _, body = self._chat()
        self.assertEqual(status, 404)
        self.assertEqual(json.loads(body), {"error": "backend_error"})
        self.assertNotIn(SECRET.encode(), body)

    def test_transport_codes_stay_refused_and_timeout(self) -> None:
        for status_code, name in ((502, "refused"), (504, "timeout"), (502, "name")):
            with self.subTest(name=name):
                status, body = server.ollama_reply(status_code, server.error_bytes(name))
                self.assertEqual(status, status_code)
                self.assertEqual(json.loads(body), {"error": name})

    def test_non_json_success_is_not_forwarded(self) -> None:
        CountingUpstream.status = 200
        CountingUpstream.payload = f"<html>{SECRET}</html>".encode()
        status, headers, body = self._chat()
        self.assertEqual(status, 502)
        self.assertIn("application/json", headers.get("content-type", ""))
        self.assertEqual(json.loads(body), {"error": "bad_reply"})
        self.assertNotIn(SECRET.encode(), body)

    def test_non_string_content_is_not_forwarded(self) -> None:
        CountingUpstream.status = 200
        CountingUpstream.payload = json.dumps(
            {"message": {"role": "assistant", "content": 5}, "prompt": SECRET}
        ).encode()
        status, _, body = self._chat()
        self.assertEqual(status, 502)
        self.assertEqual(json.loads(body)["error"], "backend_error")
        self.assertNotIn(SECRET.encode(), body)

    def test_success_reply_drops_ollama_service_fields(self) -> None:
        CountingUpstream.status = 200
        CountingUpstream.payload = json.dumps(
            {
                "model": "qwen2.5:1.5b",
                "message": {"role": "assistant", "content": "hi"},
                "total_duration": 9,
                "eval_count": 3,
            }
        ).encode()
        status, _, body = self._chat()
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), {"reply": "hi"})
        self.assertNotIn(b"total_duration", body)
        self.assertNotIn(b"eval_count", body)

    def test_empty_ollama_content_is_backend_error(self) -> None:
        for payload in (
            b'{"message":{"role":"assistant","content":""}}',
            b'{"message":{"role":"assistant","content":"  "}}',
            b'{"message":{"role":"assistant"}}',
        ):
            with self.subTest(payload=payload):
                CountingUpstream.status = 200
                CountingUpstream.payload = payload
                status, _, body = self._chat()
                self.assertEqual(status, 502)
                self.assertEqual(json.loads(body), {"error": "backend_error"})

    def test_health_object_error_stays_json(self) -> None:
        CountingUpstream.status = 401
        CountingUpstream.payload = json.dumps({"error": {"message": SECRET}}).encode()
        status, _, body = self.call(
            "GET",
            "/api/health",
            headers={"Host": f"127.0.0.1:{self.port}"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), {"proxy": "ok", "backend": "unreachable"})
        self.assertNotIn(SECRET.encode(), body)
        self.assertNotIn("Traceback", self.stderr)
        self.assertEqual(CountingUpstream.hits, 1)


class LmStudioErrorTests(unittest.TestCase):
    def test_object_error_does_not_crash(self) -> None:
        status, body = server.lmstudio_reply(
            400, json.dumps({"error": {"message": SECRET}}).encode()
        )
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(body), {"error": "studio_error"})
        self.assertNotIn(SECRET.encode(), body)

    def test_http_object_error_hides_the_prompt(self) -> None:
        CountingUpstream.hits = 0
        CountingUpstream.status = 400
        CountingUpstream.payload = json.dumps({"error": {"message": SECRET}}).encode()
        upstream, upstream_thread = listen(CountingUpstream)
        cfg = server.Config(
            ollama_base="",
            model="qwen/qwen3.5-9b",
            host="127.0.0.1",
            port=8765,
            root=ROOT,
            provider="lmstudio",
            lmstudio_base=f"http://127.0.0.1:{upstream.server_address[1]}",
        )
        proxy, proxy_thread = listen(server.make_handler(cfg))
        port = proxy.server_address[1]
        stderr = io.StringIO()
        try:
            with contextlib.redirect_stderr(stderr):
                status, _, body = raw_call(
                    port,
                    "POST",
                    "/api/chat",
                    CHAT,
                    {
                        "Host": f"127.0.0.1:{port}",
                        "Origin": f"http://127.0.0.1:{port}",
                        "Content-Type": "application/json",
                        "X-Hub-Token": cfg.token,
                    },
                )
        finally:
            stop(proxy, proxy_thread)
            stop(upstream, upstream_thread)
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(body), {"error": "studio_error"})
        self.assertNotIn(SECRET.encode(), body)
        self.assertNotIn("Traceback", stderr.getvalue())
        self.assertEqual(CountingUpstream.hits, 1)

    def test_http_404_is_model_not_loaded(self) -> None:
        CountingUpstream.hits = 0
        CountingUpstream.status = 404
        CountingUpstream.payload = json.dumps(
            {"error": {"message": f"model {SECRET} is not loaded"}}
        ).encode()
        upstream, upstream_thread = listen(CountingUpstream)
        cfg = server.Config(
            ollama_base="",
            model="qwen/qwen3.5-9b",
            host="127.0.0.1",
            port=8765,
            root=ROOT,
            provider="lmstudio",
            lmstudio_base=f"http://127.0.0.1:{upstream.server_address[1]}",
        )
        proxy, proxy_thread = listen(server.make_handler(cfg))
        port = proxy.server_address[1]
        try:
            status, _, body = raw_call(
                port,
                "POST",
                "/api/chat",
                CHAT,
                {
                    "Host": f"127.0.0.1:{port}",
                    "Origin": f"http://127.0.0.1:{port}",
                    "Content-Type": "application/json",
                    "X-Hub-Token": cfg.token,
                },
            )
        finally:
            stop(proxy, proxy_thread)
            stop(upstream, upstream_thread)
        self.assertEqual(status, 404)
        self.assertEqual(json.loads(body), {"error": "model_not_loaded"})
        self.assertNotIn(SECRET.encode(), body)
        self.assertEqual(CountingUpstream.hits, 1)

    def test_http_500_is_a_studio_error(self) -> None:
        status, body = server.lmstudio_reply(500, f"blew up {SECRET}".encode())
        self.assertEqual(status, 500)
        self.assertEqual(json.loads(body), {"error": "studio_error"})
        self.assertNotIn(SECRET.encode(), body)
        status, body = server.lmstudio_reply(500, server.error_bytes("unreachable"))
        self.assertEqual(status, 500)
        self.assertEqual(json.loads(body), {"error": "studio_error"})
        status, body = server.lmstudio_reply(404, server.error_bytes("unreachable"))
        self.assertEqual(status, 404)
        self.assertEqual(json.loads(body), {"error": "studio_error"})

    def test_model_404_is_not_loaded_and_hides_the_text(self) -> None:
        samples = (
            b'{"error":"model not found"}',
            b'{"error":"No model loaded"}',
            b'{"error":{"message":"model qwen/qwen3.5-9b is not loaded"}}',
        )
        for raw in samples:
            with self.subTest(raw=raw):
                status, body = server.lmstudio_reply(404, raw)
                self.assertEqual(status, 404)
                self.assertEqual(json.loads(body), {"error": "model_not_loaded"})
                self.assertNotIn(b"qwen", body)
                self.assertNotIn(b"not found", body)
                self.assertNotIn(b"not loaded", body)

    def test_other_404s_are_studio_errors(self) -> None:
        samples = (
            b"",
            b"Cannot POST /v1/chat/completions",
            b"<html><body>model not found</body></html>",
            b'{"error":"not found"}',
        )
        for raw in samples:
            with self.subTest(raw=raw[:24]):
                status, body = server.lmstudio_reply(404, raw)
                self.assertEqual(status, 404)
                self.assertEqual(json.loads(body), {"error": "studio_error"})
                self.assertNotIn(b"Cannot POST", body)
                self.assertNotIn(b"<html>", body)
                self.assertNotIn(b"not found", body)

    def test_connection_failures_stay_unreachable(self) -> None:
        for status_code, name in ((502, "refused"), (504, "timeout"), (502, "unreachable"), (502, "name")):
            with self.subTest(name=name):
                status, body = server.lmstudio_reply(status_code, server.error_bytes(name))
                self.assertEqual(status, status_code)
                self.assertEqual(json.loads(body), {"error": name})


def closed_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]
    finally:
        sock.close()


class OfflineHealthTests(unittest.TestCase):
    def _health(self, cfg: server.Config) -> tuple[int | None, dict]:
        proxy, thread = listen(server.make_handler(cfg))
        port = proxy.server_address[1]
        try:
            status, _, body = raw_call(
                port,
                "GET",
                "/api/health",
                headers={"Host": f"127.0.0.1:{port}", "X-Hub-Token": cfg.token},
                timeout=2,
            )
        finally:
            stop(proxy, thread)
        self.assertEqual(status, 200, body)
        data = json.loads(body)
        self.assertEqual(set(data), {"proxy", "backend"})
        self.assertEqual(data["proxy"], "ok")
        self.assertIsInstance(data["backend"], str)
        self.assertIn(data["backend"], server.BACKEND_CODES)
        return status, data

    def test_closed_port_health_is_a_backend_code(self) -> None:
        cfg = server.Config(
            ollama_base=f"http://127.0.0.1:{closed_port()}",
            model="qwen2.5:1.5b",
            host="127.0.0.1",
            port=8765,
            root=ROOT,
        )
        _, data = self._health(cfg)
        self.assertEqual(data["backend"], "refused")

    def test_lmstudio_closed_port_health_is_a_backend_code(self) -> None:
        cfg = server.Config(
            ollama_base="",
            model="qwen/qwen3.5-9b",
            host="127.0.0.1",
            port=8765,
            root=ROOT,
            provider="lmstudio",
            lmstudio_base=f"http://127.0.0.1:{closed_port()}",
        )
        _, data = self._health(cfg)
        self.assertEqual(data["backend"], "refused")


class HubTokenTests(GuardFixture):
    def _api(self, method: str, path: str, body: bytes | None, token):
        headers = {"Host": f"127.0.0.1:{self.port}"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        if token is not False:
            headers["X-Hub-Token"] = token
        return self.call(method, path, body, headers, token=False)

    def test_missing_empty_and_wrong_tokens_stop_before_the_backend(self) -> None:
        cases = (
            ("POST", "/api/chat", CHAT),
            ("GET", "/api/health", None),
            ("GET", "/api/config", None),
        )
        for token in (False, "", "not-the-token"):
            for method, path, body in cases:
                with self.subTest(token=token, path=path):
                    CountingUpstream.hits = 0
                    status, _, resp = self._api(method, path, body, token)
                    self.assertEqual(status, 401)
                    self.assertEqual(json.loads(resp), {"error": "bad token"})
                    self.assertEqual(CountingUpstream.hits, 0)

    def test_valid_token_keeps_the_api(self) -> None:
        CountingUpstream.hits = 0
        status, _, body = self._api("POST", "/api/chat", CHAT, self.config.token)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["reply"], "ok")
        self.assertEqual(CountingUpstream.hits, 1)
        health, _, health_body = self._api("GET", "/api/health", None, self.config.token)
        self.assertEqual(health, 200)
        self.assertEqual(json.loads(health_body)["proxy"], "ok")
        cfg_status, _, cfg_body = self._api("GET", "/api/config", None, self.config.token)
        self.assertEqual(cfg_status, 200)
        self.assertEqual(json.loads(cfg_body)["model"], "qwen2.5:1.5b")

    def test_served_page_carries_the_server_token(self) -> None:
        status, _, body = self.call(
            "GET",
            "/",
            headers={"Host": f"127.0.0.1:{self.port}"},
            token=False,
        )
        self.assertEqual(status, 200)
        needle = f'<meta name="hub-token" content="{self.config.token}">'.encode()
        self.assertIn(needle, body)
        self.assertIn("Хаб перезапущен. Обновите страницу. Текст снова в поле.".encode(), body)
        self.assertIn("X-Hub-Token".encode(), body)

    def test_foreign_host_without_token_is_forbidden_not_unauthorized(self) -> None:
        CountingUpstream.hits = 0
        status, _, body = self.call(
            "POST",
            "/api/chat",
            CHAT,
            {"Host": "evil.example", "Content-Type": "application/json"},
            token=False,
        )
        self.assertEqual(status, 403)
        self.assertEqual(json.loads(body), {"error": "forbidden"})
        self.assertNotEqual(status, 401)
        self.assertEqual(CountingUpstream.hits, 0)

    def test_plain_body_without_token_is_unauthorized_not_unsupported(self) -> None:
        CountingUpstream.hits = 0
        status, _, body = self.call(
            "POST",
            "/api/chat",
            CHAT,
            {
                "Host": f"127.0.0.1:{self.port}",
                "Content-Type": "text/plain",
            },
            token=False,
        )
        self.assertEqual(status, 401)
        self.assertEqual(json.loads(body), {"error": "bad token"})
        self.assertNotEqual(status, 415)
        self.assertEqual(CountingUpstream.hits, 0)

    def test_token_is_hidden_from_config_repr(self) -> None:
        shown = repr(self.config)
        self.assertNotIn(self.config.token, shown)
        self.assertNotIn("token=", shown)

    def test_leading_zero_port_is_forbidden(self) -> None:
        padded = f"0{self.port}"
        CountingUpstream.hits = 0
        status, _, body = self.call(
            "POST",
            "/api/chat",
            CHAT,
            {
                "Host": f"127.0.0.1:{padded}",
                "Content-Type": "application/json",
                "X-Hub-Token": self.config.token,
            },
            token=False,
        )
        self.assertEqual(status, 403)
        self.assertEqual(json.loads(body), {"error": "forbidden"})
        self.assertEqual(CountingUpstream.hits, 0)
        status, _, body = self.call(
            "POST",
            "/api/chat",
            CHAT,
            {
                "Host": f"127.0.0.1:{self.port}",
                "Origin": f"http://127.0.0.1:{padded}",
                "Content-Type": "application/json",
                "X-Hub-Token": self.config.token,
            },
            token=False,
        )
        self.assertEqual(status, 403)
        self.assertEqual(json.loads(body), {"error": "forbidden"})
        self.assertEqual(CountingUpstream.hits, 0)

    def test_odd_origin_ports_are_forbidden(self) -> None:
        origins = (
            f"http://127.0.0.1:0{self.port}",
            "http://127.0.0.1:¹²",
            "http://127.0.0.1:" + ("9" * 5000),
            "http://127.0.0.1",
            "http://localhost",
            f"http://127.0.0.1:+{self.port}",
            f"http://localhost:+{self.port}",
            "http://[",
            "http://[::1",
            "http://[::1]",
        )
        for origin in origins:
            with self.subTest(origin=origin[:48]):
                CountingUpstream.hits = 0
                status, _, body = self.call(
                    "POST",
                    "/api/chat",
                    CHAT,
                    {
                        "Host": f"127.0.0.1:{self.port}",
                        "Origin": origin,
                        "Content-Type": "application/json",
                        "X-Hub-Token": self.config.token,
                    },
                    token=False,
                )
                self.assertEqual(status, 403, origin[:48])
                self.assertEqual(json.loads(body), {"error": "forbidden"})
                self.assertNotIn("Traceback", self.stderr)
                self.assertEqual(CountingUpstream.hits, 0)

    def test_two_servers_mint_different_tokens(self) -> None:
        other = server.Config(
            ollama_base=self.config.ollama_base,
            model="qwen2.5:1.5b",
            host="127.0.0.1",
            port=8765,
            root=ROOT,
        )
        self.assertNotEqual(self.config.token, other.token)
        self.assertTrue(self.config.token)
        self.assertTrue(other.token)

    def test_bad_host_or_origin_rejects_a_valid_token(self) -> None:
        CountingUpstream.hits = 0
        status, _, body = self.call(
            "POST",
            "/api/chat",
            CHAT,
            {
                "Host": "evil.example",
                "Content-Type": "application/json",
                "X-Hub-Token": self.config.token,
            },
            token=False,
        )
        self.assertEqual(status, 403)
        self.assertEqual(json.loads(body), {"error": "forbidden"})
        self.assertNotIn(self.config.token.encode(), body)
        self.assertEqual(CountingUpstream.hits, 0)
        status, _, body = self.call(
            "GET",
            "/api/health",
            headers={
                "Host": f"127.0.0.1:{self.port}",
                "Origin": "https://evil.example",
                "X-Hub-Token": self.config.token,
            },
            token=False,
        )
        self.assertEqual(status, 403)
        self.assertEqual(CountingUpstream.hits, 0)
        status, _, body = self.call(
            "GET",
            "/",
            headers={"Host": "evil.example"},
            token=False,
        )
        self.assertEqual(status, 403)
        self.assertNotIn(self.config.token.encode(), body)


class _UpstreamBody:
    def __init__(self, status: int, data: bytes) -> None:
        self.status = status
        self._data = data

    def read(self, limit: int) -> bytes:
        return self._data[:limit]


class BadReplyTests(unittest.TestCase):
    def test_redirect_and_oversize_are_bad_replies(self) -> None:
        status, body = server.limited_response(_UpstreamBody(302, b"go-here"))
        self.assertEqual(status, 502)
        self.assertEqual(json.loads(body), {"error": "bad_reply"})
        self.assertNotIn(b"go-here", body)
        status, body = server.limited_response(_UpstreamBody(200, b"x" * (server.MAX_BODY + 1)))
        self.assertEqual(status, 502)
        self.assertEqual(json.loads(body), {"error": "bad_reply"})
        self.assertNotIn(b"xxx", body)

    def test_empty_ollama_error_is_bad_reply_and_transport_is_not(self) -> None:
        status, body = server.ollama_reply(500, b"")
        self.assertEqual(status, 502)
        self.assertEqual(json.loads(body), {"error": "bad_reply"})
        status, body = server.ollama_reply(200, b"")
        self.assertEqual(json.loads(body), {"error": "bad_reply"})
        status, body = server.ollama_reply(502, server.error_bytes("unreachable"))
        self.assertEqual(status, 502)
        self.assertEqual(json.loads(body), {"error": "unreachable"})
        status, body = server.limited_response(_UpstreamBody(500, b""))
        self.assertEqual(status, 500)
        self.assertEqual(body, b"")

    def test_lmstudio_garbled_success_is_bad_reply(self) -> None:
        status, body = server.lmstudio_reply(200, b"<html>secret</html>")
        self.assertEqual(status, 502)
        self.assertEqual(json.loads(body), {"error": "bad_reply"})
        self.assertNotIn(b"secret", body)
        status, body = server.lmstudio_reply(200, b"")
        self.assertEqual(json.loads(body), {"error": "bad_reply"})
        status, body = server.lmstudio_reply(502, server.error_bytes("bad_reply"))
        self.assertEqual(json.loads(body), {"error": "bad_reply"})
        status, body = server.lmstudio_reply(502, server.error_bytes("unreachable"))
        self.assertEqual(json.loads(body), {"error": "unreachable"})


class OriginPortTests(unittest.TestCase):
    def test_short_leading_zero_is_not_the_listen_port(self) -> None:
        self.assertFalse(server.origin_header_ok("http://127.0.0.1:08765", 8765))
        self.assertFalse(server.origin_header_ok("http://localhost:08765", 8765))
        self.assertTrue(server.origin_header_ok("http://127.0.0.1:8765", 8765))
        self.assertTrue(server.origin_header_ok("http://localhost:8765", 8765))

    def test_malformed_ipv6_origins_are_rejected(self) -> None:
        for origin in ("http://[", "http://[::1", "http://[::1]"):
            with self.subTest(origin=origin):
                self.assertFalse(server.origin_header_ok(origin, 8765))


class PageCopyTests(unittest.TestCase):
    def test_backend_error_has_its_own_sentence(self) -> None:
        text = (ROOT / "index.html").read_text(encoding="utf-8")
        self.assertIn(
            'backend_error: "Модель ответила ошибкой. Подробности в логах Ollama. Текст снова в поле."',
            text,
        )
        self.assertIn(
            'unreachable: "Сеть до Ollama оборвалась. Проверьте Tailscale. Текст снова в поле."',
            text,
        )
        chat, after_chat = text.split("const lmBackendText", 1)
        health, studio = after_chat.split("const lmChatText", 1)
        phrase = 'bad_reply: "Модель прислала непонятный ответ. Подробности в логах. Текст снова в поле."'
        self.assertIn(phrase, chat)
        self.assertNotIn("bad_reply", health)
        self.assertIn(phrase, studio)
        self.assertIn(
            'model_not_found: "Модель не найдена в Ollama. Проверьте название модели в настройках. Текст снова в поле."',
            chat,
        )
        self.assertNotIn("model_not_loaded", chat)
        self.assertNotIn("логах LM Studio", chat)
        self.assertIn(
            'model_not_loaded: "Модель не загружена в LM Studio. Загрузите её и повторите. Текст снова в поле."',
            studio,
        )
        self.assertIn(
            'studio_error: "Модель ответила с ошибкой. Подробности в логах LM Studio. Текст снова в поле."',
            studio,
        )
        self.assertNotIn("backend_error", studio)
        self.assertIn(
            'unreachable: "LM Studio не ответил. Текст снова в поле."',
            studio,
        )

    def test_page_reads_reply_not_message_content(self) -> None:
        text = (ROOT / "index.html").read_text(encoding="utf-8")
        self.assertIn(
            'const reply = typeof data.reply === "string" ? data.reply : "";',
            text,
        )
        self.assertNotIn("data.message", text)
        self.assertNotIn("message.content", text)

    def test_readme_names_the_two_open_addresses(self) -> None:
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn(
            "Открывай хаб как `http://127.0.0.1:<порт>` или `http://localhost:<порт>`; "
            "`[::1]` и сетевое имя Mac (например `name.local`) дают 403: это защита, не ошибка.",
            text,
        )


if __name__ == "__main__":
    unittest.main()
