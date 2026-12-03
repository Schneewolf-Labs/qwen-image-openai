"""Tests for qwen_image_openai against a fake Gradio 6 upstream. Run: python3 -m unittest -v"""

import base64
import email.parser
import email.policy
import json
import logging
import socket
import threading
import time
import unittest
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import qwen_image_openai as q

q.log.setLevel(logging.CRITICAL)  # expected 4xx/5xx paths would otherwise spam the output

# Fake "WebP": correct RIFF/WEBP magic, then every byte value plus CR/LF runs so multipart and
# base64 round-trips are exercised with awkward binary content.
FAKE_WEBP = b"RIFF\x00\x10\x00\x00WEBPVP8L" + bytes(range(256)) + b"\r\n--x\r\n\n\r" * 4
FAKE_PNG = b"\x89PNG\r\n\x1a\n" + bytes(range(255, -1, -1))


# --------------------------------------------------------------------------- fake upstream


class FakeGradio:
    """Minimal Gradio 6 /gradio_api: call/{fn}, SSE stream, file=, upload, info."""

    def __init__(self):
        self.calls = []  # (fn, data)
        self.uploads = []  # (filename, bytes)
        self.files = {}  # server path -> bytes
        self.events = {}  # event_id -> (fn, data)
        self.image_bytes = FAKE_WEBP
        self.stream_delay = 0.0
        self.active = 0
        self.max_active = 0
        self.lock = threading.Lock()
        fake = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _json(self, status, obj):
                body = json.dumps(obj).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _body(self):
                return self.rfile.read(int(self.headers.get("Content-Length") or 0))

            def do_GET(self):
                p = self.path
                if p == "/gradio_api/info":
                    return self._json(200, {"named_endpoints": {}})
                if p.startswith("/gradio_api/file="):
                    path = urllib.request.unquote(p[len("/gradio_api/file="):])
                    data = fake.files.get(path)
                    if data is None:
                        return self._json(404, {"detail": "not found"})
                    self.send_response(200)
                    self.send_header("Content-Type", "image/webp")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    return self.wfile.write(data)
                if p.startswith("/gradio_api/call/"):
                    fn, eid = p[len("/gradio_api/call/"):].split("/", 1)
                    return self._sse(fn, eid)
                self._json(404, {"detail": "Not Found"})

            def _sse(self, fn, eid):
                if eid not in fake.events:
                    return self._json(404, {"detail": "unknown event"})
                fn, data = fake.events.pop(eid)
                with fake.lock:
                    fake.active += 1
                    fake.max_active = max(fake.max_active, fake.active)
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    self.wfile.write(b"event: heartbeat\ndata: null\n\n")
                    self.wfile.flush()
                    time.sleep(fake.stream_delay)
                    prompt = data[0]
                    if "FAIL" in prompt:
                        self.wfile.write(b'event: error\ndata: "CUDA out of memory"\n\n')
                        return
                    seed = data[4] if data[4] >= 0 else 777
                    if fn == "generate":
                        long_side = int(data[2])
                        w, h = {"1:1": (1, 1), "16:9": (16, 9), "9:16": (9, 16), "4:3": (4, 3),
                                "3:4": (3, 4), "3:2": (3, 2), "2:3": (2, 3)}[data[1]]
                        if w >= h:
                            size = (long_side, long_side * h // w)
                        else:
                            size = (long_side * w // h, long_side)
                    else:
                        size = (int(data[2]), int(data[2]))
                    path = "/tmp/gradio/%s/image.webp" % uuid.uuid4().hex
                    fake.files[path] = fake.image_bytes
                    host = "http://10.255.0.1:19181"  # deliberately not our address
                    filedata = {"path": path, "url": host + "/gradio_api/file=" + path,
                                "size": len(fake.image_bytes), "orig_name": "image.webp",
                                "mime_type": None, "is_stream": False,
                                "meta": {"_type": "gradio.FileData"}}
                    info = "seed %d · %dx%d · %d steps · 57s total (text encoder 0.2s) · GPU peak 17.8 GiB" % (
                        seed, size[0], size[1], int(data[3]))
                    self.wfile.write(b"event: complete\ndata: "
                                     + json.dumps([filedata, info]).encode() + b"\n\n")
                finally:
                    with fake.lock:
                        fake.active -= 1

            def do_POST(self):
                p = self.path
                body = self._body()
                if p == "/gradio_api/upload":
                    head = ("Content-Type: %s\r\n\r\n" % self.headers["Content-Type"]).encode()
                    msg = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(head + body)
                    paths = []
                    for part in msg.iter_parts():
                        assert part.get_param("name", header="content-disposition") == "files"
                        data = part.get_payload(decode=True)
                        path = "/tmp/gradio/%s/%s" % (uuid.uuid4().hex, part.get_filename())
                        fake.files[path] = data
                        fake.uploads.append((part.get_filename(), data))
                        paths.append(path)
                    return self._json(200, paths)
                if p.startswith("/gradio_api/call/"):
                    fn = p[len("/gradio_api/call/"):]
                    if fn not in ("generate", "edit"):
                        return self._json(404, {"detail": "Not Found"})
                    data = json.loads(body)["data"]
                    fake.calls.append((fn, data))
                    eid = uuid.uuid4().hex
                    fake.events[eid] = (fn, data)
                    return self._json(200, {"event_id": eid})
                self._json(404, {"detail": "Not Found"})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.httpd.daemon_threads = True
        self.url = "http://127.0.0.1:%d" % self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def start_adapter(upstream):
    srv = q.Server(("127.0.0.1", 0), q.Adapter(upstream, model_id="qwen-image-2.1", timeout=30))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, "http://127.0.0.1:%d" % srv.server_address[1]


def request(url, body=None, headers=None, method=None):
    """Returns (status, parsed JSON)."""
    if isinstance(body, dict):
        body = json.dumps(body).encode()
        headers = dict(headers or {}, **{"Content-Type": "application/json"})
    req = urllib.request.Request(url, data=body, headers=headers or {}, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=60) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def multipart(fields, files):
    """files: [(field, filename, bytes)]"""
    boundary = "testboundary" + uuid.uuid4().hex
    out = []
    for k, v in fields.items():
        out.append(("--%s\r\nContent-Disposition: form-data; name=\"%s\"\r\n\r\n%s\r\n"
                    % (boundary, k, v)).encode())
    for field, fn, data in files:
        out.append(("--%s\r\nContent-Disposition: form-data; name=\"%s\"; filename=\"%s\"\r\n"
                    "Content-Type: image/png\r\n\r\n" % (boundary, field, fn)).encode())
        out.append(data + b"\r\n")
    out.append(("--%s--\r\n" % boundary).encode())
    return b"".join(out), {"Content-Type": "multipart/form-data; boundary=" + boundary}


# --------------------------------------------------------------------------- unit tests


class PureHelpers(unittest.TestCase):
    def test_size_mapping(self):
        cases = {
            None: ("1:1", 1024),
            "auto": ("1:1", 1024),
            "1024x1024": ("1:1", 1024),
            "1536x1024": ("3:2", 1536),
            "1024x1536": ("2:3", 1536),
            "1344x768": ("16:9", 1344),
            "768x1344": ("9:16", 1344),
            "1152x864": ("4:3", 1152),
            "864x1152": ("3:4", 1152),
            "1920x1080": ("16:9", 1920),
            "4096x4096": ("1:1", 2048),  # clamp high
            "256x256": ("1:1", q.LONG_SIDE_MIN),  # clamp low
            "1000x300": ("16:9", 1000),  # wider than any ratio -> widest
        }
        for size, want in cases.items():
            self.assertEqual(q.map_size(size), want, size)
        for bad in ("big", "0x100", "10x", 12):
            with self.assertRaises(q.ApiError):
                q.map_size(bad)

    def test_parse_info(self):
        info = "seed 42 · 1024x768 · 30 steps · 57s total (text encoder 0.2s) · GPU peak 17.8 GiB"
        self.assertEqual(q.parse_info(info), {"seed": 42, "size": "1024x768", "steps": 30,
                                              "upstream_seconds": 57.0})
        self.assertEqual(q.parse_info("seed 7 · 512x512 · 8 steps · 3.5s total")["upstream_seconds"], 3.5)
        self.assertEqual(q.parse_info(None)["seed"], None)
        self.assertEqual(q.parse_info("garbage"), {"seed": None, "size": None, "steps": None,
                                                    "upstream_seconds": None})

    def test_sniff(self):
        self.assertEqual(q.sniff_format(FAKE_WEBP), "webp")
        self.assertEqual(q.sniff_format(FAKE_PNG), "png")
        self.assertEqual(q.sniff_format(b"\xff\xd8\xff\xe0"), "jpeg")
        self.assertIsNone(q.sniff_format(b"nope"))

    def test_multipart_roundtrip(self):
        body, h = multipart({"prompt": "héllo"}, [("image[]", "a.png", FAKE_WEBP)])
        fields, files = q.parse_multipart(h["Content-Type"], body)
        self.assertEqual(fields, {"prompt": "héllo"})
        self.assertEqual(files, [("image[]", "a.png", "image/png", FAKE_WEBP)])


# --------------------------------------------------------------------------- integration tests


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.up = FakeGradio()
        self.srv, self.base = start_adapter(self.up.url)

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        self.up.close()

    def gen(self, **body):
        return request(self.base + "/v1/images/generations", body)

    def assertOpenAIError(self, status, body, want_status, want_type):
        self.assertEqual(status, want_status, body)
        self.assertEqual(set(body), {"error"})
        self.assertEqual(body["error"]["type"], want_type)
        self.assertIsInstance(body["error"]["message"], str)
        self.assertIn("code", body["error"])

    # ---- read-only

    def test_health_ok(self):
        status, body = request(self.base + "/health")
        self.assertEqual(status, 200)
        self.assertIs(body["ok"], True)

    def test_health_upstream_down(self):
        # grab a free port, then close it so nothing listens there
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        dead = "http://127.0.0.1:%d" % s.getsockname()[1]
        s.close()
        srv, base = start_adapter(dead)
        try:
            status, body = request(base + "/health")
            self.assertEqual(status, 503)
            self.assertIs(body["ok"], False)
            # and a generation against a dead upstream is a 503 OpenAI error
            status, body = request(base + "/v1/images/generations", {"prompt": "x"})
            self.assertOpenAIError(status, body, 503, "server_error")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_models(self):
        status, body = request(self.base + "/v1/models")
        self.assertEqual(status, 200)
        self.assertEqual(body["object"], "list")
        self.assertEqual(len(body["data"]), 1)
        m = body["data"][0]
        self.assertEqual((m["id"], m["object"], m["owned_by"]), ("qwen-image-2.1", "model", "schneewolf"))
        self.assertEqual(m["schneewolf"]["kind"], "image")
        self.assertIs(m["schneewolf"]["edits"], True)
        self.assertIn("1024x1024", m["schneewolf"]["sizes"])
        status, _ = request(self.base + "/v1/models/qwen-image-2.1")
        self.assertEqual(status, 200)
        status, body = request(self.base + "/v1/models/nope")
        self.assertOpenAIError(status, body, 404, "invalid_request_error")

    def test_unknown_route(self):
        status, body = request(self.base + "/v1/chat/completions", {"x": 1})
        self.assertOpenAIError(status, body, 404, "invalid_request_error")

    # ---- generations

    def test_generation_happy_path(self):
        status, body = self.gen(prompt="a wolf in snow", response_format="b64_json")
        self.assertEqual(status, 200, body)
        self.assertIsInstance(body["created"], int)
        self.assertEqual(len(body["data"]), 1)
        self.assertEqual(base64.b64decode(body["data"][0]["b64_json"]), FAKE_WEBP)
        self.assertIsNone(body["data"][0]["revised_prompt"])
        # upstream got defaults
        self.assertEqual(self.up.calls, [("generate", ["a wolf in snow", "1:1", 1024, 30, -1])])
        sw = body["schneewolf"]
        self.assertEqual(sw["model"], "qwen-image-2.1")
        self.assertEqual(sw["seed"], 777)  # parsed from the info string (random seed)
        self.assertEqual(sw["steps"], 30)
        self.assertEqual(sw["size"], "1024x1024")
        self.assertIsInstance(sw["elapsed_ms"], int)
        # honest about the format: png requested by default, webp delivered
        self.assertEqual(body["output_format"], "webp")
        self.assertEqual(sw["output_format"], "webp")
        self.assertEqual(sw["output_format_requested"], "png")

    def test_generation_png_upstream_honoured(self):
        self.up.image_bytes = FAKE_PNG
        status, body = self.gen(prompt="x", output_format="png")
        self.assertEqual(status, 200)
        self.assertEqual(body["output_format"], "png")
        self.assertNotIn("output_format_requested", body["schneewolf"])

    def test_generation_size_mapping(self):
        status, body = self.gen(prompt="wide", size="1920x1080")
        self.assertEqual(status, 200)
        self.assertEqual(self.up.calls[-1][1][1:3], ["16:9", 1920])
        self.assertEqual(body["schneewolf"]["size"], "1920x1080")
        self.assertEqual(body["size"], "1920x1080")
        status, body = self.gen(prompt="tall", size="832x1216")
        self.assertEqual(self.up.calls[-1][1][1:3], ["2:3", 1216])
        status, body = self.gen(prompt="auto", size="auto")
        self.assertEqual(self.up.calls[-1][1][1:3], ["1:1", 1024])
        status, body = self.gen(prompt="bad", size="huge")
        self.assertOpenAIError(status, body, 400, "invalid_request_error")

    def test_seed_steps_forwarded(self):
        status, body = self.gen(prompt="x", seed=42, steps=20, negative_prompt="ugly",
                                guidance=4.5, some_unknown_field={"a": 1})
        self.assertEqual(status, 200, body)
        self.assertEqual(self.up.calls[-1][1], ["x", "1:1", 1024, 20, 42])
        self.assertEqual(body["schneewolf"]["seed"], 42)
        self.assertEqual(body["schneewolf"]["steps"], 20)
        # steps clamped to the upstream slider range; seed -1 stays random
        self.gen(prompt="x", steps=500, seed=-1)
        self.assertEqual(self.up.calls[-1][1][3:], [q.STEPS_MAX, -1])
        status, body = self.gen(prompt="x", seed="abc")
        self.assertOpenAIError(status, body, 400, "invalid_request_error")

    def test_n2(self):
        status, body = self.gen(prompt="two", n=2, seed=10)
        self.assertEqual(status, 200, body)
        self.assertEqual(len(body["data"]), 2)
        for d in body["data"]:
            self.assertEqual(base64.b64decode(d["b64_json"]), FAKE_WEBP)
        self.assertEqual([c[1][4] for c in self.up.calls], [10, 11])
        self.assertEqual(body["schneewolf"]["seeds"], [10, 11])
        self.assertEqual(body["schneewolf"]["seed"], 10)

    def test_n_over_cap(self):
        status, body = self.gen(prompt="many", n=5)
        self.assertOpenAIError(status, body, 400, "invalid_request_error")
        status, body = self.gen(prompt="none", n=0)
        self.assertOpenAIError(status, body, 400, "invalid_request_error")
        self.assertEqual(self.up.calls, [])

    def test_upstream_error(self):
        status, body = self.gen(prompt="please FAIL")
        self.assertOpenAIError(status, body, 500, "server_error")
        self.assertIn("CUDA out of memory", body["error"]["message"])

    def test_missing_prompt(self):
        status, body = self.gen(n=1)
        self.assertOpenAIError(status, body, 400, "invalid_request_error")
        status, body = self.gen(prompt="   ")
        self.assertOpenAIError(status, body, 400, "invalid_request_error")
        status, body = request(self.base + "/v1/images/generations", b"{not json",
                               {"Content-Type": "application/json"})
        self.assertOpenAIError(status, body, 400, "invalid_request_error")
        self.assertEqual(self.up.calls, [])

    def test_unknown_model_and_bad_formats(self):
        status, body = self.gen(prompt="x", model="dall-e-3")
        self.assertOpenAIError(status, body, 404, "invalid_request_error")
        status, body = self.gen(prompt="x", model="qwen-image-2.1")
        self.assertEqual(status, 200)
        status, body = self.gen(prompt="x", response_format="url")
        self.assertOpenAIError(status, body, 400, "invalid_request_error")
        status, body = self.gen(prompt="x", output_format="gif")
        self.assertOpenAIError(status, body, 400, "invalid_request_error")

    def test_requests_serialised(self):
        self.up.stream_delay = 0.3
        results = []

        def worker(i):
            results.append(self.gen(prompt="p%d" % i))

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual([r[0] for r in results], [200, 200, 200])
        self.assertEqual(self.up.max_active, 1)

    # ---- edits

    def edit(self, fields, files):
        body, headers = multipart(fields, files)
        return request(self.base + "/v1/images/edits", body, headers)

    def test_edit_one_image(self):
        img = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 3
        status, body = self.edit({"prompt": "make it night", "size": "1536x1024", "seed": "5",
                                  "steps": "12", "response_format": "b64_json"},
                                 [("image", "in.png", img)])
        self.assertEqual(status, 200, body)
        self.assertEqual(base64.b64decode(body["data"][0]["b64_json"]), FAKE_WEBP)
        self.assertEqual(self.up.uploads, [("in.png", img)])
        fn, data = self.up.calls[-1]
        self.assertEqual(fn, "edit")
        self.assertEqual(data[0], "make it night")
        self.assertEqual(len(data[1]), 1)
        fd = data[1][0]
        self.assertEqual(fd["meta"], {"_type": "gradio.FileData"})
        self.assertEqual(self.up.files[fd["path"]], img)  # path is what upload returned
        self.assertEqual(data[2:], [1536, 12, 5])
        self.assertEqual(body["schneewolf"]["seed"], 5)
        self.assertEqual(body["schneewolf"]["steps"], 12)

    def test_edit_two_images_brackets(self):
        a, b = b"first" + bytes(range(256)), b"second\r\n\r\n--"
        status, body = self.edit({"prompt": "combine", "n": "2"},
                                 [("image[]", "a.png", a), ("image[]", "b.png", b)])
        self.assertEqual(status, 200, body)
        self.assertEqual(len(body["data"]), 2)
        self.assertEqual(self.up.uploads, [("a.png", a), ("b.png", b)])  # uploaded once
        self.assertEqual(len(self.up.calls), 2)
        for _, data in self.up.calls:
            self.assertEqual([self.up.files[f["path"]] for f in data[1]], [a, b])

    def test_edit_errors(self):
        status, body = self.edit({"prompt": "no image"}, [])
        self.assertOpenAIError(status, body, 400, "invalid_request_error")
        status, body = self.edit({}, [("image", "a.png", b"x")])
        self.assertOpenAIError(status, body, 400, "invalid_request_error")
        status, body = self.edit({"prompt": "x", "n": "9"}, [("image", "a.png", b"x")])
        self.assertOpenAIError(status, body, 400, "invalid_request_error")
        status, body = request(self.base + "/v1/images/edits", {"prompt": "json body"})
        self.assertOpenAIError(status, body, 400, "invalid_request_error")
        status, body = self.edit({"prompt": "FAIL now"}, [("image", "a.png", b"x")])
        self.assertOpenAIError(status, body, 500, "server_error")
        self.assertEqual(len(self.up.calls), 1)


if __name__ == "__main__":
    unittest.main()
