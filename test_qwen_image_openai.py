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
        self.gate = None  # threading.Event: when set, streams block until it is set
        self.started = threading.Event()  # set whenever a stream starts running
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
                    fake.started.set()
                    if fake.gate is not None:
                        fake.gate.wait(30)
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


def start_adapter(upstream, **kw):
    srv = q.Server(("127.0.0.1", 0), q.Adapter(upstream, model_id="qwen-image-2.1", timeout=30, **kw))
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


# --------------------------------------------------------------------------- sd.cpp native API


def _cxx_as_bool(v, default=False):
    """firn::json::Value::as_bool."""
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return v != 0
    if isinstance(v, str):
        return v in ("True", "true", "1") or (v not in ("False", "false", "0", "") and default)
    return default


def _cxx_as_string(v, default=""):
    if isinstance(v, str):
        return v
    if isinstance(v, bool):
        return "True" if v else "False"
    if isinstance(v, (int, float)):
        return "%d" % v if float(v).is_integer() else "%g" % v
    return default


def _cxx_as_number(v, default=0.0):
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return default
    return default


def _cxx_get(v, key):
    return v.get(key) if isinstance(v, dict) else None


def _cxx_items(v):
    return v if isinstance(v, list) else list(v.values()) if isinstance(v, dict) else []


def firn_capabilities(v):
    """Line-for-line port of firn::genhttp::capabilities() (Firn app/src/GenerateBackend.cpp)."""
    assert isinstance(v, dict)
    assert "features" in v or "defaults" in v or "features_by_mode" in v, "not a stable-diffusion.cpp server"
    out = {}
    m = v.get("model")
    if isinstance(m, dict):
        out["model"] = _cxx_as_string(m.get("name")) or _cxx_as_string(m.get("stem"))
    else:
        out["model"] = _cxx_as_string(m)
    if not out["model"]:
        out["model"] = _cxx_as_string(v.get("current_mode"), "ready")

    def strings(a, key):
        res = []
        for e in _cxx_items(a):
            s = _cxx_as_string(e.get(key)) if isinstance(e, dict) else _cxx_as_string(e)
            if s:
                res.append(s)
        return res

    out["samplers"] = strings(v.get("samplers"), "name")
    ups = []
    for e in _cxx_items(v.get("upscalers")):
        e = e if isinstance(e, dict) else {}
        usable = _cxx_as_bool(e.get("image_upscale")) if "image_upscale" in e else _cxx_as_bool(e.get("model"))
        if usable and _cxx_as_string(e.get("name")):
            ups.append(_cxx_as_string(e.get("name")))
    out["upscalers"] = ups
    out["can_upscale"] = _cxx_as_bool(v.get("upscale")) and bool(ups)
    out["schedulers"] = strings(v.get("schedulers"), "name")
    loras = []
    for e in _cxx_items(v.get("loras")):
        name, path = _cxx_as_string(_cxx_get(e, "name")), _cxx_as_string(_cxx_get(e, "path"))
        path = path or name
        name = name or path
        if path:
            loras.append((name, path))
    out["loras"] = loras

    feat = _cxx_get(v.get("features_by_mode"), "img_gen") if "features_by_mode" in v else v.get("features")

    def feature(name):
        if isinstance(feat, dict):
            return _cxx_as_bool(feat.get(name)) or name in feat  # the C++ really does this
        return any(_cxx_as_string(x) == name for x in _cxx_items(feat))

    out["takes_init"] = feature("init_image")
    out["takes_mask"] = feature("mask_image")
    out["takes_refs"] = feature("ref_images")
    out["takes_lora"] = feature("lora")
    lim = v.get("limits")
    for k, src in (("min_width", "min_width"), ("max_width", "max_width"), ("min_height", "min_height"),
                   ("max_height", "max_height"), ("max_batch", "max_batch_count")):
        out[k] = int(_cxx_as_number(_cxx_get(lim, src)))
    d = _cxx_get(v.get("defaults_by_mode"), "img_gen") if "defaults_by_mode" in v else v.get("defaults")
    out["width"] = int(_cxx_as_number(_cxx_get(d, "width")))
    out["height"] = int(_cxx_as_number(_cxx_get(d, "height")))
    sp = _cxx_get(d, "sample_params")
    out["steps"] = int(_cxx_as_number(_cxx_get(sp, "sample_steps")))
    out["txt_cfg"] = _cxx_as_number(_cxx_get(_cxx_get(sp, "guidance"), "txt_cfg"))
    out["sampler"] = _cxx_as_string(_cxx_get(sp, "sample_method"))
    out["scheduler"] = _cxx_as_string(_cxx_get(sp, "scheduler"))
    return out


# Top-level keys of a real sd-server's capabilities (GET 192.168.8.217:1234, 2026-12-03).
REAL_SDSERVER_KEYS = {
    "current_mode", "defaults", "defaults_by_mode", "features", "features_by_mode", "limits",
    "loras", "model", "output_formats", "output_formats_by_mode", "samplers", "schedulers",
    "supported_modes", "upscalers",
}


def b64(data):
    return base64.b64encode(data).decode("ascii")


class NativeTests(unittest.TestCase):
    def setUp(self):
        self.up = FakeGradio()
        self.srv, self.base = start_adapter(self.up.url)

    def tearDown(self):
        if self.up.gate is not None:
            self.up.gate.set()
        self.srv.shutdown()
        self.srv.server_close()
        self.up.close()

    def submit(self, **body):
        return request(self.base + "/sdcpp/v1/img_gen", body)

    def job(self, jid, base=None):
        return request((base or self.base) + "/sdcpp/v1/jobs/" + jid)

    def wait(self, jid, base=None, timeout=20):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            status, body = self.job(jid, base)
            self.assertEqual(status, 200, body)
            if body["status"] in ("completed", "failed", "cancelled"):
                return body
            time.sleep(0.02)
        self.fail("job %s did not finish" % jid)

    def wait_status(self, jid, want, timeout=10):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            body = self.job(jid)[1]
            if body["status"] == want:
                return body
            time.sleep(0.01)
        self.fail("job %s never became %s" % (jid, want))

    def assertNativeError(self, status, body, want_status, contains=None):
        self.assertEqual(status, want_status, body)
        self.assertIsInstance(body.get("error"), str, body)  # sd-server shape: {"error": "..."}
        if contains:
            self.assertIn(contains, body["error"])

    # ---- capabilities

    def test_capabilities_shape(self):
        status, caps = request(self.base + "/sdcpp/v1/capabilities")
        self.assertEqual(status, 200)
        self.assertLessEqual(REAL_SDSERVER_KEYS, set(caps))  # every key a real sd-server has
        self.assertEqual(caps["model"]["name"], "Qwen-Image 2.1")
        self.assertEqual(caps["supported_modes"], ["img_gen"])
        self.assertEqual(caps["current_mode"], "img_gen")
        self.assertEqual(caps["features"], caps["features_by_mode"]["img_gen"])
        self.assertEqual(caps["defaults"], caps["defaults_by_mode"]["img_gen"])
        self.assertEqual(caps["output_formats"], ["webp"])
        feats = caps["features_by_mode"]["img_gen"]
        self.assertEqual(feats, {"ref_images": True, "cancel_queued": True})
        for absent in ("init_image", "mask_image", "lora", "cancel_generating", "hires"):
            self.assertIn(absent, caps["unsupported_features_by_mode"]["img_gen"])
        self.assertEqual(caps["limits"], {"min_width": 768, "max_width": 2048, "min_height": 768,
                                          "max_height": 2048, "max_batch_count": 1,
                                          "max_queue_size": q.NATIVE_MAX_QUEUE})
        self.assertNotIn("upscale", caps)

    def test_capabilities_as_firn_reads_them(self):
        caps = firn_capabilities(request(self.base + "/sdcpp/v1/capabilities")[1])
        self.assertEqual(caps, {
            "model": "Qwen-Image 2.1",
            "samplers": [], "schedulers": [], "loras": [],  # combos and LoRA tree hidden
            "upscalers": [], "can_upscale": False,  # Image > Upscale unavailable
            "takes_init": False, "takes_mask": False,  # Fill disabled
            "takes_refs": True,  # Edit layer + reference layers enabled
            "takes_lora": False,
            "min_width": 768, "max_width": 2048, "min_height": 768, "max_height": 2048,
            "max_batch": 1,  # "At once" hidden
            "width": 1024, "height": 1024, "steps": 30, "txt_cfg": 0.0,
            "sampler": "default", "scheduler": "default",
        })

    def test_firn_port_flags_false_keys(self):
        # Why features omits unsupported flags: Firn reads a present-but-false key as true.
        self.assertTrue(firn_capabilities({"features": {"mask_image": False}})["takes_mask"])

    # ---- jobs

    def test_generate_roundtrip(self):
        status, sub = self.submit(prompt="a wolf", width=1344, height=768, seed=42,
                                  sample_params={"sample_steps": 20, "sample_method": "euler",
                                                 "guidance": {"txt_cfg": 7}},
                                  negative_prompt="ugly", strength=0.75, some_unknown={"x": 1})
        self.assertEqual(status, 202, sub)
        self.assertEqual(sub["kind"], "img_gen")
        self.assertEqual(sub["status"], "queued")
        self.assertTrue(sub["id"].startswith("job_"))
        self.assertEqual(sub["poll_url"], "/sdcpp/v1/jobs/" + sub["id"])
        self.assertIsInstance(sub["created"], int)
        done = self.wait(sub["id"])
        self.assertEqual(done["status"], "completed", done)
        self.assertEqual(done["progress"], 1.0)
        self.assertIsNone(done["error"])
        self.assertIsInstance(done["started"], int)
        self.assertIsInstance(done["completed"], int)
        self.assertEqual(done["queue_position"], 0)
        res = done["result"]
        self.assertEqual(base64.b64decode(res["images"][0]["b64_json"]), FAKE_WEBP)
        self.assertEqual(res["images"][0]["index"], 0)
        self.assertEqual(res["output_format"], "webp")
        self.assertEqual((res["seed"], res["steps"], res["size"]), (42, 20, "1344x756"))
        self.assertEqual((res["width"], res["height"], res["mode"]), (1344, 756, "generate"))
        self.assertEqual(self.up.calls, [("generate", ["a wolf", "16:9", 1344, 20, 42])])

    def test_generate_defaults_and_clamps(self):
        jid = self.submit(prompt="plain")[1]["id"]
        self.assertEqual(self.wait(jid)["status"], "completed")
        self.assertEqual(self.up.calls[-1], ("generate", ["plain", "1:1", 1024, 30, -1]))
        jid = self.submit(prompt="big", width=4096, height=4096, seed=-5,
                          sample_params={"sample_steps": 999})[1]["id"]
        self.wait(jid)
        self.assertEqual(self.up.calls[-1], ("generate", ["big", "1:1", 2048, q.STEPS_MAX, -1]))

    def test_ref_images_route_to_edit_in_order(self):
        a = FAKE_PNG
        b = b"\xff\xd8\xff\xe0" + bytes(range(256)) + b"\r\n--"
        c = b"RIFF\x00\x00\x00\x00WEBP" + b"third"
        status, sub = self.submit(prompt="put the hat from picture 2 on the dog", width=1536,
                                  height=1024, seed=7, sample_params={"sample_steps": 12},
                                  ref_images=[b64(a), "data:image/jpeg;base64," + b64(b), b64(c)])
        self.assertEqual(status, 202, sub)
        done = self.wait(sub["id"])
        self.assertEqual(done["status"], "completed", done)
        self.assertEqual(base64.b64decode(done["result"]["images"][0]["b64_json"]), FAKE_WEBP)
        self.assertEqual(done["result"]["mode"], "edit")
        self.assertEqual([u[1] for u in self.up.uploads], [a, b, c])
        self.assertEqual([u[0] for u in self.up.uploads], ["ref_0.png", "ref_1.jpeg", "ref_2.webp"])
        fn, data = self.up.calls[-1]
        self.assertEqual(fn, "edit")
        self.assertEqual(data[0], "put the hat from picture 2 on the dog")
        self.assertEqual([self.up.files[f["path"]] for f in data[1]], [a, b, c])
        self.assertTrue(all(f["meta"] == {"_type": "gradio.FileData"} for f in data[1]))
        self.assertEqual(data[2:], [1536, 12, 7])

    def test_init_and_mask_rejected(self):
        for field in ("init_image", "mask_image"):
            status, body = self.submit(prompt="x", **{field: b64(FAKE_PNG)})
            self.assertNativeError(status, body, 400, "ref_images")
            self.assertIn(field, body["error"])
        # null / empty values are what a client sends when it has nothing: accepted
        status, body = self.submit(prompt="x", init_image=None, mask_image="", ref_images=[])
        self.assertEqual(status, 202, body)
        self.wait(body["id"])
        self.assertEqual([c[0] for c in self.up.calls], ["generate"])

    def test_submission_errors(self):
        status, body = request(self.base + "/sdcpp/v1/img_gen", b"", {"Content-Type": "application/json"})
        self.assertNativeError(status, body, 400, "empty body")
        status, body = request(self.base + "/sdcpp/v1/img_gen", b"{nope", {"Content-Type": "application/json"})
        self.assertNativeError(status, body, 400, "invalid json")
        status, body = request(self.base + "/sdcpp/v1/img_gen", b"[1]", {"Content-Type": "application/json"})
        self.assertNativeError(status, body, 400)
        self.assertNativeError(*self.submit(width=512), want_status=400, contains="prompt")
        self.assertNativeError(*self.submit(prompt="x", ref_images=["!!not base64!!"]),
                               want_status=400, contains="ref_images[0]")
        self.assertNativeError(*self.submit(prompt="x", ref_images="abc"), want_status=400)
        self.assertNativeError(*self.submit(prompt="x", batch_count=2), want_status=400, contains="batch_count")
        self.assertNativeError(*self.submit(prompt="x", lora=[{"path": "a", "multiplier": 1}]),
                               want_status=400, contains="lora")
        self.assertNativeError(*self.submit(prompt="x", control_image=b64(FAKE_PNG)), want_status=400)
        self.assertNativeError(*self.submit(prompt="x", seed="abc"), want_status=400)
        self.assertEqual(self.up.calls, [])

    def test_failed_job(self):
        jid = self.submit(prompt="please FAIL")[1]["id"]
        done = self.wait(jid)
        self.assertEqual(done["status"], "failed")
        self.assertIsNone(done["result"])
        self.assertEqual(done["error"]["code"], "generation_failed")
        self.assertIn("CUDA out of memory", done["error"]["message"])
        # the worker survives a failure
        jid = self.submit(prompt="fine")[1]["id"]
        self.assertEqual(self.wait(jid)["status"], "completed")

    def test_cancel_queued_not_generating(self):
        self.up.gate = threading.Event()
        first = self.submit(prompt="first")[1]["id"]
        second = self.submit(prompt="second")[1]["id"]
        gen = self.wait_status(first, "generating")
        self.assertEqual(gen["queue_position"], 0)
        self.assertGreaterEqual(gen["progress"], 0.0)
        self.assertLess(gen["progress"], 1.0)
        queued = self.job(second)[1]
        self.assertEqual((queued["status"], queued["queue_position"], queued["progress"]), ("queued", 1, 0.0))

        status, body = request(self.base + "/sdcpp/v1/jobs/%s/cancel" % first, {})
        self.assertNativeError(status, body, 409, "generating")
        status, body = request(self.base + "/sdcpp/v1/jobs/%s/cancel" % second, {})
        self.assertEqual(status, 200, body)
        self.assertEqual(body["status"], "cancelled")
        self.assertEqual(body["error"], {"code": "cancelled", "message": "job cancelled by client"})

        self.up.gate.set()
        self.assertEqual(self.wait(first)["status"], "completed")
        self.assertEqual(self.wait(second)["status"], "cancelled")
        time.sleep(0.2)
        self.assertEqual([c[1][0] for c in self.up.calls], ["first"])  # second never ran
        # cancelling a finished job is a no-op that returns it
        status, body = request(self.base + "/sdcpp/v1/jobs/%s/cancel" % first, {})
        self.assertEqual((status, body["status"]), (200, "completed"))

    def test_fifo_and_shared_lock_with_openai(self):
        self.up.stream_delay = 0.15
        results = {}

        def openai(tag):
            results[tag] = request(self.base + "/v1/images/generations", {"prompt": tag})

        t1 = threading.Thread(target=openai, args=("oa-1",))
        t1.start()
        self.up.started.wait(5)  # the OpenAI request holds the upstream
        ids = [self.submit(prompt="native-%d" % i)[1]["id"] for i in range(3)]
        t2 = threading.Thread(target=openai, args=("oa-2",))
        t2.start()
        for jid in ids:
            self.assertEqual(self.wait(jid)["status"], "completed")
        t1.join()
        t2.join()
        self.assertEqual(results["oa-1"][0], 200)
        self.assertEqual(results["oa-2"][0], 200)
        self.assertEqual(self.up.max_active, 1)  # never two upstream jobs at once
        order = [c[1][0] for c in self.up.calls]
        self.assertEqual(order[0], "oa-1")
        self.assertEqual([p for p in order if p.startswith("native")],
                         ["native-0", "native-1", "native-2"])  # FIFO among native jobs
        self.assertEqual(len(order), 5)

    def test_queue_full(self):
        self.up.gate = threading.Event()
        srv, base = start_adapter(self.up.url, max_queue=2)
        try:
            for i in range(2):
                status, _ = request(base + "/sdcpp/v1/img_gen", {"prompt": "p%d" % i})
                self.assertEqual(status, 202)
            status, body = request(base + "/sdcpp/v1/img_gen", {"prompt": "p2"})
            self.assertNativeError(status, body, 429, "queue is full")
            caps = request(base + "/sdcpp/v1/capabilities")[1]
            self.assertEqual(caps["limits"]["max_queue_size"], 2)
        finally:
            self.up.gate.set()
            time.sleep(0.3)
            srv.shutdown()
            srv.server_close()

    def test_unknown_job_and_routes(self):
        self.assertNativeError(*self.job("job_nope"), want_status=404, contains="job not found")
        status, body = request(self.base + "/sdcpp/v1/jobs/job_nope/cancel", {})
        self.assertNativeError(status, body, 404, "job not found")
        self.assertNativeError(*request(self.base + "/sdcpp/v1/vid_gen", {"prompt": "x"}), want_status=404)
        self.assertNativeError(*request(self.base + "/sdcpp/v1/upscale", {"image": "x"}), want_status=404)
        self.assertNativeError(*request(self.base + "/sdcpp/v1/nothing"), want_status=404)

    def test_eviction(self):
        srv, base = start_adapter(self.up.url, keep_finished=2)
        try:
            ids = []
            for i in range(3):
                jid = request(base + "/sdcpp/v1/img_gen", {"prompt": "p%d" % i})[1]["id"]
                self.wait(jid, base)
                ids.append(jid)
            # only the newest two finished jobs are kept; the evicted one is 410 Gone
            self.assertNativeError(*self.job(ids[0], base), want_status=410, contains="expired")
            self.assertEqual(self.job(ids[1], base)[0], 200)
            self.assertEqual(self.job(ids[2], base)[0], 200)
            # and finished jobs expire after the TTL
            srv.adapter.job_ttl = 0.0
            self.assertNativeError(*self.job(ids[2], base), want_status=410)
            self.assertEqual(srv.adapter.jobs, {})
            self.assertNativeError(*self.job("job_never", base), want_status=404)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_decode_image_field(self):
        self.assertEqual(q.decode_image_field(b64(FAKE_PNG), "x"), FAKE_PNG)
        self.assertEqual(q.decode_image_field("data:image/png;base64," + b64(FAKE_PNG), "x"), FAKE_PNG)
        wrapped = "\n".join(b64(FAKE_PNG)[i:i + 76] for i in range(0, len(b64(FAKE_PNG)), 76))
        self.assertEqual(q.decode_image_field(wrapped, "x"), FAKE_PNG)
        self.assertEqual(q.decode_image_field(b64(FAKE_PNG).rstrip("="), "x"), FAKE_PNG)
        for bad in ("", None, 5, "data:image/png,rawtext", "@@@@"):
            with self.assertRaises(q.ApiError):
                q.decode_image_field(bad, "x")


if __name__ == "__main__":
    unittest.main()
