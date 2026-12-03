#!/usr/bin/env python3
"""OpenAI-compatible image API (Schneewolf image API v1) in front of a Gradio Qwen-Image app.

Standard library only; Python 3.10+.

Endpoints:
  GET  /health                  -> 200 {"ok": true} if the Gradio upstream answers, else 503
  GET  /v1/models               -> the single configured model (+ `schneewolf` block)
  POST /v1/images/generations   -> JSON body, calls Gradio /generate
  POST /v1/images/edits         -> multipart body, uploads images, calls Gradio /edit

Upstream calling convention (Gradio 6, api prefix /gradio_api):
  POST {base}/gradio_api/call/{fn}  {"data": [...]}   -> {"event_id": "..."}
  GET  {base}/gradio_api/call/{fn}/{event_id}          -> SSE; "event: complete" carries
       data: [FileData, "seed 42 · 1024x1024 · 30 steps · 57s total ..."]
  POST {base}/gradio_api/upload  multipart "files"     -> ["/tmp/gradio/.../x.png", ...]
"""

import argparse
import base64
import email.parser
import email.policy
import json
import logging
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

__version__ = "1.0.0"

log = logging.getLogger("qwen_image_openai")

# Aspect ratios offered by the Gradio app's "ratio" dropdown, as (label, w/h).
RATIOS = [
    ("1:1", 1.0),
    ("4:3", 4 / 3),
    ("3:4", 3 / 4),
    ("3:2", 3 / 2),
    ("2:3", 2 / 3),
    ("16:9", 16 / 9),
    ("9:16", 9 / 16),
]
# Ranges declared by the upstream sliders (gradio_api_info.json).
LONG_SIDE_MIN, LONG_SIDE_MAX, LONG_SIDE_DEFAULT = 768, 2048, 1024
STEPS_MIN, STEPS_MAX = 8, 50
MAX_N = 4
MAX_EDIT_IMAGES = 10  # "Images (up to 10)"
MAX_BODY_BYTES = 64 * 1024 * 1024
OUTPUT_FORMATS = ("png", "webp", "jpeg")

MODEL_INFO = {
    "kind": "image",
    "edits": True,
    "prompt_style": "Natural-language sentences; renders text well. No negative prompt.",
    "sizes": ["1024x1024", "1152x864", "864x1152", "1216x832", "832x1216", "1344x768", "768x1344"],
    "seconds_per_image": 60,
}


# --------------------------------------------------------------------------- errors


class ApiError(Exception):
    """An error that maps directly onto an OpenAI-shaped error response."""

    def __init__(self, status, message, err_type=None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.err_type = err_type or ("invalid_request_error" if status < 500 else "server_error")


def error_body(message, err_type):
    return {"error": {"message": message, "type": err_type, "code": None}}


# --------------------------------------------------------------------------- pure helpers


def map_size(size):
    """OpenAI size ("WxH" | "auto" | None) -> (gradio ratio label, long_side)."""
    if size is None or size == "" or size == "auto":
        return "1:1", LONG_SIDE_DEFAULT
    if not isinstance(size, str):
        raise ApiError(400, "size must be a string like '1024x1024' or 'auto'")
    m = re.fullmatch(r"\s*(\d+)\s*[xX×]\s*(\d+)\s*", size)
    if not m:
        raise ApiError(400, "invalid size %r; expected 'WxH' or 'auto'" % size)
    w, h = int(m.group(1)), int(m.group(2))
    if w <= 0 or h <= 0:
        raise ApiError(400, "invalid size %r; width and height must be positive" % size)
    target = math.log(w / h)
    label = min(RATIOS, key=lambda r: abs(math.log(r[1]) - target))[0]
    long_side = max(LONG_SIDE_MIN, min(LONG_SIDE_MAX, max(w, h)))
    return label, long_side


def long_side_for(size):
    return map_size(size)[1]


_INFO_SEED = re.compile(r"seed\s+(-?\d+)", re.I)
_INFO_SIZE = re.compile(r"(\d+)\s*[x×]\s*(\d+)")
_INFO_STEPS = re.compile(r"(\d+)\s+steps?\b", re.I)
_INFO_TOTAL = re.compile(r"(\d+(?:\.\d+)?)\s*s\s+total", re.I)


def parse_info(info):
    """Parse 'seed 42 · 1024x1024 · 30 steps · 57s total (...) · GPU peak 17.8 GiB'."""
    out = {"seed": None, "size": None, "steps": None, "upstream_seconds": None}
    if not isinstance(info, str):
        return out
    m = _INFO_SEED.search(info)
    if m:
        out["seed"] = int(m.group(1))
    m = _INFO_SIZE.search(info)
    if m:
        out["size"] = "%sx%s" % (m.group(1), m.group(2))
    m = _INFO_STEPS.search(info)
    if m:
        out["steps"] = int(m.group(1))
    m = _INFO_TOTAL.search(info)
    if m:
        out["upstream_seconds"] = float(m.group(1))
    return out


def sniff_format(data):
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if data[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return None


def _as_int(value, name):
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ApiError(400, "%s must be an integer" % name)
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            pass
    raise ApiError(400, "%s must be an integer" % name)


def parse_multipart(content_type, body):
    """Parse multipart/form-data with the email package. Returns (fields, files).

    fields: {name: str} (last value wins); files: [(name, filename, content_type, bytes)].
    """
    head = ("Content-Type: %s\r\nMIME-Version: 1.0\r\n\r\n" % content_type).encode("latin-1")
    msg = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(head + body)
    if not msg.is_multipart():
        raise ApiError(400, "malformed multipart/form-data body")
    fields, files = {}, []
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if filename is not None:
            files.append((name, filename, part.get_content_type(), payload))
        else:
            charset = part.get_content_charset() or "utf-8"
            fields[name] = payload.decode(charset, errors="replace")
    return fields, files


def encode_multipart(field, files):
    """Build a multipart/form-data body. files: [(filename, content_type, bytes)]."""
    boundary = "----qwenimageopenai" + uuid.uuid4().hex
    chunks = []
    for filename, ctype, data in files:
        safe = filename.replace('"', "_").replace("\r", "_").replace("\n", "_")
        chunks.append(
            (
                "--%s\r\nContent-Disposition: form-data; name=\"%s\"; filename=\"%s\"\r\n"
                "Content-Type: %s\r\n\r\n" % (boundary, field, safe, ctype)
            ).encode("utf-8")
        )
        chunks.append(data)
        chunks.append(b"\r\n")
    chunks.append(("--%s--\r\n" % boundary).encode("ascii"))
    return "multipart/form-data; boundary=%s" % boundary, b"".join(chunks)


# --------------------------------------------------------------------------- upstream client


class GradioClient:
    def __init__(self, base, timeout=900.0, read_timeout=180.0):
        self.base = base.rstrip("/")
        self.api = self.base + "/gradio_api"
        self.timeout = timeout  # total budget for one job
        self.read_timeout = read_timeout  # per socket read (heartbeats arrive far more often)
        # Never route LAN traffic through an http_proxy from the environment.
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _open(self, req, timeout):
        try:
            return self.opener.open(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            detail = e.read()[:500].decode("utf-8", "replace")
            raise ApiError(500, "upstream HTTP %d for %s: %s" % (e.code, req.full_url, detail))
        except (urllib.error.URLError, OSError) as e:
            reason = getattr(e, "reason", e)
            raise ApiError(503, "upstream not reachable at %s: %s" % (self.base, reason))

    def ping(self, timeout=5.0):
        try:
            with self._open(urllib.request.Request(self.api + "/info"), timeout) as r:
                r.read()
                return True, None
        except ApiError as e:
            return False, e.message

    def upload(self, files):
        """files: [(filename, content_type, bytes)] -> list of server paths."""
        ctype, body = encode_multipart("files", files)
        req = urllib.request.Request(
            self.api + "/upload", data=body, method="POST", headers={"Content-Type": ctype}
        )
        with self._open(req, self.read_timeout) as r:
            raw = r.read()
        try:
            paths = json.loads(raw)
        except ValueError:
            raise ApiError(500, "upstream upload returned non-JSON: %r" % raw[:200])
        if not isinstance(paths, list) or len(paths) != len(files):
            raise ApiError(500, "upstream upload returned unexpected result: %r" % (paths,))
        return paths

    def call(self, fn, data):
        """Run a Gradio function; returns the list from the 'complete' event."""
        req = urllib.request.Request(
            "%s/call/%s" % (self.api, fn),
            data=json.dumps({"data": data}).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with self._open(req, self.read_timeout) as r:
            raw = r.read()
        try:
            event_id = json.loads(raw)["event_id"]
        except (ValueError, KeyError, TypeError):
            raise ApiError(500, "upstream call returned no event_id: %r" % raw[:200])
        return self._stream("%s/call/%s/%s" % (self.api, fn, event_id))

    def _stream(self, url):
        deadline = time.monotonic() + self.timeout
        with self._open(urllib.request.Request(url, headers={"Accept": "text/event-stream"}),
                        self.read_timeout) as r:
            event, data_lines = "message", []
            for raw in r:
                if time.monotonic() > deadline:
                    raise ApiError(500, "upstream timed out after %ds" % self.timeout)
                line = raw.decode("utf-8", "replace").rstrip("\r\n")
                if line:
                    if line.startswith(":"):
                        continue
                    key, _, value = line.partition(":")
                    if value.startswith(" "):
                        value = value[1:]
                    if key == "event":
                        event = value
                    elif key == "data":
                        data_lines.append(value)
                    continue
                # blank line: dispatch
                result = self._dispatch(event, "\n".join(data_lines))
                if result is not None:
                    return result
                event, data_lines = "message", []
            # stream ended without a trailing blank line
            if data_lines:
                result = self._dispatch(event, "\n".join(data_lines))
                if result is not None:
                    return result
        raise ApiError(500, "upstream event stream ended without a result")

    @staticmethod
    def _dispatch(event, data):
        if event == "complete":
            try:
                payload = json.loads(data)
            except ValueError:
                raise ApiError(500, "upstream sent unparsable result: %r" % data[:200])
            if not isinstance(payload, list) or not payload:
                raise ApiError(500, "upstream sent unexpected result: %r" % (payload,))
            return payload
        if event == "error":
            msg = data
            try:
                parsed = json.loads(data)
                if isinstance(parsed, dict):
                    parsed = parsed.get("error") or parsed.get("message") or parsed
                msg = parsed if isinstance(parsed, str) else json.dumps(parsed)
            except ValueError:
                pass
            if not msg or msg == "null":
                msg = "generation failed (no details; enable show_error in the Gradio app)"
            raise ApiError(500, "upstream error: %s" % msg)
        return None  # heartbeat / generating / message

    def file_url(self, filedata):
        """Resolve a FileData to a download URL on the configured upstream base."""
        if isinstance(filedata, str):
            filedata = {"path": filedata}
        if not isinstance(filedata, dict):
            raise ApiError(500, "upstream returned no image: %r" % (filedata,))
        url = filedata.get("url")
        if url:
            if url.startswith("data:"):
                return url
            parsed = urllib.parse.urlsplit(url)
            # Gradio builds the url from the Host header it saw; re-anchor it on our base so
            # it works whatever address the upstream thinks it has.
            marker = parsed.path.find("/gradio_api/file=")
            if marker >= 0:
                path = parsed.path[marker:]
                return self.base + path + ("?" + parsed.query if parsed.query else "")
            return url
        path = filedata.get("path")
        if not path:
            raise ApiError(500, "upstream FileData has neither url nor path: %r" % (filedata,))
        return self.api + "/file=" + urllib.parse.quote(path)

    def download(self, filedata):
        url = self.file_url(filedata)
        if url.startswith("data:"):
            return base64.b64decode(url.split(",", 1)[1])
        with self._open(urllib.request.Request(url), self.read_timeout) as r:
            return r.read()


# --------------------------------------------------------------------------- adapter


class Adapter:
    def __init__(self, upstream, model_id="qwen-image-2.1", timeout=900.0, queue_timeout=1800.0):
        self.model_id = model_id
        self.client = GradioClient(upstream, timeout=timeout)
        self.queue_timeout = queue_timeout
        self.lock = threading.Lock()

    # ---- read-only endpoints

    def health(self):
        ok, err = self.client.ping()
        body = {"ok": ok, "model": self.model_id, "busy": self.lock.locked()}
        if not ok:
            body["error"] = err
        return (200 if ok else 503), body

    def model_obj(self):
        return {
            "id": self.model_id,
            "object": "model",
            "created": 0,
            "owned_by": "schneewolf",
            "schneewolf": dict(MODEL_INFO),
        }

    def models(self):
        return {"object": "list", "data": [self.model_obj()]}

    # ---- parameter handling

    def _common(self, params):
        prompt = params.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ApiError(400, "prompt is required")
        model = params.get("model")
        if model not in (None, "", self.model_id):
            raise ApiError(404, "model %r not found; this server serves %r" % (model, self.model_id))
        n = _as_int(params.get("n"), "n")
        n = 1 if n is None else n
        if n < 1:
            raise ApiError(400, "n must be >= 1")
        if n > MAX_N:
            raise ApiError(400, "n must be <= %d on this server" % MAX_N)
        rf = params.get("response_format") or "b64_json"
        if rf != "b64_json":
            raise ApiError(400, "response_format %r not supported; use 'b64_json'" % rf)
        of = params.get("output_format") or "png"
        if of == "jpg":
            of = "jpeg"
        if of not in OUTPUT_FORMATS:
            raise ApiError(400, "output_format must be one of %s" % ", ".join(OUTPUT_FORMATS))
        seed = _as_int(params.get("seed"), "seed")
        if seed is None or seed < 0:
            seed = -1
        steps = _as_int(params.get("steps"), "steps")
        if steps is not None:
            steps = max(STEPS_MIN, min(STEPS_MAX, steps))
        # negative_prompt / guidance / mask / quality / style etc: ignored (unsupported upstream).
        return {"prompt": prompt, "n": n, "output_format": of, "seed": seed, "steps": steps,
                "size": params.get("size")}

    # ---- generation

    def generations(self, params):
        if not isinstance(params, dict):
            raise ApiError(400, "request body must be a JSON object")
        p = self._common(params)
        ratio, long_side = map_size(p["size"])

        def build(seed):
            return [p["prompt"], ratio, long_side, p["steps"] or 30, seed]

        return self._run("generate", p, build)

    def edits(self, fields, files):
        p = self._common(fields)
        images = [f for f in files if re.fullmatch(r"image(\[\d*\])?", f[0])]
        if not images:
            raise ApiError(400, "at least one 'image' file is required")
        if len(images) > MAX_EDIT_IMAGES:
            raise ApiError(400, "at most %d images are supported" % MAX_EDIT_IMAGES)
        long_side = long_side_for(p["size"])

        uploaded = []  # upload once (inside the lock), reuse for every n

        def build(seed):
            if not uploaded:
                paths = self.client.upload(
                    [(fn or "image.png", ct or "application/octet-stream", data)
                     for _, fn, ct, data in images]
                )
                uploaded.extend(
                    {"path": pth, "orig_name": images[i][1], "meta": {"_type": "gradio.FileData"}}
                    for i, pth in enumerate(paths)
                )
            return [p["prompt"], list(uploaded), long_side, p["steps"] or 30, seed]

        return self._run("edit", p, build)

    def _run(self, fn, p, build):
        if not self.lock.acquire(timeout=self.queue_timeout):
            raise ApiError(503, "server busy; queue wait exceeded %ds" % self.queue_timeout)
        try:
            started = time.monotonic()
            images, infos = [], []
            for i in range(p["n"]):
                # A fixed seed with n>1 would give n identical images: use seed, seed+1, ...
                seed = p["seed"] if p["seed"] < 0 else p["seed"] + i
                t0 = time.monotonic()
                result = self.client.call(fn, build(seed))
                img = self.client.download(result[0])
                info = parse_info(result[1] if len(result) > 1 else None)
                info["elapsed_ms"] = int((time.monotonic() - t0) * 1000)
                if info["seed"] is None and seed >= 0:
                    info["seed"] = seed
                log.info("%s %d/%d: %s", fn, i + 1, p["n"], result[1] if len(result) > 1 else "")
                images.append(img)
                infos.append(info)
            elapsed_ms = int((time.monotonic() - started) * 1000)
        finally:
            self.lock.release()

        # WebP -> PNG/JPEG needs a codec the stdlib doesn't have; return what we got and say so.
        fmt = sniff_format(images[0]) or "webp"
        first = infos[0]
        steps_used = first["steps"] if first["steps"] is not None else (p["steps"] or 30)
        sw = {
            "model": self.model_id,
            "seed": first["seed"],
            "steps": steps_used,
            "size": first["size"],
            "elapsed_ms": elapsed_ms,
            "output_format": fmt,
        }
        if fmt != p["output_format"]:
            sw["output_format_requested"] = p["output_format"]
            sw["note"] = "upstream produces %s; this server cannot convert to %s" % (
                fmt, p["output_format"])
        if p["n"] > 1:
            sw["seeds"] = [i["seed"] for i in infos]
            sw["images"] = infos
        body = {
            "created": int(time.time()),
            "data": [{"b64_json": base64.b64encode(img).decode("ascii"), "revised_prompt": None}
                     for img in images],
            "output_format": fmt,
            "schneewolf": sw,
        }
        if first["size"]:
            body["size"] = first["size"]
        return body


# --------------------------------------------------------------------------- HTTP layer


class Handler(BaseHTTPRequestHandler):
    server_version = "qwen-image-openai/" + __version__
    protocol_version = "HTTP/1.1"

    @property
    def adapter(self):
        return self.server.adapter

    def log_message(self, fmt, *args):
        log.info("%s %s", self.address_string(), fmt % args)

    def _send(self, status, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _guard(self, fn):
        try:
            status, obj = fn()
            self._send(status, obj)
        except ApiError as e:
            if e.status >= 500:
                log.warning("%s %s -> %d: %s", self.command, self.path, e.status, e.message)
            self._send(e.status, error_body(e.message, e.err_type))
        except Exception as e:  # noqa: BLE001
            log.exception("unhandled error")
            self._send(500, error_body("internal error: %s" % e, "server_error"))

    def _read_body(self):
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise ApiError(400, "invalid Content-Length")
        if length > MAX_BODY_BYTES:
            raise ApiError(413, "request body too large")
        return self.rfile.read(length) if length > 0 else b""

    def _route_path(self):
        return urllib.parse.urlsplit(self.path).path.rstrip("/") or "/"

    def do_GET(self):
        path = self._route_path()

        def handle():
            if path == "/health":
                return self.adapter.health()
            if path == "/v1/models":
                return 200, self.adapter.models()
            if path.startswith("/v1/models/"):
                mid = urllib.parse.unquote(path[len("/v1/models/"):])
                if mid == self.adapter.model_id:
                    return 200, self.adapter.model_obj()
                raise ApiError(404, "model %r not found" % mid)
            raise ApiError(404, "no route for GET %s" % path)

        self._guard(handle)

    do_HEAD = do_GET

    def do_POST(self):
        path = self._route_path()

        def handle():
            body = self._read_body()
            ctype = self.headers.get("Content-Type", "")
            if path == "/v1/images/generations":
                try:
                    params = json.loads(body or b"null")
                except ValueError:
                    raise ApiError(400, "request body is not valid JSON")
                return 200, self.adapter.generations(params)
            if path == "/v1/images/edits":
                if not ctype.lower().startswith("multipart/form-data"):
                    raise ApiError(400, "edits requires multipart/form-data")
                fields, files = parse_multipart(ctype, body)
                return 200, self.adapter.edits(fields, files)
            raise ApiError(404, "no route for POST %s" % path)

        self._guard(handle)


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, addr, adapter):
        super().__init__(addr, Handler)
        self.adapter = adapter


# --------------------------------------------------------------------------- main


def main(argv=None):
    env = os.environ.get
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--upstream", default=env("QWEN_UPSTREAM", "http://127.0.0.1:19181"),
                    help="Gradio app base URL (env QWEN_UPSTREAM)")
    ap.add_argument("--host", default=env("QWEN_HOST", "0.0.0.0"), help="bind address (env QWEN_HOST)")
    ap.add_argument("--port", type=int, default=int(env("QWEN_PORT", "19182")),
                    help="bind port (env QWEN_PORT)")
    ap.add_argument("--model-id", default=env("QWEN_MODEL_ID", "qwen-image-2.1"),
                    help="model id to advertise (env QWEN_MODEL_ID)")
    ap.add_argument("--timeout", type=float, default=float(env("QWEN_TIMEOUT", "900")),
                    help="max seconds per upstream job (env QWEN_TIMEOUT)")
    ap.add_argument("--queue-timeout", type=float, default=float(env("QWEN_QUEUE_TIMEOUT", "1800")),
                    help="max seconds a request waits for the upstream lock before 503")
    ap.add_argument("--log-level", default=env("QWEN_LOG_LEVEL", "INFO"))
    args = ap.parse_args(argv)

    logging.basicConfig(level=args.log_level.upper(), stream=sys.stderr,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    adapter = Adapter(args.upstream, model_id=args.model_id, timeout=args.timeout,
                      queue_timeout=args.queue_timeout)
    srv = Server((args.host, args.port), adapter)
    log.info("serving %s on http://%s:%d -> upstream %s", args.model_id, args.host, args.port,
             args.upstream)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
