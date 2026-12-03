#!/usr/bin/env python3
"""OpenAI-compatible and sd.cpp-native image APIs in front of a Gradio Qwen-Image app.

Standard library only; Python 3.10+.

Endpoints (OpenAI Images API, Schneewolf image API v1 -- synchronous):
  GET  /health                  -> 200 {"ok": true} if the Gradio upstream answers, else 503
  GET  /v1/models               -> the single configured model (+ `schneewolf` block)
  POST /v1/images/generations   -> JSON body, calls Gradio /generate
  POST /v1/images/edits         -> multipart body, uploads images, calls Gradio /edit

Endpoints (stable-diffusion.cpp native "sdcpp API" -- asynchronous jobs, for Firn):
  GET  /sdcpp/v1/capabilities          -> what this model takes (ref_images yes, init/mask no)
  POST /sdcpp/v1/img_gen               -> 202 {"id": ..., "status": "queued", "poll_url": ...}
  GET  /sdcpp/v1/jobs/{id}             -> job status; result.images[0].b64_json when completed
  POST /sdcpp/v1/jobs/{id}/cancel      -> cancels a queued job; 409 once it is generating

Both APIs share one upstream lock, so only one Gradio job ever runs at a time.

Upstream calling convention (Gradio 6, api prefix /gradio_api):
  POST {base}/gradio_api/call/{fn}  {"data": [...]}   -> {"event_id": "..."}
  GET  {base}/gradio_api/call/{fn}/{event_id}          -> SSE; "event: complete" carries
       data: [FileData, "seed 42 · 1024x1024 · 30 steps · 57s total ..."]
  POST {base}/gradio_api/upload  multipart "files"     -> ["/tmp/gradio/.../x.png", ...]
"""

import argparse
import base64
import binascii
import collections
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

__version__ = "1.1.0"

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
STEPS_DEFAULT = 30
# Firn sends the whole layer being edited (plus any reference layers) as base64 PNG.
MAX_BODY_BYTES = 128 * 1024 * 1024
OUTPUT_FORMATS = ("png", "webp", "jpeg")

# sd.cpp native API job queue.
NATIVE_MAX_QUEUE = 16  # pending (queued + generating) jobs before 429
NATIVE_JOB_TTL = 600.0  # seconds a finished job stays pollable (sd.cpp uses 600 too)
NATIVE_KEEP_FINISHED = 32  # and at most this many finished jobs are kept
NATIVE_EXPIRED_MEMORY = 3600.0  # evicted ids answer 410 instead of 404 for this long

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
    def __init__(self, upstream, model_id="qwen-image-2.1", timeout=900.0, queue_timeout=1800.0,
                 model_name="Qwen-Image 2.1", max_queue=NATIVE_MAX_QUEUE, job_ttl=NATIVE_JOB_TTL,
                 keep_finished=NATIVE_KEEP_FINISHED):
        self.model_id = model_id
        self.model_name = model_name
        self.client = GradioClient(upstream, timeout=timeout)
        self.queue_timeout = queue_timeout
        # The one upstream lock: OpenAI requests and native jobs both run under it.
        self.lock = threading.Lock()
        # sd.cpp native job store (guarded by jobs_cv).
        self.max_queue = max_queue
        self.job_ttl = job_ttl
        self.keep_finished = keep_finished
        self.jobs_cv = threading.Condition()
        self.jobs = collections.OrderedDict()  # id -> NativeJob, in submission order
        self.queue = collections.deque()  # ids of queued jobs, FIFO
        self.expired = collections.OrderedDict()  # evicted id -> forget-at (monotonic)
        self._next_job = 0
        self._worker = None

    # ---- read-only endpoints

    def health(self):
        ok, err = self.client.ping()
        with self.jobs_cv:
            pending = sum(1 for j in self.jobs.values() if j.status in ("queued", "generating"))
        body = {"ok": ok, "model": self.model_id, "busy": self.lock.locked(), "native_jobs_pending": pending}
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

    # ---- sd.cpp native API: capabilities

    def native_capabilities(self):
        """Shaped like a real sd-server's /sdcpp/v1/capabilities, answering honestly for Qwen.

        Firn (app/src/GenerateBackend.cpp) reads: model.name, samplers, schedulers, loras,
        upscalers[].image_upscale|model + top-level `upscale`, features_by_mode.img_gen
        (init_image, mask_image, ref_images, lora), limits.*, and defaults_by_mode.img_gen
        (width, height, sample_params.sample_steps/.guidance.txt_cfg/.sample_method/.scheduler).
        """
        flags = {
            "init_image": False,  # Qwen edit is an instruction model: the picture goes in ref_images
            "mask_image": False,
            "control_image": False,
            "ip_adapter_image": False,
            "ref_images": True,
            "lora": False,
            "vae_tiling": False,
            "hires": False,
            "cache": False,
            "cancel_queued": True,
            "cancel_generating": False,  # a Gradio job can't be interrupted from here
        }
        # Only the supported flags are listed. Firn's parser treats a *present* key as
        # supported whatever its value (`as_bool(false) || find(name) != nullptr`), so
        # `"mask_image": false` would read as "takes a mask". An absent key reads as false
        # both in Firn and in any client that defaults missing flags to false.
        features = {k: True for k, v in flags.items() if v}
        unsupported = sorted(k for k, v in flags.items() if not v)
        defaults = {
            "prompt": "",
            "negative_prompt": "",
            "width": LONG_SIDE_DEFAULT,
            "height": LONG_SIDE_DEFAULT,
            "seed": -1,
            "batch_count": 1,
            # "default" is what sd-server reports when the backend picks; there is no choice here.
            "sample_params": {"sample_method": "default", "scheduler": "default",
                              "sample_steps": STEPS_DEFAULT},
            "output_format": "webp",
        }
        return {
            "model": {"name": self.model_name, "stem": self.model_id, "path": ""},
            "current_mode": "img_gen",
            "supported_modes": ["img_gen"],
            "defaults": defaults,
            "defaults_by_mode": {"img_gen": defaults},
            "output_formats": ["webp"],
            "output_formats_by_mode": {"img_gen": ["webp"]},
            "features": features,
            "features_by_mode": {"img_gen": features},
            "unsupported_features_by_mode": {"img_gen": unsupported},  # extension, for humans
            # Empty lists: the upstream exposes no sampler/scheduler/LoRA/upscaler choice.
            "samplers": [],
            "schedulers": [],
            "loras": [],
            "upscalers": [],
            "limits": {
                # The Gradio long_side slider range; per-side limits are the closest fit.
                "min_width": LONG_SIDE_MIN,
                "max_width": LONG_SIDE_MAX,
                "min_height": LONG_SIDE_MIN,
                "max_height": LONG_SIDE_MAX,
                "max_batch_count": 1,
                "max_queue_size": self.max_queue,
            },
        }

    # ---- sd.cpp native API: jobs

    def native_submit(self, body):
        """Validate an img_gen body and queue it. Returns the 202 submission object."""
        spec = parse_native_request(body)
        with self.jobs_cv:
            self._purge()
            pending = sum(1 for j in self.jobs.values() if j.status in ("queued", "generating"))
            if pending >= self.max_queue:
                raise ApiError(429, "job queue is full")
            self._next_job += 1
            jid = "job_%x_%08x" % (int(time.time()), self._next_job)
            job = NativeJob(jid, spec)
            self.jobs[jid] = job
            self.queue.append(jid)
            self._ensure_worker()
            self.jobs_cv.notify_all()
            return {"id": jid, "kind": "img_gen", "status": job.status, "created": job.created,
                    "poll_url": "/sdcpp/v1/jobs/" + jid}

    def native_job(self, jid):
        with self.jobs_cv:
            self._purge()
            return self._job_json(self._lookup(jid))

    def native_cancel(self, jid):
        with self.jobs_cv:
            self._purge()
            job = self._lookup(jid)
            if job.status == "queued":
                try:
                    self.queue.remove(jid)
                except ValueError:
                    raise ApiError(409, "job queue state changed before cancellation")
                job.finish("cancelled", error={"code": "cancelled", "message": "job cancelled by client"})
                self.jobs_cv.notify_all()
            elif job.status == "generating":
                raise ApiError(409, "job is currently generating and cannot be interrupted yet")
            return self._job_json(job)

    def _lookup(self, jid):
        job = self.jobs.get(jid)
        if job is None:
            if jid in self.expired:
                raise ApiError(410, "job expired")
            raise ApiError(404, "job not found")
        return job

    def _purge(self):
        """Evict finished jobs past their TTL, and all but the newest `keep_finished`."""
        now = time.monotonic()
        for jid, forget_at in list(self.expired.items()):
            if forget_at > now:
                break  # ordered by insertion, so by forget_at
            del self.expired[jid]
        finished = [j for j in self.jobs.values() if j.finished_mono is not None]
        finished.sort(key=lambda j: j.finished_mono)
        excess = len(finished) - self.keep_finished
        for i, job in enumerate(finished):
            if i < excess or now - job.finished_mono >= self.job_ttl:
                del self.jobs[job.id]
                self.expired[job.id] = now + NATIVE_EXPIRED_MEMORY
        while len(self.expired) > 4096:
            self.expired.popitem(last=False)

    def _job_json(self, job):
        out = {
            "id": job.id,
            "kind": "img_gen",
            "status": job.status,
            "created": job.created,
            "started": job.started,
            "completed": job.completed,
            "queue_position": 0,
            "progress": job.progress(),
            "result": job.result if job.status == "completed" else None,
            "error": job.error if job.status in ("failed", "cancelled") else None,
        }
        if job.status == "queued":
            out["queue_position"] = list(self.queue).index(job.id) + 1 if job.id in self.queue else 1
        return out

    def _ensure_worker(self):
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(target=self._work, name="sdcpp-jobs", daemon=True)
            self._worker.start()

    def _work(self):
        """Runs native jobs one at a time, FIFO, under the shared upstream lock."""
        while True:
            with self.jobs_cv:
                while not self.queue:
                    self.jobs_cv.wait()
                jid = self.queue[0]
            # Wait for the upstream (an OpenAI request may hold it). The job stays at the head
            # of the queue meanwhile, so it can still be cancelled.
            self.lock.acquire()
            try:
                with self.jobs_cv:
                    if not self.queue or self.queue[0] != jid:
                        continue  # cancelled while we waited for the lock
                    self.queue.popleft()
                    job = self.jobs[jid]
                    job.start()
                try:
                    result = self._native_execute(job.spec)
                except ApiError as e:
                    log.warning("native job %s failed: %s", jid, e.message)
                    outcome = ("failed", None, {"code": "generation_failed", "message": e.message})
                except Exception as e:  # noqa: BLE001 -- a worker must never die
                    log.exception("native job %s crashed", jid)
                    outcome = ("failed", None, {"code": "generation_failed",
                                                "message": "internal error: %s" % e})
                else:
                    outcome = ("completed", result, None)
                with self.jobs_cv:
                    job.finish(outcome[0], result=outcome[1], error=outcome[2])
                    self.jobs_cv.notify_all()
            finally:
                self.lock.release()

    def _native_execute(self, spec):
        """Run one native job upstream. Caller holds self.lock."""
        t0 = time.monotonic()
        seed, steps = spec["seed"], spec["steps"]
        if spec["refs"]:
            fn = "edit"
            paths = self.client.upload(
                [("ref_%d.%s" % (i, sniff_format(data) or "png"),
                  "image/%s" % (sniff_format(data) or "png"), data)
                 for i, data in enumerate(spec["refs"])]
            )
            files = [{"path": pth, "orig_name": "ref_%d" % i, "meta": {"_type": "gradio.FileData"}}
                     for i, pth in enumerate(paths)]
            args = [spec["prompt"], files, spec["long_side"], steps, seed]
        else:
            fn = "generate"
            args = [spec["prompt"], spec["ratio"], spec["long_side"], steps, seed]
        result = self.client.call(fn, args)
        img = self.client.download(result[0])
        info_str = result[1] if len(result) > 1 else None
        info = parse_info(info_str)
        log.info("native %s: %s", fn, info_str or "")
        fmt = sniff_format(img) or "webp"
        out = {
            "output_format": fmt,
            "images": [{"index": 0, "b64_json": base64.b64encode(img).decode("ascii")}],
            # Extra (not in sd-server's result): what the upstream actually did.
            "model": self.model_id,
            "mode": fn,
            "seed": info["seed"] if info["seed"] is not None else (seed if seed >= 0 else None),
            "steps": info["steps"] if info["steps"] is not None else steps,
            "elapsed_ms": int((time.monotonic() - t0) * 1000),
        }
        if info["size"]:
            w, h = info["size"].split("x")
            out["size"], out["width"], out["height"] = info["size"], int(w), int(h)
        if spec["output_format"] and spec["output_format"] != fmt:
            out["output_format_requested"] = spec["output_format"]
            out["note"] = "upstream produces %s; this server cannot convert to %s" % (
                fmt, spec["output_format"])
        return out


# --------------------------------------------------------------------------- sd.cpp native jobs


class NativeJob:
    """One sd.cpp-style async job. Mutated only under Adapter.jobs_cv."""

    def __init__(self, jid, spec):
        self.id = jid
        self.spec = spec
        self.status = "queued"
        self.created = int(time.time())
        self.started = None
        self.completed = None
        self.started_mono = None
        self.finished_mono = None
        self.result = None
        self.error = None
        # No real progress comes back from Gradio, so "generating" progress is a time-based
        # estimate: ~seconds_per_image at 1024 px / 30 steps, scaling with pixels and steps.
        scale = (spec["long_side"] / 1024.0) ** 2 * (spec["steps"] / float(STEPS_DEFAULT))
        self.expected_seconds = max(5.0, MODEL_INFO["seconds_per_image"] * scale)

    def start(self):
        self.status = "generating"
        self.started = int(time.time())
        self.started_mono = time.monotonic()

    def finish(self, status, result=None, error=None):
        self.status = status
        self.result = result
        self.error = error
        self.completed = int(time.time())
        self.finished_mono = time.monotonic()
        self.spec = dict(self.spec, refs=[])  # don't hold megabytes of reference images

    def progress(self):
        if self.status == "completed":
            return 1.0
        if self.status == "generating":
            elapsed = time.monotonic() - self.started_mono
            return round(min(0.95, elapsed / self.expected_seconds), 3)
        return 0.0


_DATA_URL = re.compile(r"data:[^,]*?(;base64)?,", re.I)


def decode_image_field(value, name):
    """sd.cpp image field: raw base64 or a data URL -> bytes."""
    if not isinstance(value, str) or not value.strip():
        raise ApiError(400, "%s must be a non-empty base64 string or data URL" % name)
    s = value.strip()
    m = _DATA_URL.match(s)
    if m:
        if not m.group(1):
            raise ApiError(400, "%s: only base64 data URLs are supported" % name)
        s = s[m.end():]
    s = re.sub(r"\s+", "", s)
    s += "=" * (-len(s) % 4)
    try:
        # Standard or URL-safe alphabet; anything else is refused rather than skipped.
        data = base64.b64decode(s.replace("-", "+").replace("_", "/"), validate=True)
    except (binascii.Error, ValueError):
        raise ApiError(400, "%s is not valid base64" % name)
    if not data:
        raise ApiError(400, "%s is empty" % name)
    return data


def _present(v):
    return v is not None and v != "" and v != [] and v != {}


def parse_native_request(body):
    """Validate an sd.cpp img_gen body. Unknown and inapplicable-but-harmless fields are ignored."""
    if not isinstance(body, dict):
        raise ApiError(400, "body must be an object")
    prompt = body.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ApiError(400, "prompt is required")

    for field in ("init_image", "mask_image"):
        if _present(body.get(field)):
            raise ApiError(
                400, "%s is not supported: Qwen-Image edits by instruction and takes the picture "
                     "being edited as the first entry of ref_images (no init image, no mask)" % field)
    for field in ("control_image", "ip_adapter_image"):
        if _present(body.get(field)):
            raise ApiError(400, "%s is not supported by this model" % field)
    if _present(body.get("lora")):
        raise ApiError(400, "lora is not supported by this model")
    hires = body.get("hires")
    if isinstance(hires, dict) and hires.get("enabled"):
        raise ApiError(400, "hires is not supported by this model")
    bc = _as_int(body.get("batch_count"), "batch_count")
    if bc is not None and bc != 1:
        raise ApiError(400, "batch_count must be 1 on this server")

    refs = body.get("ref_images")
    if refs is None:
        refs = []
    if not isinstance(refs, list):
        raise ApiError(400, "ref_images must be an array")
    if len(refs) > MAX_EDIT_IMAGES:
        raise ApiError(400, "at most %d ref_images are supported" % MAX_EDIT_IMAGES)
    refs = [decode_image_field(r, "ref_images[%d]" % i) for i, r in enumerate(refs)]

    width = _as_int(body.get("width"), "width")
    height = _as_int(body.get("height"), "height")
    if (width is not None and width <= 0) or (height is not None and height <= 0):
        raise ApiError(400, "width and height must be positive")
    if width is None and height is None:
        size = None
    else:
        w = width if width is not None else height
        h = height if height is not None else width
        size = "%dx%d" % (w, h)
    ratio, long_side = map_size(size)

    seed = _as_int(body.get("seed"), "seed")
    if seed is None or seed < 0:
        seed = -1
    sp = body.get("sample_params")
    if sp is not None and not isinstance(sp, dict):
        raise ApiError(400, "sample_params must be an object")
    steps = _as_int((sp or {}).get("sample_steps"), "sample_params.sample_steps")
    steps = STEPS_DEFAULT if steps is None or steps <= 0 else max(STEPS_MIN, min(STEPS_MAX, steps))

    of = body.get("output_format")
    if of is not None and not isinstance(of, str):
        raise ApiError(400, "output_format must be a string")
    of = (of or "").lower() or None
    if of == "jpg":
        of = "jpeg"
    return {"prompt": prompt, "refs": refs, "ratio": ratio, "long_side": long_side,
            "seed": seed, "steps": steps, "output_format": of}


# --------------------------------------------------------------------------- HTTP layer


class Handler(BaseHTTPRequestHandler):
    server_version = "qwen-image-openai/" + __version__
    protocol_version = "HTTP/1.1"

    @property
    def adapter(self):
        return self.server.adapter

    def log_message(self, fmt, *args):
        # Firn polls a job every half second; those GETs would bury everything else at INFO.
        polling = getattr(self, "command", None) == "GET" and str(getattr(self, "path", "")).startswith("/sdcpp/v1/jobs/")
        (log.debug if polling else log.info)("%s %s", self.address_string(), fmt % args)

    def _send(self, status, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _guard(self, fn, native=False):
        """native=True: errors in sd-server's shape, {"error": "message"}; else OpenAI's."""
        try:
            status, obj = fn()
            self._send(status, obj)
        except ApiError as e:
            if e.status >= 500:
                log.warning("%s %s -> %d: %s", self.command, self.path, e.status, e.message)
            self._send(e.status, {"error": e.message} if native else error_body(e.message, e.err_type))
        except Exception as e:  # noqa: BLE001
            log.exception("unhandled error")
            msg = "internal error: %s" % e
            self._send(500, {"error": msg} if native else error_body(msg, "server_error"))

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

    _JOB = re.compile(r"/sdcpp/v1/jobs/([A-Za-z0-9_\-]+)")
    _CANCEL = re.compile(r"/sdcpp/v1/jobs/([A-Za-z0-9_\-]+)/cancel")

    def do_GET(self):
        path = self._route_path()
        if path.startswith("/sdcpp/"):
            def native():
                if path == "/sdcpp/v1/capabilities":
                    return 200, self.adapter.native_capabilities()
                m = self._JOB.fullmatch(path)
                if m:
                    return 200, self.adapter.native_job(m.group(1))
                raise ApiError(404, "no route for GET %s" % path)

            return self._guard(native, native=True)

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
        if path.startswith("/sdcpp/"):
            def native():
                body = self._read_body()
                if path == "/sdcpp/v1/img_gen":
                    if not body.strip():
                        raise ApiError(400, "empty body")
                    try:
                        params = json.loads(body)
                    except ValueError:
                        raise ApiError(400, "invalid json")
                    return 202, self.adapter.native_submit(params)
                m = self._CANCEL.fullmatch(path)
                if m:
                    return 200, self.adapter.native_cancel(m.group(1))
                raise ApiError(404, "no route for POST %s" % path)

            return self._guard(native, native=True)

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
    ap.add_argument("--model-name", default=env("QWEN_MODEL_NAME", "Qwen-Image 2.1"),
                    help="display name in /sdcpp/v1/capabilities (env QWEN_MODEL_NAME)")
    ap.add_argument("--max-queue", type=int, default=int(env("QWEN_MAX_QUEUE", str(NATIVE_MAX_QUEUE))),
                    help="max pending sd.cpp native jobs before 429 (env QWEN_MAX_QUEUE)")
    ap.add_argument("--log-level", default=env("QWEN_LOG_LEVEL", "INFO"))
    args = ap.parse_args(argv)

    logging.basicConfig(level=args.log_level.upper(), stream=sys.stderr,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    adapter = Adapter(args.upstream, model_id=args.model_id, timeout=args.timeout,
                      queue_timeout=args.queue_timeout, model_name=args.model_name,
                      max_queue=args.max_queue)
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
