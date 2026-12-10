"""In-process Qwen-Image-2.1 engine for qwen_image_openai's `--engine local` mode.

This is the loading and generation code of the Gradio test-bench app this adapter used to front,
ported without Gradio. Keep it in step with that app: the device split, the quantization choices and
the decode/encode tricks below were tuned on real cards and are not re-derived here.

    transformer   on QWEN_DIT_DEVICE (default cuda), int8 / fp8 via optimum-quanto, or bf16
    text encoder  on QWEN_TE_DEVICE  (default cpu, float32), or on a GPU in bf16 or
                  int8 (QWEN_TE_WEIGHTS=int8; the vision tower stays bf16)
    VAE           next to the transformer; tiled unless QWEN_VAE_TILING=0

Two common layouts:
  * one card with the text encoder on the CPU: the defaults.
  * one 24 GB card, nothing on the CPU: QWEN_TE_DEVICE=cuda QWEN_TE_WEIGHTS=int8 --weights int8
    (both halves 8-bit on the same card, ~17 GB; the text encoder steps out to system RAM while the
    VAE decodes).

Only qwen_image_openai imports this, and only in local mode: the adapter itself stays stdlib-only.
Needs torch, diffusers (with QwenImage21Pipeline), transformers, accelerate, Pillow, safetensors,
and optimum-quanto for any quantized weights.
"""

import gc
import io
import json
import logging
import os
import re
import threading
import time
import types
import uuid

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch  # noqa: E402  (the allocator config must be set first)
from PIL import Image, ImageOps  # noqa: E402

log = logging.getLogger("qwen_engine")

# Aspect ratios from the model card, scaled to the chosen long-side resolution.
RATIOS = {
    "1:1": (1, 1),
    "4:3": (4, 3),
    "3:4": (3, 4),
    "3:2": (3, 2),
    "2:3": (2, 3),
    "16:9": (16, 9),
    "9:16": (9, 16),
}
WEIGHTS = ("int8", "fp8", "bf16")


class EngineError(Exception):
    """A generation or load failure, with a message fit to show a user."""

    code = "generation_failed"


class EngineOOM(EngineError):
    code = "out_of_memory"


def describe(exc):
    """'TypeName: message' for any exception, never empty and never None."""
    msg = str(exc).strip()
    name = type(exc).__name__
    return "%s: %s" % (name, msg) if msg else name


def is_oom(exc):
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    # cuBLAS / cuDNN allocation failures come through as plain RuntimeErrors.
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


class EngineConfig:
    """The app's module-level settings, as an object. Read from the same environment variables."""

    def __init__(self, model_dir=None, dit_device="cuda", te_device="cpu", te_weights="bf16",
                 weights="int8", vae_tiling=True, cpu_threads=None):
        if weights not in WEIGHTS:
            raise ValueError("weights must be one of %s, not %r" % (", ".join(WEIGHTS), weights))
        self.model_dir = os.path.expanduser(model_dir or "~/models/Qwen-Image-2.1")
        self.dit_device = dit_device
        self.te_device = te_device
        self.te_weights = te_weights  # "int8" only on a GPU
        self.weights = weights
        self.vae_tiling = vae_tiling
        self.cpu_threads = cpu_threads or os.cpu_count() or 16

    @classmethod
    def from_env(cls, weights="int8", env=None):
        env = os.environ if env is None else env
        return cls(
            model_dir=env.get("QWEN_IMAGE_DIR"),
            dit_device=env.get("QWEN_DIT_DEVICE", "cuda"),
            te_device=env.get("QWEN_TE_DEVICE", "cpu"),
            te_weights=env.get("QWEN_TE_WEIGHTS", "bf16"),
            weights=weights,
            vae_tiling=env.get("QWEN_VAE_TILING", "1") != "0",
            cpu_threads=int(env["QWEN_CPU_THREADS"]) if env.get("QWEN_CPU_THREADS") else None,
        )

    @property
    def gpu(self):
        return torch.device(self.dit_device)

    @property
    def te(self):
        return torch.device(self.te_device)

    @property
    def te_dtype(self):
        return torch.float32 if self.te.type == "cpu" else torch.bfloat16

    def describe(self):
        te = self.te_weights if self.te_weights == "int8" and self.te.type != "cpu" else self.te_dtype
        return "transformer %s on %s, text encoder on %s (%s)" % (self.weights, self.gpu, self.te, te)


def _gib_on(device):
    return torch.cuda.memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0


def load(cfg, pipeline_cls=None):
    """The app's load(), with its module globals taken from cfg. Returns the ready pipeline."""
    if pipeline_cls is None:
        from diffusers import QwenImage21Pipeline as pipeline_cls
    GPU, CPU, TE_DTYPE, TE_WEIGHTS, weights = cfg.gpu, cfg.te, cfg.te_dtype, cfg.te_weights, cfg.weights

    t0 = time.time()
    pipe = pipeline_cls.from_pretrained(cfg.model_dir, torch_dtype=torch.bfloat16)
    # Text encoder: CPU in float32 (no fast bf16 there), or a GPU in bf16 or 8-bit.
    if TE_WEIGHTS == "int8" and CPU.type != "cpu":
        from optimum.quanto import freeze, qint8, quantize

        # The vision tower stays bf16 (+0.5 GB): quantizing it too drops the prompt embeddings to cosine
        # 0.93 against bf16 (some image tokens near 0); without it they stay at 0.99.
        quantize(pipe.text_encoder, weights=qint8, exclude=["*visual*"])
        freeze(pipe.text_encoder)
        pipe.text_encoder.to(CPU)
        torch.cuda.empty_cache()
    else:
        pipe.text_encoder.to(CPU, dtype=TE_DTYPE)
    # Transformer: 8-bit weights, then onto the GPU.
    if weights != "bf16":
        from optimum.quanto import freeze, qfloat8, qint8, quantize

        quantize(pipe.transformer, weights=qfloat8 if weights == "fp8" else qint8)
        freeze(pipe.transformer)
    pipe.transformer.to(GPU)
    pipe.vae.to(GPU)
    # Decode in tiles only where memory is short: the full-frame decode needs ~1 GB more, and tiles
    # leave faint vertical seams. QWEN_VAE_TILING=0 decodes in one piece.
    for fn in ("enable_tiling", "enable_slicing") if cfg.vae_tiling else ():
        try:
            getattr(pipe.vae, fn)()
        except Exception as e:  # not every VAE class has both
            log.info("vae.%s: %s", fn, e)

    # Text encoder on the transformer's own card: it is idle by the time the VAE decodes, and the full-frame
    # decode (~5 GB at 1024²) does not fit next to it. Step it out to system RAM for the decode only.
    if CPU == GPU:
        decode = pipe.vae.decode

        def decode_with_room(*args, **kwargs):
            pipe.text_encoder.to("cpu")
            torch.cuda.empty_cache()
            try:
                return decode(*args, **kwargs)
            finally:
                pipe.text_encoder.to(CPU)

        pipe.vae.decode = decode_with_room

    # The pipeline runs on the GPU; only the prompt encoding happens on the text encoder's device.
    type(pipe)._execution_device = property(lambda self: GPU)
    original = pipe._get_qwen_prompt_embeds

    def encode_on_cpu(self, prompt=None, image=None, device=None):
        t = time.time()
        with torch.inference_mode():
            embeds, mask, pad = original(prompt, image, CPU)
        self._last_encode_s = time.time() - t
        return embeds.to(GPU, torch.bfloat16), mask.to(GPU), pad.to(GPU)

    pipe._get_qwen_prompt_embeds = types.MethodType(encode_on_cpu, pipe)
    torch.set_num_threads(int(cfg.cpu_threads))
    log.info("loaded in %.0fs; %s; %.1f GiB on %s", time.time() - t0, cfg.describe(), _gib_on(GPU), GPU)
    return pipe


def size_for(ratio, long_side):
    a, b = RATIOS[ratio]
    w, h = (long_side, round(long_side * b / a)) if a >= b else (round(long_side * a / b), long_side)
    return w // 32 * 32, h // 32 * 32


def pick_seed(seed):
    return int(seed) if seed is not None and int(seed) >= 0 else int(time.time()) % 2**31


def run(pipe, cfg, prompt, images, ratio, long_side, steps, seed, on_step=None):
    """The app's run(), minus saving to disk. Returns (PIL image, info dict).

    images: a list of PIL images for an edit (output_resolution = long_side, aspect from the
    pictures), or None to generate at `ratio` x `long_side`. on_step(done, total) is called after
    every denoising step.
    """
    GPU = cfg.gpu
    seed = pick_seed(seed)
    g = torch.Generator(device=GPU).manual_seed(seed)
    kwargs = dict(prompt=prompt, num_inference_steps=int(steps), generator=g)
    if images:
        kwargs["image"] = images
        kwargs["output_resolution"] = int(long_side)
    else:
        w, h = size_for(ratio, int(long_side))
        kwargs.update(width=w, height=h)
    if on_step is not None:
        total = int(steps)

        def step_end(_pipe, i, _t, callback_kwargs):
            on_step(i + 1, total)
            return callback_kwargs

        kwargs["callback_on_step_end"] = step_end
    if GPU.type == "cuda":
        torch.cuda.reset_peak_memory_stats(GPU)
    t0 = time.time()
    with torch.inference_mode():
        img = pipe(**kwargs).images[0]
    total_s = time.time() - t0
    enc = getattr(pipe, "_last_encode_s", 0.0)
    peak = torch.cuda.max_memory_allocated(GPU) / 2**30 if GPU.type == "cuda" else 0.0
    info = {"seed": seed, "width": img.width, "height": img.height, "steps": int(steps),
            "seconds": round(total_s, 2), "encode_seconds": round(enc, 2),
            "gpu_peak_gib": round(peak, 1)}
    info["text"] = ("seed %d · %dx%d · %d steps · %.0fs total (text encoder %.1fs) · GPU peak %.1f GiB"
                    % (seed, img.width, img.height, int(steps), total_s, enc, peak))
    return img, info


# --------------------------------------------------------------------------- engine


class Engine:
    """Owns the pipeline. Loads it on a background thread; generate() is called by one worker."""

    def __init__(self, cfg, pipeline_cls=None):
        self.cfg = cfg
        self.pipeline_cls = pipeline_cls
        self.pipe = None
        self.load_error = None
        self.load_seconds = None
        self._done = threading.Event()
        self._thread = None

    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._load, name="qwen-load", daemon=True)
            self._thread.start()
        return self

    def _load(self):
        t0 = time.time()
        try:
            self.pipe = load(self.cfg, self.pipeline_cls)
            self.load_seconds = round(time.time() - t0, 1)
            log.info("engine ready: model loaded from %s", self.cfg.model_dir)
        except BaseException as e:  # noqa: BLE001 -- report it on /health and to every job
            self.load_error = describe(e)
            log.exception("model failed to load")
            if is_oom(e):
                gc.collect()
                torch.cuda.empty_cache()
        finally:
            self._done.set()

    @property
    def loaded(self):
        return self.pipe is not None

    @property
    def loading(self):
        return self._thread is not None and not self._done.is_set()

    def wait_ready(self, timeout=None):
        if not self._done.wait(timeout):
            raise EngineError("model is still loading")
        if self.pipe is None:
            raise EngineError("model failed to load: %s" % (self.load_error or "unknown error"))

    def status(self):
        st = {"model_loaded": self.loaded, "loading": self.loading, "load_error": self.load_error,
              "load_seconds": self.load_seconds, "model_dir_name": os.path.basename(self.cfg.model_dir),
              "devices": self.cfg.describe()}
        gpu = self.cfg.gpu
        if self.loaded and gpu.type == "cuda":
            st["gpu_allocated_gib"] = round(_gib_on(gpu), 1)
        return st

    def generate(self, prompt, images, ratio, long_side, steps, seed, on_step=None):
        """One picture. Raises EngineError (EngineOOM on CUDA out-of-memory) with a usable message."""
        self.wait_ready()
        oom = None
        try:
            return run(self.pipe, self.cfg, prompt, images, ratio, long_side, steps, seed, on_step)
        except Exception as e:  # noqa: BLE001
            if not is_oom(e):
                log.exception("generation failed")
                raise EngineError(describe(e)) from e
            oom = describe(e)
        # Out of the except block, so the traceback (and the tensors its frames hold) is gone.
        gc.collect()
        torch.cuda.empty_cache()
        what = ("%d input image(s) at %d px" % (len(images), long_side) if images
                else "%s at %d px" % (ratio, long_side))
        log.warning("CUDA out of memory (%s); cache freed: %s", what, oom)
        raise EngineOOM("CUDA out of memory generating %s; the CUDA cache was freed, so a smaller "
                        "size or fewer input images should work. (%s)" % (what, oom))


# --------------------------------------------------------------------------- image helpers


def open_images(blobs):
    """Raw bytes -> PIL images, EXIF rotation applied. Raises ValueError naming the bad one."""
    out = []
    for i, data in enumerate(blobs):
        try:
            img = Image.open(io.BytesIO(data))
            img.load()
        except Exception as e:  # noqa: BLE001
            raise ValueError("image %d is not a readable picture (%s)" % (i, describe(e)))
        out.append(ImageOps.exif_transpose(img))
    return out


def encode_image(img, fmt):
    """PIL image -> bytes in png / webp / jpeg."""
    buf = io.BytesIO()
    if fmt == "jpeg":
        img.convert("RGB").save(buf, "JPEG", quality=95)
    elif fmt == "webp":
        img.save(buf, "WEBP", quality=95)
    else:
        img.save(buf, "PNG")
    return buf.getvalue()


# --------------------------------------------------------------------------- gallery

_GALLERY_NAME = re.compile(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{8}(\.png|\.thumb\.jpg)")
THUMB_PX = 384


class Gallery:
    """Results on disk: <id>.png, <id>.thumb.jpg and <id>.json, newest first. Survives restarts."""

    def __init__(self, root):
        self.root = os.path.abspath(os.path.expanduser(root))
        os.makedirs(self.root, exist_ok=True)
        self.lock = threading.Lock()
        self.items = []  # newest first
        for name in os.listdir(self.root):
            if not name.endswith(".json"):
                continue
            try:
                with open(os.path.join(self.root, name), encoding="utf-8") as f:
                    meta = json.load(f)
            except (OSError, ValueError):
                log.warning("gallery: skipping unreadable %s", name)
                continue
            if isinstance(meta, dict) and os.path.exists(os.path.join(self.root, meta.get("id", "") + ".png")):
                self.items.append(meta)
        self.items.sort(key=lambda m: (m.get("created", 0), m.get("id", "")), reverse=True)

    def save(self, img, meta):
        """Store a result. meta: prompt, mode, seed, steps, ... Returns the stored entry."""
        gid = "%s-%s" % (time.strftime("%Y%m%d-%H%M%S"), uuid.uuid4().hex[:8])
        entry = dict(meta, id=gid, created=time.time(), width=img.width, height=img.height,
                     image="/gallery/%s.png" % gid, thumb="/gallery/%s.thumb.jpg" % gid)
        path = os.path.join(self.root, gid)
        img.save(path + ".png.part", "PNG")
        os.replace(path + ".png.part", path + ".png")
        thumb = img.convert("RGB")
        thumb.thumbnail((THUMB_PX, THUMB_PX))
        thumb.save(path + ".thumb.jpg", "JPEG", quality=85)
        with open(path + ".json.part", "w", encoding="utf-8") as f:
            json.dump(entry, f, ensure_ascii=False)
        os.replace(path + ".json.part", path + ".json")  # last: an entry exists once it is complete
        with self.lock:
            self.items.insert(0, entry)
        return entry

    def list(self, limit=60, offset=0, job=None):
        """(page of entries newest first, total count)."""
        with self.lock:
            items = list(self.items)
        if job:
            items = [m for m in items if m.get("job_id") == job]
        return items[offset:offset + limit], len(items)

    def path_for(self, name):
        """Validated file path for a /gallery/<name> request, or None."""
        if not _GALLERY_NAME.fullmatch(name or ""):
            return None
        path = os.path.join(self.root, name)
        return path if os.path.isfile(path) else None
