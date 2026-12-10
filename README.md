# qwen-image-openai

Serves Qwen-Image 2.1 over two image APIs:

- the lab's OpenAI-compatible image API (Schneewolf image API v1, see [SPEC.md](SPEC.md)), which is
  synchronous, and
- stable-diffusion.cpp's native async job API (`/sdcpp/v1/...`), so that the
  [Firn](#firn--stable-diffusioncpp-native-api) image editor can use it. See the section below.

It has two engines:

- **`--engine upstream`** (the default) forwards to the Qwen-Image Gradio app. This is a single
  file, `qwen_image_openai.py`, that uses only the Python 3.10+ standard library, so there's nothing
  to pip install.
- **`--engine local`** loads the model in this process. There's no Gradio; it needs a venv with
  torch and diffusers. It also serves a [mobile web UI](#web-ui-local-engine) at `/`. See
  [Local engine](#local-engine) below.

```
upstream:
OpenAI client ──/v1/images/*────┐
                                ├─▶ :19182 qwen_image_openai.py ──Gradio /gradio_api──▶ :19181 Qwen-Image app
Firn ──────────/sdcpp/v1/*──────┘

local:
OpenAI client ──/v1/images/*────┐
Firn ──────────/sdcpp/v1/*──────┼─▶ :19182 qwen_image_openai.py ─▶ job queue ─▶ qwen_engine.py (GPU)
phone browser ─/ (web UI)───────┘                                                └▶ gallery on disk
```

Everything below up to [Local engine](#local-engine) describes upstream mode. The request
mapping and both APIs are the same in local mode; that section lists what differs.

| Endpoint | Behaviour |
|---|---|
| `GET /health` | `200 {"ok": true}` if the Gradio app answers `/gradio_api/info`, else `503 {"ok": false}` |
| `GET /v1/models` | the one model, with a `schneewolf` block (sizes, prompt style, ~60 s/image) |
| `POST /v1/images/generations` | JSON; calls Gradio `/generate` |
| `POST /v1/images/edits` | multipart (`image` or `image[]`, 1–10 files); uploads them, then calls Gradio `/edit` |

Request mapping:
- `size: "WxH"` maps to the nearest of the app's ratios (1:1, 4:3, 3:4, 3:2, 2:3, 16:9, 9:16) with
  `long_side = max(W, H)`, clamped to the app's slider range of 768–2048. `"auto"` or no size gives 1:1 at 1024.
  Edits only use `long_side`, because the app picks the ratio itself.
- `seed` (-1 or absent means random) and `steps` (clamped to 8–50) are passed through. `negative_prompt`,
  `guidance`, `mask`, and unknown fields are ignored.
- `n` runs sequentially, up to 4. Anything above that returns 400. With a fixed seed, image *i* uses
  `seed + i` so the images differ.
- Only one upstream job runs at a time. Other requests wait for a lock, and after `--queue-timeout`
  (1800 s by default) they get a 503.
- The response's `schneewolf` block reports the seed, steps and size the app actually used (parsed
  from its info string) plus `elapsed_ms`. For `n > 1` it also includes `seeds` and per-image `images`.
- Errors use the OpenAI shape: 400 for bad input, 404 for an unknown model or route, 503 when the
  upstream is unreachable or the queue times out, 500 when the upstream reports an error.

## Firn / stable-diffusion.cpp native API

Firn's Generate panel only speaks sd-server's native async API. To use this server from Firn,
enter `http://<host>:19182` as the image-model address in Preferences.

| Endpoint | Behaviour |
|---|---|
| `GET /sdcpp/v1/capabilities` | Same top-level keys as a real sd-server. Reports `ref_images` as supported, plus limits, defaults and formats (details below). |
| `POST /sdcpp/v1/img_gen` | Validates the body, queues a job and returns `202 {"id", "kind", "status": "queued", "created", "poll_url"}` |
| `GET /sdcpp/v1/jobs/{id}` | The job object: `status` (`queued`, `generating`, `completed`, `failed` or `cancelled`), `queue_position`, `progress`, `result` and `error` |
| `POST /sdcpp/v1/jobs/{id}/cancel` | A queued job becomes `cancelled` (200). A generating job returns `409`, because `cancel_generating` is false. |

How a request is mapped onto the upstream:
- **No `ref_images`** calls Gradio `/generate`. `width`×`height` maps to the nearest app ratio with
  `long_side = max(w, h)`, clamped to 768–2048, which is the same mapping as the OpenAI path.
- **With `ref_images`** (raw base64 or `data:` URLs, up to 10), the images are uploaded in order and
  Gradio `/edit` is called with all of them. The first image is the one being edited; Firn sends the
  active layer first and any reference layers after it. `long_side` comes from `width`/`height`.
- `prompt` is required. `seed` (-1 means random) and `sample_params.sample_steps` (clamped to 8–50,
  default 30) are passed through.
- **These are rejected with 400:** a non-empty `init_image` or `mask_image` (the error message
  says the model takes the picture as `ref_images[0]`), `control_image`, `ip_adapter_image`, a
  non-empty `lora`, `hires.enabled: true`, and `batch_count` other than 1.
- **These are ignored:** `negative_prompt`, `strength`, `sample_method`, `scheduler`, `guidance`,
  `vae_tiling_params`, `cache_*`, and any unknown field. The app has no equivalent for them.
- The result is shaped like sd-server's: `result.images[0].b64_json` and `result.output_format`.
  It also carries extras: the `seed`, `steps`, `size`, `width` and `height` that were actually used,
  plus `mode` (`generate` or `edit`) and `elapsed_ms`.
  The image is the app's WebP. If you asked for a different `output_format`, the result says so
  in `output_format_requested` and `note`. Firn decodes WebP.
- Errors use sd-server's shapes. Submission and route errors are `{"error": "message"}` with status
  400, 404, 409, 410 or 429. A failed or cancelled job has `"error": {"code", "message"}`.

Jobs and the queue:
- A single worker thread runs native jobs in FIFO order. Before each job it takes the same upstream
  lock as the OpenAI routes, so a native job and an OpenAI request never run on the GPU at the
  same time. The lock isn't strictly fair between the two APIs: whichever is waiting when the lock
  is released may run next. Within the native API, order is always FIFO.
- At most `--max-queue` jobs (16 by default) can be queued or generating at once. Beyond that,
  submissions get `429`.
- A finished job stays pollable for 10 minutes, and only the 32 most recent finished jobs are kept.
  After eviction its id returns `410 job expired` for an hour, and then `404`. Unknown ids return `404`.
- **`progress` is an estimate.** Gradio doesn't report steps, so `progress` is 0 while the job is
  queued. While generating, it is elapsed time divided by an expected time (about 60 s at 1024 px and
  30 steps, scaled by pixels and steps), capped at 0.95. It becomes 1 on completion.

What `capabilities` reports, and why:
- `features_by_mode.img_gen` is `{"ref_images": true, "cancel_queued": true}`, and **only** that.
  Unsupported flags are left out instead of being sent as `false`, because Firn's parser
  (`feat.get(name).as_bool(false) || feat.find(name) != nullptr`) treats any key that is present as
  supported. Sending `"mask_image": false` would make Firn enable Fill and send masks. The flags
  that are left out are listed under `unsupported_features_by_mode.img_gen`, which is an extension
  Firn ignores.
- `limits` are 768–2048 on each side, taken from the app's long-side slider, with
  `max_batch_count` 1.
- `defaults` are 1024×1024 at 30 steps, with seed -1 and output format `webp`.
- `samplers`, `schedulers`, `loras` and `upscalers` are all empty. The app offers no choice for any
  of them. There is no `upscale` route, and no top-level `upscale: true`.

What that means in Firn's Generate panel:
- **Generate** (new layer from the prompt) is enabled.
- **Edit layer** (whole layer by instruction, plus optional "Reference layers") is enabled.
- **Fill** is disabled ("This model does not take a mask"), because Firn requires `takes_mask`
  for Fill. That's true even when its "By instruction" option would only send `ref_images`.
- The Sampler and Scheduler menus, the LoRA list, "At once" and Image > Upscale are hidden or
  unavailable. Width and height are snapped to 768–2048. "Steps" starts at 30. "Guidance" starts
  at 0 and is ignored.
- Because "generating" can't be cancelled, Firn stops offering Cancel once the job starts. That is
  how its backend already handles a real sd-server.

## Local engine

`--engine local` runs Qwen-Image 2.1 in-process, using the loading and generation code from the
Gradio test-bench app (`qwen_engine.py`). The device split, 8-bit quantization and VAE handling are
ported from that app unchanged:

- the **transformer** goes to `QWEN_DIT_DEVICE` with `--weights int8` (default), `fp8` or `bf16`
  (optimum-quanto);
- the **text encoder** goes to `QWEN_TE_DEVICE`: the CPU in float32 by default, or a GPU in bf16, or
  in int8 with `QWEN_TE_WEIGHTS=int8` (its vision tower stays bf16);
- the **VAE** sits next to the transformer, tiled unless `QWEN_VAE_TILING=0`. When the text encoder
  and the transformer share a card, the encoder steps out to system RAM for the decode.

Typical layouts:

| Hardware | Settings |
|---|---|
| one GPU, text encoder on the CPU | defaults |
| one 24 GB GPU, nothing on the CPU (~17 GB) | `QWEN_TE_DEVICE=cuda QWEN_TE_WEIGHTS=int8 --weights int8` |
| two GPUs, nothing quantized | `QWEN_DIT_DEVICE=cuda:0 QWEN_TE_DEVICE=cuda:1 --weights bf16` |

Set up a venv. Pick the torch CUDA build that your driver supports; `nvidia-smi` shows the highest
CUDA version the driver supports.

```sh
python3 -m venv .venv
.venv/bin/pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124   # driver >= 550
.venv/bin/pip install 'diffusers>=0.41' optimum-quanto transformers accelerate pillow safetensors
.venv/bin/python -c 'from diffusers import QwenImage21Pipeline'                          # must not fail
```

Run it:

```sh
CUDA_VISIBLE_DEVICES=0 QWEN_IMAGE_DIR=~/models/Qwen-Image-2.1 \
  .venv/bin/python qwen_image_openai.py --engine local --port 19182
```

The port comes up immediately, and the model loads in the background (a few minutes). `/health`
answers `503 {"loading": true}` until the log says

```
qwen_engine: loaded in 140s; transformer int8 on cuda, text encoder on cuda (int8); 17.2 GiB on cuda
qwen_engine: engine ready: model loaded from /path/to/Qwen-Image-2.1
```

Jobs that arrive while the model loads wait in the queue. If the load fails, `/health` and every job
report the error.

What differs from upstream mode:

- **One queue for everything.** OpenAI requests, native jobs and web UI jobs all go into the same
  FIFO queue. One worker thread drains it, so one job at a time runs on the GPU, in strict arrival
  order across both APIs. An OpenAI request is a job that the HTTP handler waits on. Each one
  shows up in `/sdcpp/v1/jobs/{id}`, and its id is in `schneewolf.job_id`.
- **A client going away cancels nothing.** If the phone locks or curl is killed, the job still
  runs, and its result goes to the gallery. Queued jobs can still be cancelled through the native
  API.
- **Output is PNG**, and `output_format` `webp` / `jpeg` is honoured. Native capabilities list
  `png`, `webp` and `jpeg`, with png as the default.
- **`progress` is real.** The pipeline reports each denoising step, and the job object adds
  `step`, `total_steps`, `elapsed_s`, `waited_s`, `mode`, `prompt`, `model_loaded` and
  `queue_length`. `GET /sdcpp/v1/jobs/{id}?b64=0` leaves the base64 out of the result and gives
  each image's gallery `url` and `thumb` instead.
- **Errors are real messages.** Every failure reports the exception type and message, for example
  `RuntimeError: ...`, never `null`. A CUDA out-of-memory frees the CUDA cache, and then fails the
  job with code `out_of_memory` and a message saying what was being generated and that a smaller
  size should work. An unreadable input image is a 400 at submission.
- **`/health`** adds `model_loaded`, `loading`, `load_error`, `queue_length` (jobs waiting),
  `busy` (a job on the GPU), `devices` and `gpu_allocated_gib`. It returns 200 only once the model
  is loaded.
- **Every result is saved** under `--output-dir`: `<id>.png`, `<id>.thumb.jpg` and `<id>.json`
  (prompt, seed, steps, size, job id, source). The gallery survives restarts.

### Web UI (local engine)

Open `http://<host>:19182/` on a phone. It's one static file (`qwen_ui.html`), plain JS, with no
build step and nothing loaded from elsewhere.

- **Generate**: prompt, aspect ratio, long side (768–2048), steps, seed.
- **Edit**: instruction, up to 10 images from the camera or the photo library, output size, steps,
  seed. Photos are shrunk to 2048 px in the browser before upload, with their EXIF rotation
  applied. The pipeline resizes them anyway.
- Submitting creates a native job. Its id goes into `localStorage`, and the page polls it, showing
  the queue position, the step and the elapsed time. If the phone backgrounds the page or it
  reloads, polling resumes when the page returns. If the server has forgotten the job by then
  (expired, or restarted), the page looks it up in the gallery by job id.
- **Gallery**: recent results, newest first. Tap one to view it, download it, use it as an edit
  input, or reuse its prompt and seed.

## Run

```sh
python3 qwen_image_openai.py --upstream http://127.0.0.1:19181 --port 19182    # upstream
.venv/bin/python qwen_image_openai.py --engine local --port 19182              # local, see above
```

| Flag | Env | Default |
|---|---|---|
| `--engine` | `QWEN_ENGINE` | `upstream` (or `local`) |
| `--upstream` | `QWEN_UPSTREAM` | `http://127.0.0.1:19181` |
| `--host` | `QWEN_HOST` | `0.0.0.0` |
| `--port` | `QWEN_PORT` | `19182` |
| `--model-id` | `QWEN_MODEL_ID` | `qwen-image-2.1` |
| `--timeout` | `QWEN_TIMEOUT` | `900` (seconds per upstream job) |
| `--queue-timeout` | `QWEN_QUEUE_TIMEOUT` | `1800` (OpenAI routes only; native jobs wait in their queue) |
| `--model-name` | `QWEN_MODEL_NAME` | `Qwen-Image 2.1` (shown by Firn) |
| `--max-queue` | `QWEN_MAX_QUEUE` | `16` (pending native jobs before 429; in local mode, all pending jobs) |
| `--weights` | `QWEN_WEIGHTS` | `int8` (local: transformer weights, `int8` / `fp8` / `bf16`) |
| `--output-dir` | `QWEN_OUTPUT_DIR` | `~/qwen-image-outputs` (local: saved results / gallery) |

Local engine only, environment: `QWEN_IMAGE_DIR` (model directory, diffusers layout; default
`~/models/Qwen-Image-2.1`), `QWEN_DIT_DEVICE` (`cuda`), `QWEN_TE_DEVICE` (`cpu`), `QWEN_TE_WEIGHTS`
(`bf16`; `int8` on a GPU), `QWEN_VAE_TILING` (`1`), `QWEN_CPU_THREADS` (all cores).

In local mode, `--timeout` + `--queue-timeout` is how long an OpenAI request waits for its job.
After that it gets a 504 naming the job id, and the job keeps running.

## Install as a user service

Local engine: copy `qwen_image_openai.py`, `qwen_engine.py` and `qwen_ui.html` into
`~/qwen-image-openai/`, create the venv there, and install
[`deploy/qwen-image.service`](deploy/qwen-image.service). Check its device settings first.
It is written for one 24 GB card that holds both halves in int8. It conflicts with the upstream unit
below, because both use port 19182.

Upstream mode:

```sh
mkdir -p ~/qwen-image-openai ~/.config/systemd/user
cp qwen_image_openai.py ~/qwen-image-openai/
cp qwen-image-openai.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now qwen-image-openai
sudo loginctl enable-linger "$USER"      # keep it running after logout
journalctl --user -u qwen-image-openai -f
```

## curl

```sh
curl -s localhost:19182/health
curl -s localhost:19182/v1/models

curl -s localhost:19182/v1/images/generations -H 'Content-Type: application/json' \
  -d '{"prompt":"A white wolf in a snowy forest, sign reading \"Schneewolf\"","size":"1344x768","seed":42,"response_format":"b64_json"}' \
  | python3 -c 'import sys,json,base64; r=json.load(sys.stdin); print(r["schneewolf"]); open("out."+r["output_format"],"wb").write(base64.b64decode(r["data"][0]["b64_json"]))'

curl -s localhost:19182/v1/images/edits -F prompt='Make it night time' -F 'image[]=@a.png' -F 'image[]=@b.png' \
  | python3 -c 'import sys,json,base64; r=json.load(sys.stdin); open("edit."+r["output_format"],"wb").write(base64.b64decode(r["data"][0]["b64_json"]))'

# sd.cpp native API: submit, then poll
curl -s localhost:19182/sdcpp/v1/capabilities
id=$(curl -s localhost:19182/sdcpp/v1/img_gen -H 'Content-Type: application/json' \
  -d '{"prompt":"A white wolf in a snowy forest","width":1344,"height":768,"seed":42}' \
  | python3 -c 'import sys,json; print(json.load(sys.stdin)["id"])')
curl -s localhost:19182/sdcpp/v1/jobs/$id | python3 -c 'import sys,json; j=json.load(sys.stdin); print(j["status"], j["progress"])'
```

## Tests

```sh
python3 -m unittest -v
```

The upstream-mode tests run against a fake Gradio 6 upstream (call/SSE stream, file download,
upload, error event). They need only the standard library, and one of them checks that the
adapter imports with torch and Pillow blocked. The native-API tests include a line-for-line Python
port of Firn's `capabilities()` parser, and check that it reads this server's answer the way Firn
will.

The local-engine tests run the real `qwen_engine` `load()` and `run()` around a fake pipeline on the
CPU. They need torch and Pillow (and optimum-quanto for the int8 test), and are skipped without
them. They cover generate and edit through the queue, queue order, positions and cancel, step
progress, a client disconnecting mid-job and while queued, load failures, error messages
(including an OOM), the job API as the web UI uses it, and the gallery surviving a restart.
Nothing touches a GPU: run them with `CUDA_VISIBLE_DEVICES=` to be sure.

## Limitations

- **Upstream mode: images come back as WebP.** The app outputs WebP, and decoding WebP needs a codec the standard
  library doesn't have, so `output_format` can't be converted. The response says what you actually
  got in the top-level `output_format` and `schneewolf.output_format`. When that differs from what
  was requested, it also adds `schneewolf.output_format_requested` and a `note`. If the upstream ever
  returns PNG or JPEG, the adapter detects that and reports it.
- Only `response_format: "b64_json"` is supported. `"url"` returns 400.
- `size` is approximate: it picks the aspect ratio and long side, and the app does its own rounding.
  The real size is in `schneewolf.size`.
- `mask` and `negative_prompt`/`guidance` are ignored because the Qwen app has no equivalent.
- The `Authorization` header is ignored, since this is meant for the LAN.
- Local engine: generating cannot be interrupted (`cancel_generating` stays false). Only queued
  jobs can be cancelled. The queue and job store live in memory, so a restart loses queued jobs,
  though finished results are already in the gallery.
- `/v1/images/edits` has only been tested against the fake upstream. The upload convention
  (`POST /gradio_api/upload`, field `files`, returns a JSON list of paths, passed as
  `{"path": p, "meta": {"_type": "gradio.FileData"}}`) matches the app's own `/gradio_api/info`
  snippet but hasn't been exercised live. The same applies to native jobs with `ref_images`.
- The native API has only been tested against the fake upstream and a port of Firn's parser. It
  hasn't been run against Firn itself.
