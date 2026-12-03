# qwen-image-openai

A small adapter that puts two image APIs in front of the existing Gradio Qwen-Image 2.1 app:

- the lab's OpenAI-compatible image API (Schneewolf image API v1, see [SPEC.md](SPEC.md)), which is
  synchronous, and
- stable-diffusion.cpp's native async job API (`/sdcpp/v1/...`), so that the
  [Firn](#firn--stable-diffusioncpp-native-api) image editor can use it. See the section below.

Both APIs run on the same port and share a single upstream lock. It's a single file,
`qwen_image_openai.py`, and uses only the Python 3.10+ standard library. There's nothing to pip install.

```
OpenAI client ──/v1/images/*────┐
                                ├─▶ :19182 qwen_image_openai.py ──Gradio /gradio_api──▶ :19181 Qwen-Image app
Firn ──────────/sdcpp/v1/*──────┘
```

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

## Run

```sh
python3 qwen_image_openai.py --upstream http://127.0.0.1:19181 --port 19182
```

| Flag | Env | Default |
|---|---|---|
| `--upstream` | `QWEN_UPSTREAM` | `http://127.0.0.1:19181` |
| `--host` | `QWEN_HOST` | `0.0.0.0` |
| `--port` | `QWEN_PORT` | `19182` |
| `--model-id` | `QWEN_MODEL_ID` | `qwen-image-2.1` |
| `--timeout` | `QWEN_TIMEOUT` | `900` (seconds per upstream job) |
| `--queue-timeout` | `QWEN_QUEUE_TIMEOUT` | `1800` (OpenAI routes only; native jobs wait in their queue) |
| `--model-name` | `QWEN_MODEL_NAME` | `Qwen-Image 2.1` (shown by Firn) |
| `--max-queue` | `QWEN_MAX_QUEUE` | `16` (pending native jobs before 429) |

## Install as a user service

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

The tests run against a fake Gradio 6 upstream (call/SSE stream, file download, upload, error event).
The native-API tests include a line-for-line Python port of Firn's `capabilities()` parser, and
check that it reads this server's answer the way Firn will.

## Limitations

- **Images come back as WebP.** The app outputs WebP, and decoding WebP needs a codec the standard
  library doesn't have, so `output_format` can't be converted. The response says what you actually
  got in the top-level `output_format` and `schneewolf.output_format`. When that differs from what
  was requested, it also adds `schneewolf.output_format_requested` and a `note`. If the upstream ever
  returns PNG or JPEG, the adapter detects that and reports it.
- Only `response_format: "b64_json"` is supported. `"url"` returns 400.
- `size` is approximate: it picks the aspect ratio and long side, and the app does its own rounding.
  The real size is in `schneewolf.size`.
- `mask` and `negative_prompt`/`guidance` are ignored because the Qwen app has no equivalent.
- The `Authorization` header is ignored, since this is meant for the LAN.
- `/v1/images/edits` has only been tested against the fake upstream. The upload convention
  (`POST /gradio_api/upload`, field `files`, returns a JSON list of paths, passed as
  `{"path": p, "meta": {"_type": "gradio.FileData"}}`) matches the app's own `/gradio_api/info`
  snippet but hasn't been exercised live. The same applies to native jobs with `ref_images`.
- The native API has only been tested against the fake upstream and a port of Firn's parser. It
  hasn't been run against Firn itself.
