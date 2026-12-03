# qwen-image-openai

A small adapter that puts the lab's OpenAI-compatible image API (Schneewolf image API v1, see
`Juno/specs/image-api.md`) in front of the existing Gradio Qwen-Image 2.1 app. It's a single file,
`qwen_image_openai.py`, and uses only the Python 3.10+ standard library. There's nothing to pip install.

```
client ──OpenAI Images API──▶ :19182 qwen_image_openai.py ──Gradio /gradio_api──▶ :19181 Qwen-Image app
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
| `--queue-timeout` | `QWEN_QUEUE_TIMEOUT` | `1800` |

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
```

## Tests

```sh
python3 -m unittest -v
```

The tests run against a fake Gradio 6 upstream (call/SSE stream, file download, upload, error event).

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
  snippet but hasn't been exercised live.
