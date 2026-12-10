# Schneewolf image API (v1)

Schneewolf Labs' image servers speak the **OpenAI Images API**. It's the endpoint subset below plus
a few optional extensions. One client ([egirl](https://github.com/Schneewolf-Labs/egirl)'s
`generate_image` / `edit_image`) then talks to every image server we run, and to anything else that
already speaks it:
stable-diffusion.cpp `sd-server`, LocalAI, Unsloth, OpenAI itself.

Rule for both sides: **ignore unknown fields.** That's how the extensions stay compatible.

## Endpoints

### `GET /health`
`200 {"ok": true}` when the server can take a request. Anything else counts as down. A server may add
fields; one that loads its model in-process reports e.g. `model_loaded`, `loading` and `queue_length`,
and answers 503 while the model is loading.

### `GET /v1/models`
```json
{"object": "list", "data": [{
  "id": "qwen-image-2.1", "object": "model", "owned_by": "schneewolf",
  "schneewolf": {
    "kind": "image",
    "edits": true,
    "prompt_style": "Natural-language sentences; renders text well. No negative prompt.",
    "sizes": ["1024x1024", "1152x864", "864x1152", "1216x832", "832x1216", "1344x768", "768x1344"],
    "seconds_per_image": 60
  }
}]}
```
`schneewolf` is optional. When it's present, it tells an agent how to prompt this model.

### `POST /v1/images/generations` (JSON)
| field | | |
|---|---|---|
| `prompt` | required | |
| `model` | optional | default: the server's only or first model |
| `n` | optional, default 1 | a server may cap it; above the cap → 400 |
| `size` | optional | `"WxH"` or `"auto"`; the server snaps to the nearest size it supports, keeping the aspect ratio |
| `response_format` | optional | `"b64_json"` (servers MUST support it, and our clients send it); `"url"` optional |
| `output_format` | optional | `png` \| `webp` \| `jpeg`; default png |
| **extensions** | optional | `seed` (int; -1 or absent = random), `steps` (int), `negative_prompt` (str), `guidance` (float). A server that doesn't support one ignores it. |

Response:
```json
{"created": 1764720000,
 "data": [{"b64_json": "...", "revised_prompt": null}],
 "schneewolf": {"model": "qwen-image-2.1", "seed": 42, "steps": 30, "size": "1024x1024", "elapsed_ms": 57000}}
```
`schneewolf` reports the values actually used (especially the seed), so a result can be reproduced.

### `POST /v1/images/edits` (multipart/form-data)
`image` (one or more files; `image[]` is also accepted), `prompt`, and optionally `model`, `n`,
`size`, `response_format`, `output_format`, the extensions, and `mask` (servers may ignore it).
The response has the same shape as generations. A model without edits → 400.

## Errors
OpenAI shape with a real HTTP status: `{"error": {"message": "...", "type": "invalid_request_error" | "server_error", "code": null}}`.
400 bad input, 404 unknown model, 503 busy or not loaded, 500 everything else.

## Operational
- Requests are **synchronous**. Clients allow at least 300 s. A server may handle one request at a
  time and queue the rest.
- A client that disconnects does not cancel its request: the server may finish it anyway (and keep
  the result somewhere the client can find it, as the qwen-image local engine's gallery does).
- Auth: an optional `Authorization: Bearer`. LAN servers may ignore it.
