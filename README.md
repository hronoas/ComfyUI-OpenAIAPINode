# ComfyUI OpenAI API Compatible Node

A ComfyUI node for running inference through any OpenAI-compatible API server: OpenAI, vLLM, LM Studio, Ollama, llama.cpp server, or any endpoint that implements `/v1/chat/completions`.

## Features

- Chat completion with system prompt and multi-turn dialog history
- Vision: up to 8 expandable image inputs (`image0`...`image7`), each accepts a single image or a batch
- Live stream of reasoning + response on the node while inference runs
- Loop detection: stops early and returns what the model produced when it starts repeating a pattern
- Retries on transient errors (HTTP 4xx/5xx are not retried)
- Bounding box extraction from structured model answers
- Model dropdown auto-filled from the server's `/models` endpoint

## Installation

1. Clone this repository into your `custom_nodes` folder:

   ```
   git clone https://github.com/hronoas/ComfyUI-OpenAIAPINode
   ```
2. Install the Python dependency:

   ```
   pip install -r requirements.txt
   ```

   (`openai>=1.0`; PIL, numpy and requests ship with ComfyUI.)
3. Restart ComfyUI. The node appears in the menu under `OpenAIAPI`.

Requires a recent ComfyUI with the new `comfy_api` node API.

## Usage

Set `base_url` and `api_key`, enter a `prompt`, choose a `model`, and queue the prompt.

- **base_url** - root of the OpenAI-compatible API, for example `http://127.0.0.1:8000/v1/`. If left empty, the `OPENAI_API_BASE` environment variable is used, falling back to `http://127.0.0.1:5000/v1/`.
- **api_key** - hidden field. Click the `api_key (empty)` button on the node to set or clear it in a dialog; the key is never displayed. Note that it is stored in saved workflows.
- **model** - becomes a dropdown once the model list loads for the given `base_url`/`api_key`. If the list is empty or unreachable, the field falls back to plain text so you can type the name manually.
- **stream** - on by default. Streaming lets ComfyUI stop the run immediately on cancel and enables loop detection.
- **stream_display** - live reasoning + response shown on the node during inference (updated once per second).

### Multi-turn dialog

Connect the `messages` output back to the `messages` input (of this node or another instance) to keep the conversation history. Enable `strip_images` to drop image payloads from the history on later turns, so only text is re-sent.

### Vision

Connect images to `image0`, `image1`, and so on (up to `image7`). Each slot accepts a single image or a whole batch. All images are sent before the prompt text, in slot order. `megapixels` caps image size (default 1.0 MP); larger images are downscaled proportionally.

### Bounding boxes

Enable `extract_bbox`. The node looks for JSON objects containing the `bbox_field` key (default `bbox_2d`) in the response, for example:

```json
[{"bbox_2d": [120, 80, 340, 420], "label": "car"}]
```

Coordinates are interpreted according to `bbox_type` and normalized to `[x, y, w, h]`. If the model reports boxes in a fixed reference space (for example 0..1000), set `bbox_rebase` to that size to scale the boxes to the actual image size. `bboxes` outputs the normalized coordinates; `data` outputs the full parsed objects as JSON.

### Model unload

`unload` calls the server's `/models/unload` endpoint with the model name after a successful run. Useful with local servers that share VRAM.

## Inputs

| Name | Type | Default | Description |
|---|---|---|---|
| `prompt` | string | - | User prompt |
| `system prompt` | string | `You are an AI helper. Help the user and complete the task.` | Replaces the first system message in the history, or is prepended if absent |
| `max_tokens` | int | `-1` | `-1` leaves the value to the server |
| `model` | string | `gpt-3.5-turbo` | Model name; auto-filled dropdown |
| `base_url` | string | `http://127.0.0.1:5000/v1/` | API root; empty uses `$OPENAI_API_BASE` |
| `api_key` | string (hidden) | - | Set via the button dialog; no environment fallback |
| `seed` | int | `0` | Passed to the API and drives ComfyUI node caching: unchanged seed + inputs reuse the cached result. Randomize it per run to force a fresh LLM call |
| `extra_params` | string (JSON) | - | Merged last into the request, so it overrides node params. Example: `{"repetition_penalty": 1.1}` |
| `stop_token` | string | - | Comma-separated stop tokens, sent to the server as an array |
| `megapixels` | float | `1.0` | Downscale images larger than this (0.01 to 100) |
| `retry_count` | int | `1` | Extra attempts after the first one fails (0 to 10) |
| `strip_images` | bool | `false` | Remove images from the `messages` output history |
| `extract_bbox` | bool | `false` | Enable bounding box extraction |
| `bbox_type` | combo | `xyxy` | Input coordinate format: `xyxy`, `yxyx`, `xywh`, `yxwh`, `ltrb` |
| `bbox_field` | string | `bbox_2d` | JSON field name holding the box |
| `bbox_rebase` | int | `0` | Scale boxes from this reference size to the image size |
| `unload` | bool | `false` | Call `/models/unload` after the run |
| `stream` | bool | `true` | Stream mode (loop detection, immediate stop on cancel) |
| `stream_display` | string | - | Live stream shown on the node (UI only) |
| `image0`...`image7` | image | - | Expandable slots; each accepts a single image or a batch |
| `messages` | JSON | - | Previous dialog history |

## Outputs

| Name | Type | Description |
|---|---|---|
| `response` | string | Final assistant text |
| `reasoning` | string | `reasoning_content` from reasoning models (empty otherwise) |
| `messages` | JSON | Updated dialog history: system, user (with images), assistant |
| `bboxes` | BBOX | Normalized `[x, y, w, h]` boxes |
| `data` | string (JSON) | Full parsed bbox objects |

## Requirements

- Recent ComfyUI with the new `comfy_api` node API
- `openai>=1.0` (see `requirements.txt`)

## License

GPLv3, see `LICENSE.txt`.
