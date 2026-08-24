# OpenAI API Compatible

A simple node for hooking into any OpenAI-API based server via ComfyUI. Feed a prompt (and optionally images) to a local LLM and get a string back.

## Features

* prompt -> text response from any OpenAI-compatible server (llama.cpp, vLLM, Ooba, LM Studio, ...)
* expandable image inputs (up to 8 slots, each accepts a single image or a batch), sent to the model as vision (downscaled to the configured megapixels)
* optional JSON messages input/output - chain several OpenAI API node calls into one conversation
* streaming by default: live output, cancel support, repeated pattern (loop) detection
* optional bounding box extraction from the answer, scaled back to the original image size
* optional /models/unload call after the answer to free VRAM on local servers
* in-node text preview of the response (V3 UI)
* model dropdown, auto-filled from the server `/models` endpoint (fetched via a local ComfyUI proxy route, no CORS needed)
* `api_key` is set through an in-node button (password dialog, the key is never displayed) and stored in a hidden node field; leave the dialog input empty to clear it
* `extra_params` - pass any extra JSON params straight into the API request (merged last, overrides node params)

## Chaining (multi-turn)

Connect the `messages` output of one OpenAI API node to the `messages` input of the next. Each node appends the user prompt and the assistant answer to the conversation, so a chain of nodes keeps the full dialog context. Images sent by an upstream node stay in the history and are visible to the next nodes (their size is limited by the `megapixels` of the node that sent them); enable `strip_images` to remove them from the history before it is passed on; if the current node has an empty `system prompt`, the upstream system message is kept as is.

## Dependencies

* `openai` - required for API calls. Note: this targets OpenAI-compatible **local** servers; the real OpenAI (chatgpt) servers are not supported.
* A recent ComfyUI build with the V3 API (`comfy_api.latest`). Old ComfyUI versions will not load this node.

## Installing

```
git clone https://github.com/hronoas/ComfyUI-OpenAIAPINode
```
into your `custom_nodes` folder, then

```
pip install -r requirements.txt
```

## Usage

1. Add the node (category `OpenAIAPI`) and set `base_url` to your LLM server, e.g. `http://127.0.0.1:5000/v1/`. If left empty, the `OPENAI_API_BASE` env var is used (falls back to `http://127.0.0.1:5000/v1/`).
2. Click the `api_key` button and enter a key in the dialog. The openai client requires a non-empty key even for local servers that do not check it, so any value (e.g. `local`) works. Leave the input empty to clear it.
3. The `model` dropdown fills itself from the server `/models` endpoint once `base_url` and `api_key` are set. If the server returns nothing, the field becomes a plain text input - type the model name by hand.
4. Enter your prompt (adjust the `system prompt` and `stop_token` if your model needs them) and run.

To send images, connect them to `image0`...`image7` (each slot accepts a single image or a batch). They are downscaled to `megapixels` and passed to the model as vision input.

### Caching and the seed input

The `seed` input does not influence the LLM itself; it only controls ComfyUI's node caching. Randomize it on each run to force a fresh LLM call; keep it fixed and ComfyUI will reuse the cached result until an input changes.

### Running locally

Running an LLM and Stable Diffusion on the same machine at the same time is going to be taxing - you will make your GPU cry. Consider loading the LLM into RAM (if you have enough) and running inference on CPU, or host the LLM on another computer and connect to it remotely.

## promptmaster-mistral7b

I am working on a small 7B model on Hugging Face I have dubbed [promptmaster-mistral7b](https://huggingface.co/Electrofried/Promptmaster-mistral-7b), fine-tuned to output stable diffusion style prompts. It is very WIP: it 'works', but I would not call it 'good' yet, more refinement to come. Use it at your own discretion - it has a habit of adding random NSFW/NSFL combinations to your prompt.

## License

GPL-3.0, see [LICENSE.txt](LICENSE.txt).
