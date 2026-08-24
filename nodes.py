from PIL import Image
from io import BytesIO
import base64
import json
import os
import time
import requests
from urllib.parse import urlparse

from comfy_api.latest import ComfyExtension, io, ui
from server import PromptServer

try:
    from comfy_execution.utils import get_executing_context
except ImportError:
    get_executing_context = None

from .tools import tensor_to_pil, make_llm_request, extract_bbox_from_string

BBOX = io.Custom("BBOX")
JSON = io.Custom("JSON")


class OpenAIAPINode(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        # Expandable image inputs: image0..image7, each accepts a single
        # image or a batch (core Autogrow, same pattern as JoyImage)
        image_template = io.Autogrow.TemplatePrefix(
            io.Image.Input("image"),
            prefix="image",
            min=0,
            max=8,
        )
        return io.Schema(
            node_id="OpenAIAPINode",
            display_name="OpenAI API Compatible",
            category="OpenAIAPI",
            description="Run inference via any OpenAI-compatible API server",
            inputs=[
                io.String.Input("prompt", multiline=True, default=""),
                io.String.Input(
                    "sys_prefix",
                    display_name="system prompt",
                    multiline=True,
                    default="You are an AI helper. Help the user and complete the task.",
                ),
                io.Int.Input(
                    "max_tokens",
                    default=-1,
                    min=-1,
                    max=131072,
                    display_mode=io.NumberDisplay.number,
                ),
                io.String.Input("model", default="gpt-3.5-turbo"),
                io.String.Input(
                    "base_url",
                    default="http://127.0.0.1:5000/v1/",
                    tooltip="using ENV[OPENAI_API_BASE] if empty",
                ),
                io.String.Input(
                    "api_key",
                    default="",
                    advanced=True,
                    tooltip="hidden by default (Show Advanced in node menu)",
                ),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF),
                io.String.Input(
                    "extra_params",
                    multiline=True,
                    default="",
                    tooltip='Extra JSON params merged into the API request, e.g. {"repetition_penalty": 1.1}. Merged last, so they override node params.',
                ),
                io.String.Input(
                    "stop_token",
                    default="",
                    tooltip="Stop token(s), comma separated, sent to the server as an array",
                ),
                io.Float.Input(
                    "megapixels",
                    default=1.0,
                    min=0.01,
                    step=0.01,
                    max=100.0,
                    tooltip="downscale image to megapixels",
                ),
                io.Int.Input(
                    "retry_count",
                    default=1,
                    min=0,
                    max=10,
                    tooltip="tries to run LLM inference on errors",
                ),
                io.Boolean.Input(
                    "strip_images",
                    default=False,
                    tooltip="Strip images from the messages output history",
                ),
                io.Boolean.Input(
                    "extract_bbox",
                    default=False,
                    tooltip="Extract bounding boxes from LLM response",
                ),
                io.Combo.Input(
                    "bbox_type",
                    options=["xyxy", "yxyx", "xywh", "yxwh", "ltrb"],
                    tooltip="Coordinates type in bbox_field",
                ),
                io.String.Input(
                    "bbox_field",
                    default="bbox_2d",
                    tooltip="Field name for bounding box",
                ),
                io.Int.Input(
                    "bbox_rebase",
                    default=0,
                    min=0,
                    max=1000000,
                    tooltip="Rebase bbox sizes from this size to image size",
                ),
                io.Boolean.Input(
                    "unload",
                    default=False,
                    tooltip="Unload the model from VRAM after completion via /models/unload",
                ),
                io.Boolean.Input(
                    "stream",
                    default=True,
                    tooltip="Use stream mode (for loop detection and immediate stop on cancel)",
                ),
                io.String.Input(
                    "stream_display",
                    multiline=True,
                    default="",
                    tooltip="Live stream during inference (reasoning + response), updated via WebSocket",
                ),
                io.Autogrow.Input(
                    "images",
                    template=image_template,
                    optional=True,
                    tooltip="Expandable: connect one or more images; each slot accepts a single image or a batch",
                ),
                JSON.Input("messages", optional=True),
            ],
            outputs=[
                io.String.Output(display_name="response"),
                io.String.Output(display_name="reasoning"),
                JSON.Output(display_name="messages"),
                BBOX.Output(display_name="bboxes"),
                io.String.Output(display_name="data"),
            ],
        )

    @classmethod
    def execute(
        cls,
        prompt,
        sys_prefix,
        max_tokens,
        model,
        base_url,
        api_key,
        seed,
        megapixels,
        retry_count,
        stream,
        extract_bbox,
        bbox_type,
        bbox_field,
        bbox_rebase,
        extra_params="",
        stop_token="",
        unload=False,
        strip_images=False,
        stream_display="",
        images: io.Autogrow.Type = None,
        messages="",
    ):
        # api_key is taken only from the node field (no env fallback),
        # so the model list and inference behave the same way
        if not base_url:
            base_url = os.getenv("OPENAI_API_BASE", "http://127.0.0.1:5000/v1/")
        # Parse stop tokens, comma separated
        stop = [t.strip() for t in stop_token.split(",") if t.strip()] if stop_token else []
        # Parse extra API params, merged last so they override node params
        extra = {}
        if extra_params:
            try:
                extra = json.loads(extra_params)
            except Exception:
                print("extra_params is not valid JSON, ignored")
            if not isinstance(extra, dict):
                print("extra_params must be a JSON object, ignored")
                extra = {}
        # Initialize message list, optionally loading previous dialog history
        msg_list = []
        if messages:
            if isinstance(messages, str):
                try:
                    messages = json.loads(messages)
                except Exception:
                    messages = None
            if isinstance(messages, list):
                msg_list.extend(messages)
        if sys_prefix:
            # Replace first system message if present, otherwise prepend
            for m in msg_list:
                if isinstance(m, dict) and m.get("role") == "system":
                    m["content"] = sys_prefix
                    break
            else:
                msg_list.insert(0, {"role": "system", "content": sys_prefix})

        msg_list.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                ],
            }
        )

        new_width = 0
        new_height = 0
        orig_width = 0
        orig_height = 0
        # images: autogrow dict {slot: batch tensor}; each slot accepts a
        # single image or a batch, slots may differ in size
        image_parts = []
        if images:
            max_pixels = int(megapixels * 1_000_000)
            for slot in images.values():
                if slot is None:
                    continue
                for i in range(len(slot)):
                    pil_image = tensor_to_pil(slot, i)
                    # Set width and height from the first image
                    if orig_width == 0 and orig_height == 0:
                        orig_width = pil_image.width
                        orig_height = pil_image.height
                    # Resize if image exceeds the configured megapixels limit
                    if pil_image.width * pil_image.height > max_pixels:
                        scale = (max_pixels / (pil_image.width * pil_image.height)) ** 0.5
                        new_size = (
                            int(pil_image.width * scale),
                            int(pil_image.height * scale),
                        )
                        pil_image = pil_image.resize(new_size, Image.LANCZOS)
                    if new_width == 0 and new_height == 0:
                        new_width = pil_image.width
                        new_height = pil_image.height
                    if pil_image.mode != "RGB":
                        pil_image = pil_image.convert("RGB")
                    buffered = BytesIO()
                    pil_image.save(buffered, format="JPEG", quality=85)
                    base64_image = base64.b64encode(buffered.getvalue()).decode()
                    image_parts.append(
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}",
                                "detail": "high",
                            },
                        }
                    )
        if image_parts:
            # all images go before the text, in slot order
            msg_list[-1]["content"] = image_parts + msg_list[-1]["content"]

        # Live stream updates to the frontend via WebSocket, throttled to 1/s
        stream_cb = None
        send_display = None
        try:
            ctx = get_executing_context() if get_executing_context else None
        except Exception:
            ctx = None
        if ctx is not None:
            state = {"last": 0.0}

            def send_display(text, think):
                display = think + "\n\n" + text if think and text else (text or think)
                try:
                    PromptServer.instance.send_sync(
                        "openai_api_stream",
                        {
                            "node": ctx.node_id,
                            "prompt_id": ctx.prompt_id,
                            "text": display,
                        },
                    )
                except Exception:
                    pass

            def stream_cb(text, think):
                now = time.monotonic()
                if now - state["last"] < 1.0:
                    return
                state["last"] = now
                send_display(text, think)

        # Use the helper to make the request with retry logic and loop detection

        response, think, usage_str = make_llm_request(
            msg_list,
            retry_count=retry_count,
            api_key=api_key,
            base_url=base_url,
            on_stream=stream_cb,
            **({"max_tokens": max_tokens} if max_tokens > -1 else {}),
            **({"stop": stop} if stop else {}),
            stream=stream,
            seed=seed,
            model=model,
            **extra,
        )
        if send_display is not None:
            send_display(response, think)

        # Append the LLM answer to the message history
        msg_list.append(
            {"role": "assistant", "content": [{"type": "text", "text": response}]}
        )

        bbox_list = []
        data_list = []
        if extract_bbox:
            if bbox_rebase > 0:
                bboxes = extract_bbox_from_string(content=response, bbox_field=bbox_field, width=orig_width, height=orig_height, base_width=bbox_rebase, base_height=bbox_rebase, bbox_type=bbox_type)
            else:
                bboxes = extract_bbox_from_string(content=response, bbox_field=bbox_field, width=orig_width, height=orig_height, base_width=new_width, base_height=new_height, bbox_type=bbox_type)
            for bbox in bboxes:
                coords = bbox.get(bbox_field, None)
                bbox_list.append(coords)
                data_list.append(bbox)

        if unload:
            try:
                parsed = urlparse(base_url)
                unload_url = f"{parsed.scheme}://{parsed.netloc}/models/unload"
                headers = {"Content-Type": "application/json"}
                if api_key:
                    headers["Authorization"] = f"Bearer {api_key}"
                requests.post(unload_url, headers=headers, json={"model": model}, timeout=5)
            except Exception:
                pass

        if strip_images:
            cleaned = []
            for m in msg_list:
                content = m.get("content")
                if isinstance(content, list):
                    cleaned.append({**m, "content": [c for c in content if c.get("type") != "image_url"]})
                else:
                    cleaned.append(m)
            msg_list = cleaned

        return io.NodeOutput(
            response.strip(),
            think.strip(),
            msg_list,
            bbox_list,
            json.dumps(data_list, ensure_ascii=False),
            ui=ui.PreviewText(response.strip()),
        )


class OpenAIAPIExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [OpenAIAPINode]
