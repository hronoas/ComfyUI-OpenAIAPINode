import openai
from comfy import model_management
import json
import re
import time
from PIL import Image
import numpy as np


MIN_STR_SIZE = 50
MIN_REPEATS = 5

class RepeatException(Exception):
    pass

def tensor_to_pil(image_tensor, batch_index=0) -> Image:
    image_tensor = image_tensor[batch_index].unsqueeze(0)
    i = 255.0 * image_tensor.cpu().numpy()
    img = Image.fromarray(np.clip(i, 0, 255).astype(np.uint8).squeeze())
    return img

def find_repeated_pattern_last(s: str):
    """Detect a repeated pattern at the end of a string (checks last 200 chars)."""
    tail = s[-200:]
    n = len(tail)
    if n < MIN_STR_SIZE:
        return False, None, None
    for size in range(n // MIN_REPEATS, 0, -1):
        pattern = tail[-size:]
        repeats = n // size
        if tail[n - repeats * size:n] == pattern * repeats:
            return True, pattern, repeats
    return False, None, None

def format_usage(usage) -> str:
    if usage is None:
        return ""
    return f"prompt_tokens: {usage.prompt_tokens}, completion_tokens: {usage.completion_tokens}"

def make_llm_request(messages, retry_count=1, api_key="", base_url="", on_stream=None, **kwargs):
    """
    Make a request to the LLM with retry logic and loop detection.

    on_stream: optional callback(response, think) called on each streamed chunk
    with accumulated text (throttling is the caller's responsibility).
    """
    err = Exception("No response from LLM")
    client = openai.Client(api_key=api_key, base_url=base_url)
    is_stream = kwargs.get("stream", False)
    for attempt in range(retry_count + 1):
        if model_management.interrupt_processing:
            raise model_management.InterruptProcessingException()
        stream = None
        try:
            create_kwargs = dict(kwargs)
            if is_stream and "stream_options" not in create_kwargs:
                create_kwargs["stream_options"] = {"include_usage": True}
            stream = client.chat.completions.create(
                messages=messages,
                **create_kwargs
            )

            think = ""
            response = ""
            usage = None

            if is_stream:
                line_buffer = ""
                last_check_len = 0

                for chunk in stream:
                    if model_management.interrupt_processing:
                        raise model_management.InterruptProcessingException()

                    if not chunk.choices:
                        if chunk.usage is not None:
                            usage = chunk.usage
                        continue

                    content = chunk.choices[0].delta.content or ""
                    reasoning = chunk.choices[0].delta.model_extra.get('reasoning_content', '') or ""

                    if content:
                        response += content
                        current_text = content
                    elif reasoning:
                        think += reasoning
                        current_text = reasoning
                    else:
                        current_text = ""

                    if current_text:
                        line_buffer += current_text

                        if '\n' in line_buffer:
                            parts = line_buffer.rsplit('\n', 1)
                            if len(parts) == 2:
                                print(parts[0])
                                line_buffer = parts[1]
                        elif len(line_buffer) > 50:
                            print(line_buffer, end="", flush=True)
                            line_buffer = ""

                        current_len = len(response) if content else len(think)
                        if current_len - last_check_len >= 255:
                            repeat, pattern, count = find_repeated_pattern_last(response if content else think)
                            if repeat:
                                raise RepeatException(f"Response loop detected: {count} x '{pattern}'")
                            last_check_len = current_len

                        if on_stream:
                            on_stream(response, think)

                if line_buffer:
                    print(line_buffer)

            else:
                message = stream.choices[0].message
                content = message.content
                if content:
                    print(content)
                    response = content
                think = message.model_extra.get('reasoning_content', '') or ""
                usage = stream.usage

            return response, think, format_usage(usage)

        except RepeatException as e:
            print(str(e))
            return response, think, format_usage(usage)
        except Exception as e:
            err = e
            print(str(e))
            print(f"Retries left: {retry_count - attempt}")

            if hasattr(e, 'status_code') and 400 <= e.status_code < 600:
                break

            if attempt >= retry_count:
                break
            time.sleep(1)
        finally:
            if hasattr(stream, 'response') and stream.response:
                stream.response.close()

    raise err

def extract_bbox_from_string(content: str, bbox_field="bbox_2d", width: int = 0, height: int = 0, base_width = 0, base_height=0, bbox_type="xyxy") -> list[dict]:
    """Parse the LLM answer, extract bounding boxes and scale them to the real image size."""
    results: list[dict] = []

    # Escape bbox_field for safe use in regex pattern
    escaped_field = re.escape(bbox_field)
    pattern = rf'\{{[^}}]*"{escaped_field}"\s*:\s*\[[^\]]+\][^}}]*\}}'
    matches = re.findall(pattern, content, re.MULTILINE)
    for m in matches:
        try:
            parsed = json.loads(m)
            if isinstance(parsed, dict) and bbox_field in parsed:
                results.append(parsed)
        except json.JSONDecodeError:
            continue

    scaled_results = []
    def rebase(val, orig_size, base_size):
        if orig_size > 0 and base_size>0:
            val = (val/base_size)*orig_size
        return val
    def rebase_horizontal(val):
        return int(rebase(val,width,base_width))
    def rebase_vertical(val):
        return int(rebase(val,height,base_height))

    for item in results:
        bbox_2d = item.get(bbox_field, [])
        if len(bbox_2d) == 4:
            if bbox_type=="xywh":
                x = rebase_horizontal(bbox_2d[0])
                y = rebase_vertical(bbox_2d[1])
                w = rebase_horizontal(bbox_2d[2])
                h = rebase_vertical(bbox_2d[3])
            elif bbox_type=="yxwh":
                x = rebase_horizontal(bbox_2d[1])
                y = rebase_vertical(bbox_2d[0])
                w = rebase_horizontal(bbox_2d[2])
                h = rebase_vertical(bbox_2d[3])
            elif bbox_type=="ltrb":
                if not (width>0 and height>0):
                    raise Exception("For ltrb bbox need image")
                x = rebase_horizontal(bbox_2d[0])
                y = rebase_vertical(bbox_2d[1])
                w = width - x - rebase_horizontal(bbox_2d[2])
                h = height - y - rebase_vertical(bbox_2d[3])
            elif bbox_type=="yxyx":
                x = rebase_horizontal(bbox_2d[1])
                y = rebase_vertical(bbox_2d[0])
                w = rebase_horizontal(bbox_2d[3]-bbox_2d[1])
                h = rebase_vertical(bbox_2d[2]-bbox_2d[0])
            else:
                x = rebase_horizontal(bbox_2d[0])
                y = rebase_vertical(bbox_2d[1])
                w = rebase_horizontal(bbox_2d[2]-bbox_2d[0])
                h = rebase_vertical(bbox_2d[3]-bbox_2d[1])

            item[bbox_field] = [x, y, w, h]

        scaled_results.append(item)

    return scaled_results
