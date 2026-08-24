from aiohttp import web

from server import PromptServer

from .nodes import OpenAIAPIExtension

WEB_DIRECTORY = "./web"


async def comfy_entrypoint() -> OpenAIAPIExtension:
    return OpenAIAPIExtension()


@PromptServer.instance.routes.post("/openai_api/models")
async def openai_api_models(request):
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "invalid json body"}, status=400)
    base_url = (data.get("base_url") or "").strip()
    api_key = (data.get("api_key") or "").strip()
    if not base_url:
        return web.json_response({"error": "empty base_url"}, status=400)
    url = base_url if base_url.endswith("/") else base_url + "/"
    url += "models"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        import requests

        r = requests.get(url, headers=headers, timeout=5)
        r.raise_for_status()
        return web.json_response(r.json())
    except Exception as e:
        return web.json_response({"error": str(e)}, status=502)
