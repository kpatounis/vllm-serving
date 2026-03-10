

import logging
import os

import httpx
from fastapi import FastAPI, Request, Response

# ── Config ────────────────────────────────────────────────────────────────────
VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://vllm-base:8001")
VLLM_LORA_URL = os.getenv("VLLM_LORA_URL", "http://vllm-lora:8002")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("gateway")

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(title="LLM Gateway", version="1.0.0")

# One shared async HTTP client — reuses connections instead of opening a new
# one for every request (connection pooling)
client = httpx.AsyncClient(
    timeout=httpx.Timeout(600.0, connect=10.0),
)


# ── Shutdown ──────────────────────────────────────────────────────────────────
@app.on_event("shutdown")
async def shutdown():
    # Cleanly close all open connections when the container stops
    await client.aclose()


# ── Health ────────────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {"status": "ok"}


# ── Core proxy function ───────────────────────────────────────────────────────
async def proxy(request: Request, target_url: str, model_label: str) -> Response:
    # Read the full request body (the JSON payload from the client)
    body = await request.body()

    # Copy headers from the incoming request to forward to vLLM
    # Strip "host" (httpx sets it automatically) and "content-length"
    # (may change if body is re-encoded)
    headers = {
        key: value
        for key, value in request.headers.items()
        if key.lower() not in ("host", "content-length")
    }

    logger.info("→ %s  %s  (%d bytes)", model_label.upper(), target_url, len(body))

    # Forward the request to vLLM and wait for the full response
    resp = await client.request(
        method=request.method,
        url=target_url,
        headers=headers,
        content=body,
    )

    logger.info("← %s  status=%d  %d bytes", model_label.upper(), resp.status_code, len(resp.content))

    # Return vLLM's response back to the client as-is
    return Response(
        content=resp.content,
        status_code=resp.status_code,
        media_type=resp.headers.get("content-type", "application/json"),
    )


# ── Routes ────────────────────────────────────────────────────────────────────

@app.api_route("/base/{path:path}", methods=["GET", "POST"])
async def route_base(request: Request, path: str):
    target = f"{VLLM_BASE_URL}/v1/{path}"
    return await proxy(request, target, model_label="base")


@app.api_route("/lora/{path:path}", methods=["GET", "POST"])
async def route_lora(request: Request, path: str):
    target = f"{VLLM_LORA_URL}/v1/{path}"
    return await proxy(request, target, model_label="lora")