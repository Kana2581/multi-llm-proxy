import json
import logging
import time
import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

import config as cfg
from models import ChatCompletionRequest, ClaudeRequest, GeminiRequest, ResponsesRequest
from router import get_adapter
from converters import from_claude, from_gemini, from_responses

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="AI API Proxy", version="1.0.0")
cfg.load_config("config.yaml")


@app.get("/v1/models")
async def list_models():
    models = cfg.get_config().get("models", {})
    return {
        "object": "list",
        "data": [
            {
                "id": name,
                "object": "model",
                "owned_by": conf.get("provider", "unknown"),
                "created": 0,
            }
            for name, conf in models.items()
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    try:
        adapter = get_adapter(request.model)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    t0 = time.time()
    logger.info("→ openai  %s  stream=%s", request.model, request.stream)

    try:
        if request.stream:
            return StreamingResponse(
                adapter.chat_stream(request),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        else:
            response = await adapter.chat(request)
            logger.info("← %s  %.2fs", request.model, time.time() - t0)
            return response

    except httpx.HTTPStatusError as e:
        logger.error("Upstream HTTP error: %s", e)
        raise HTTPException(status_code=e.response.status_code, detail=str(e))
    except RuntimeError as e:
        logger.error("Adapter error: %s", e)
        raise HTTPException(status_code=502, detail=str(e))
    except Exception as e:
        logger.exception("Unexpected error")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/messages")
async def claude_messages(request: ClaudeRequest):
    """Anthropic Claude /v1/messages-compatible endpoint.

    Accepts a Claude-format request with any model name registered in config.yaml,
    routes it through the appropriate adapter, and returns the response in
    Claude format. Supports streaming via the `stream` field.
    """
    try:
        adapter = get_adapter(request.model)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    openai_req = from_claude.request_to_openai(request)
    t0 = time.time()
    logger.info("→ claude  %s  stream=%s", request.model, request.stream)

    try:
        if request.stream:
            stream = from_claude.stream_to_claude(
                adapter.chat_stream(openai_req),
                model=request.model,
            )
            return StreamingResponse(
                stream,
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        else:
            openai_resp = await adapter.chat(openai_req)
            claude_resp = from_claude.response_to_claude(openai_resp, request.model)
            logger.info("← %s  %.2fs", request.model, time.time() - t0)
            return JSONResponse(content=claude_resp)

    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=e.response.status_code, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e))
    except Exception as e:
        logger.exception("Unexpected error")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/responses")
async def openai_responses(request: ResponsesRequest):
    """OpenAI Responses API-compatible endpoint.

    Accepts a Responses-format request (input/instructions/tools/...) with
    any model registered in config.yaml, routes through the matching adapter,
    and returns the response in Responses format. `previous_response_id` and
    `background` are rejected with 400 (require stateful infrastructure);
    `store`, `include`, and `conversation` are accepted and silently ignored.
    Built-in tools (web_search / file_search / code_interpreter / ...) are
    rejected with 400.
    """
    if request.previous_response_id or request.background:
        raise HTTPException(
            status_code=400,
            detail=("previous_response_id and background are not supported by this proxy "
                    "(it is stateless); store/include/conversation are silently ignored"),
        )

    try:
        adapter = get_adapter(request.model)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    try:
        openai_req = from_responses.request_to_openai(request)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    t0 = time.time()
    logger.info("→ responses %s  stream=%s", request.model, request.stream)

    try:
        if request.stream:
            stream = from_responses.stream_to_responses(
                adapter.chat_stream(openai_req),
                model=request.model,
            )
            return StreamingResponse(
                stream,
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        else:
            openai_resp = await adapter.chat(openai_req)
            resp = from_responses.response_to_responses(openai_resp, request.model)
            logger.info("← %s  %.2fs", request.model, time.time() - t0)
            return JSONResponse(content=resp)

    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=e.response.status_code, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e))
    except Exception as e:
        logger.exception("Unexpected error")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1beta/models/{model_action}")
async def gemini_generate(model_action: str, request: GeminiRequest):
    """Google Gemini :generateContent / :streamGenerateContent compatible endpoint.

    Path encoding: `{model_name}:{action}` where action is `generateContent`
    (non-stream) or `streamGenerateContent` (stream). The model name (the
    portion before the colon) must be registered in config.yaml.
    """
    if ":" not in model_action:
        raise HTTPException(status_code=404, detail="path must be {model}:generateContent or :streamGenerateContent")
    model, action = model_action.rsplit(":", 1)

    if action not in ("generateContent", "streamGenerateContent"):
        raise HTTPException(status_code=404, detail=f"unknown action: {action}")

    stream_mode = action == "streamGenerateContent"

    try:
        adapter = get_adapter(model)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    openai_req = from_gemini.request_to_openai(request, model)
    openai_req.stream = stream_mode
    t0 = time.time()
    logger.info("→ gemini  %s  stream=%s", model, stream_mode)

    try:
        if stream_mode:
            stream = from_gemini.stream_to_gemini(adapter.chat_stream(openai_req))
            return StreamingResponse(
                stream,
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        else:
            openai_resp = await adapter.chat(openai_req)
            gemini_resp = from_gemini.response_to_gemini(openai_resp)
            logger.info("← %s  %.2fs", model, time.time() - t0)
            return JSONResponse(content=gemini_resp)

    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=e.response.status_code, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e))
    except Exception as e:
        logger.exception("Unexpected error")
        raise HTTPException(status_code=500, detail=str(e))


@app.exception_handler(Exception)
async def _global(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={"error": {"message": str(exc), "type": "server_error", "code": 500}},
    )


if __name__ == "__main__":
    port = cfg.get_port()
    logger.info("Starting AI proxy on port %d", port)
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
