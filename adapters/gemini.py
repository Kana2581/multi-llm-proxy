import json
import uuid
import logging
import httpx
from typing import AsyncGenerator
from models import ChatCompletionRequest, ChatCompletionResponse
from adapters.base import BaseAdapter
from converters import to_gemini
from converters.streaming import make_chunk, make_done

logger = logging.getLogger(__name__)

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
FINISH_MAP = {"STOP": "stop", "MAX_TOKENS": "length", "SAFETY": "content_filter", "RECITATION": "stop"}


class GeminiAdapter(BaseAdapter):
    def _params(self) -> dict:
        return {"key": self.model_config["api_key"]}

    async def chat(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        payload = to_gemini.build_request(request, self.model)
        url = f"{GEMINI_BASE}/{self.model}:generateContent"
        async with httpx.AsyncClient(timeout=120) as client:
            resp = await client.post(url, json=payload, params=self._params())
            if resp.status_code != 200:
                raise RuntimeError(f"Gemini API error {resp.status_code}: {resp.text}")
            return to_gemini.parse_response(resp.json(), request.model)

    async def chat_stream(self, request: ChatCompletionRequest) -> AsyncGenerator[str, None]:
        payload = to_gemini.build_request(request, self.model)
        url = f"{GEMINI_BASE}/{self.model}:streamGenerateContent"
        params = {**self._params(), "alt": "sse"}
        chunk_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"

        async with httpx.AsyncClient(timeout=120) as client:
            async with client.stream("POST", url, json=payload, params=params) as resp:
                if resp.status_code != 200:
                    body = await resp.aread()
                    raise RuntimeError(f"Gemini API error {resp.status_code}: {body.decode()}")

                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str:
                        continue
                    try:
                        data = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    candidates = data.get("candidates", [])
                    if not candidates:
                        continue

                    candidate = candidates[0]
                    parts = candidate.get("content", {}).get("parts", [])
                    raw_finish = candidate.get("finishReason")

                    for part in parts:
                        if "text" in part:
                            yield make_chunk(part["text"], model=request.model, chunk_id=chunk_id)
                        elif "functionCall" in part:
                            fc = part["functionCall"]
                            yield make_chunk(
                                None,
                                model=request.model,
                                chunk_id=chunk_id,
                                tool_call_index=0,
                                tool_call_id=f"call_{uuid.uuid4().hex[:8]}",
                                tool_call_name=fc["name"],
                                tool_call_args=json.dumps(fc.get("args", {})),
                            )

                    if raw_finish and raw_finish != "FINISH_REASON_UNSPECIFIED":
                        finish = FINISH_MAP.get(raw_finish, "stop")
                        yield make_chunk(None, finish_reason=finish, model=request.model, chunk_id=chunk_id)

        yield make_done()
