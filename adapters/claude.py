import json
import uuid
import logging
import httpx
from typing import AsyncGenerator
from models import ChatCompletionRequest, ChatCompletionResponse
from adapters.base import BaseAdapter
from converters import to_claude
from converters.streaming import make_chunk, make_done

logger = logging.getLogger(__name__)

ANTHROPIC_VERSION = "2023-06-01"


class ClaudeAdapter(BaseAdapter):
    def _api_url(self) -> str:
        base = self.model_config.get("base_url", "https://api.anthropic.com").rstrip("/")
        return f"{base}/v1/messages"

    def _headers(self) -> dict:
        headers = {"anthropic-version": ANTHROPIC_VERSION, "content-type": "application/json"}
        auth_token = self.model_config.get("auth_token")
        if auth_token:
            headers["Authorization"] = f"Bearer {auth_token}"
        else:
            headers["x-api-key"] = self.model_config["api_key"]
        return headers

    async def chat(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        payload = to_claude.build_request(request, self.model)
        async with httpx.AsyncClient(timeout=120) as client:
            resp = await client.post(self._api_url(), json=payload, headers=self._headers())
            if resp.status_code != 200:
                raise RuntimeError(f"Claude API error {resp.status_code}: {resp.text}")
            return to_claude.parse_response(resp.json(), request.model)

    async def chat_stream(self, request: ChatCompletionRequest) -> AsyncGenerator[str, None]:
        payload = to_claude.build_request(request, self.model)
        payload["stream"] = True
        chunk_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"

        async with httpx.AsyncClient(timeout=120) as client:
            async with client.stream("POST", self._api_url(), json=payload, headers=self._headers()) as resp:
                if resp.status_code != 200:
                    body = await resp.aread()
                    raise RuntimeError(f"Claude API error {resp.status_code}: {body.decode()}")

                event_type: str = ""
                async for line in resp.aiter_lines():
                    line = line.strip()
                    if line.startswith("event:"):
                        event_type = line[6:].strip()
                    elif line.startswith("data:"):
                        data_str = line[5:].strip()
                        if not data_str:
                            continue
                        try:
                            data = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        if event_type == "content_block_delta":
                            delta = data.get("delta", {})
                            if delta.get("type") == "text_delta":
                                yield make_chunk(delta.get("text", ""), model=request.model, chunk_id=chunk_id)
                            elif delta.get("type") == "input_json_delta":
                                # Tool call argument streaming — send as tool_calls delta
                                index = data.get("index", 0)
                                yield make_chunk(
                                    None,
                                    model=request.model,
                                    chunk_id=chunk_id,
                                    tool_call_index=index,
                                    tool_call_args=delta.get("partial_json", ""),
                                )

                        elif event_type == "content_block_start":
                            block = data.get("content_block", {})
                            if block.get("type") == "tool_use":
                                index = data.get("index", 0)
                                yield make_chunk(
                                    None,
                                    model=request.model,
                                    chunk_id=chunk_id,
                                    tool_call_index=index,
                                    tool_call_id=block.get("id", f"call_{uuid.uuid4().hex[:8]}"),
                                    tool_call_name=block.get("name", ""),
                                    tool_call_args="",
                                )

                        elif event_type == "message_delta":
                            stop_reason = data.get("delta", {}).get("stop_reason")
                            if stop_reason:
                                finish = "tool_calls" if stop_reason == "tool_use" else "stop"
                                yield make_chunk(None, finish_reason=finish, model=request.model, chunk_id=chunk_id)

        yield make_done()
