import logging
import httpx
from typing import AsyncGenerator
from models import ChatCompletionRequest, ChatCompletionResponse
from adapters.base import BaseAdapter

logger = logging.getLogger(__name__)


class OllamaAdapter(BaseAdapter):
    """Ollama / vLLM / OpenAI-compatible adapter — simply proxies OpenAI-format requests."""

    def _base_url(self) -> str:
        return self.model_config.get("base_url", "http://localhost:11434").rstrip("/")

    def _headers(self) -> dict:
        headers = {"Content-Type": "application/json"}
        api_key = self.model_config.get("api_key")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    async def chat(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        url = f"{self._base_url()}/v1/chat/completions"
        payload = request.model_dump(exclude_none=True)
        payload["model"] = self.model
        payload["stream"] = False

        async with httpx.AsyncClient(timeout=120) as client:
            resp = await client.post(url, json=payload, headers=self._headers())
            if resp.status_code != 200:
                raise RuntimeError(f"Upstream error {resp.status_code}: {resp.text}")
            return ChatCompletionResponse(**resp.json())

    async def chat_stream(self, request: ChatCompletionRequest) -> AsyncGenerator[str, None]:
        url = f"{self._base_url()}/v1/chat/completions"
        payload = request.model_dump(exclude_none=True)
        payload["model"] = self.model
        payload["stream"] = True

        async with httpx.AsyncClient(timeout=120) as client:
            async with client.stream("POST", url, json=payload, headers=self._headers()) as resp:
                if resp.status_code != 200:
                    body = await resp.aread()
                    raise RuntimeError(f"Upstream error {resp.status_code}: {body.decode()}")
                async for line in resp.aiter_lines():
                    if line:
                        yield line + "\n\n"
