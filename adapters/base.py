from abc import ABC, abstractmethod
from typing import AsyncGenerator
from models import ChatCompletionRequest, ChatCompletionResponse


class BaseAdapter(ABC):
    def __init__(self, model_config: dict):
        self.model_config = model_config
        self.model = model_config["model"]

    @abstractmethod
    async def chat(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        pass

    @abstractmethod
    async def chat_stream(self, request: ChatCompletionRequest) -> AsyncGenerator[str, None]:
        pass
