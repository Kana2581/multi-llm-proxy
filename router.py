from config import get_model_config
from adapters.base import BaseAdapter
from adapters.claude import ClaudeAdapter
from adapters.gemini import GeminiAdapter
from adapters.ollama import OllamaAdapter

_PROVIDER_MAP = {
    "claude": ClaudeAdapter,
    "gemini": GeminiAdapter,
    "ollama": OllamaAdapter,
    "vllm": OllamaAdapter,    # vLLM also uses OpenAI-compatible format
    "openai": OllamaAdapter,  # Any OpenAI-compatible endpoint with API key
}


def get_adapter(model_name: str) -> BaseAdapter:
    model_config = get_model_config(model_name)
    if model_config is None:
        raise ValueError(f"Model '{model_name}' not found in config.yaml")

    provider = model_config.get("provider")
    adapter_cls = _PROVIDER_MAP.get(provider)
    if adapter_cls is None:
        raise ValueError(f"Unknown provider '{provider}' for model '{model_name}'")

    return adapter_cls(model_config)
