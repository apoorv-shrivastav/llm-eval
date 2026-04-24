from llm_eval.providers.base import Provider, Completion
from llm_eval.providers.openai_provider import OpenAIProvider
from llm_eval.providers.anthropic_provider import AnthropicProvider
from llm_eval.providers.local_provider import LocalProvider

__all__ = [
    "Provider",
    "Completion",
    "OpenAIProvider",
    "AnthropicProvider",
    "LocalProvider",
    "get_provider",
]


def get_provider(provider: str, model: str, **kwargs) -> Provider:
    if provider == "openai":
        return OpenAIProvider(model=model, **kwargs)
    if provider == "anthropic":
        return AnthropicProvider(model=model, **kwargs)
    if provider in ("local", "mock"):
        return LocalProvider(model=model, **kwargs)
    raise ValueError(f"Unknown provider: {provider}")
