"""provider: из models.yaml → класс провайдера."""
from __future__ import annotations

from llm_client.providers.base import Provider, TransportCapabilities
from llm_client.providers.openai_compat import OpenAICompatProvider
from llm_client.providers.gemini_native import GeminiProvider
from llm_client.settings.profiles import ModelProfile

PROVIDERS = {"openai_compat": OpenAICompatProvider, "gemini_native": GeminiProvider}


def _provider_class(profile: ModelProfile):
    try:
        return PROVIDERS[profile.provider]
    except KeyError:
        raise ValueError(f"{profile.name}: неизвестный provider {profile.provider}. "
                         f"Доступны: {list(PROVIDERS)}") from None


def create_provider(profile: ModelProfile) -> Provider:
    return _provider_class(profile)(profile)


def generation_parameters(profile: ModelProfile, stream: bool, overrides: dict) -> dict:
    return _provider_class(profile).generation_parameters(profile, stream, overrides)


def transport_capabilities(profile: ModelProfile, *, stream: bool = False) -> TransportCapabilities:
    """Проверка по данным профиля без ключей, создания SDK и пробного запроса."""
    adapter = _provider_class(profile)
    adapter.generation_parameters(profile, stream, {})
    if adapter not in (OpenAICompatProvider, GeminiProvider):
        return TransportCapabilities()
    return TransportCapabilities(
        stream=stream, final_usage=True,
        request_stream_usage=stream and adapter is OpenAICompatProvider and profile.capabilities.stream_usage,
    )
