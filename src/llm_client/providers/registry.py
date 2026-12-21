"""provider: из models.yaml → класс провайдера."""
from __future__ import annotations

from llm_client.providers.base import Provider
from llm_client.providers.openai_compat import OpenAICompatProvider
from llm_client.settings.profiles import ModelProfile

PROVIDERS = {"openai_compat": OpenAICompatProvider}


def create_provider(profile: ModelProfile) -> Provider:
    try:
        cls = PROVIDERS[profile.provider]
    except KeyError:
        raise ValueError(f"{profile.name}: неизвестный provider {profile.provider}. "
                         f"Доступны: {list(PROVIDERS)}") from None
    return cls(profile)
