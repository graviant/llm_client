"""Проверяемый контракт эмбеддингов. Без выбора модели по умолчанию и переключения API."""
from __future__ import annotations

import base64
import binascii
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, fields
from hashlib import sha256
from http.client import HTTPConnection, HTTPException, HTTPSConnection
import json
import os
from pathlib import Path
import re
from typing import Protocol
from urllib.parse import urlsplit

from .file_policy import FileBlocked, FilePolicy
from .settings.profiles import MODELS_YAML, _read


class EmbeddingError(ValueError):
    """Диагностика без исходных текстов, ключей и тела ответа сервера."""


_LOCAL = {"localhost", "127.0.0.1", "::1"}
_LIMIT = 16 * 1024 * 1024
_PPLX_MODEL = "pplx-embed-v2-context-0.6b"
_PPLX_BASE = "https://api.perplexity.ai/v1"


def _address(value: str):
    if (not isinstance(value, str) or not value.isascii()
            or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in value)
            or any(c in value for c in "\\@?#%")):
        raise EmbeddingError("Недопустимый адрес эмбеддингов.")
    try:
        parsed = urlsplit(value)
        host, port = parsed.hostname, parsed.port
    except ValueError:
        raise EmbeddingError("Недопустимый адрес эмбеддингов.") from None
    if (not host or parsed.scheme not in ("http", "https") or port == 0
            or not re.fullmatch(r"(?:[a-zA-Z0-9.-]+|\[::1\])(?::[0-9]+)?", parsed.netloc)
            or ".." in host or host.endswith(".")
            or not re.fullmatch(r"[/a-zA-Z0-9_.~-]*", parsed.path)
            or any(part in (".", "..") for part in parsed.path.split("/"))):
        raise EmbeddingError("Проверьте адрес, порт и путь сервера эмбеддингов.")
    return parsed


@dataclass(frozen=True)
class EmbeddingProfile:
    name: str
    provider: str
    model: str
    base_url: str
    dimension: int
    revision: str = "1"
    api_key_env: str | None = None
    allow_external_embeddings: bool = False
    timeout: int = 30
    batch_size: int = 32
    send_dimensions: bool = False
    # Исчезновение ранее прочитанной записи не означает разрешение
    # использовать профиль как внедрённый программно без конфигурации.
    _configured: bool = field(default=False, init=False, repr=False, compare=False)

    @property
    def is_local(self) -> bool:
        return _address(self.base_url).hostname in _LOCAL

    def validate(self) -> None:
        if self.provider not in ("openai_compat", "gemini_native", "perplexity"):
            raise EmbeddingError("Неизвестный провайдер эмбеддингов.")
        for value in (self.name, self.model, self.revision):
            if not isinstance(value, str) or not value.strip() or value != value.strip():
                raise EmbeddingError("Нужны имя, модель и строковая ревизия эмбеддингов.")
        if self.provider == "gemini_native" and not re.fullmatch(r"[a-zA-Z0-9_][\w.-]*", self.model, re.ASCII):
            raise EmbeddingError("Укажите идентификатор модели Gemini без префикса models/.")
        for value, maximum in ((self.dimension, 65536), (self.timeout, 3600), (self.batch_size, 2048)):
            if type(value) is not int or not 1 <= value <= maximum:
                raise EmbeddingError("Недопустимая размерность, тайм-аут или размер пакета.")
        if type(self.allow_external_embeddings) is not bool or type(self.send_dimensions) is not bool:
            raise EmbeddingError("Флаги эмбеддингов должны быть логическими.")
        if self.api_key_env is not None and (
            not isinstance(self.api_key_env, str) or not re.fullmatch(r"[A-Za-z_]\w*", self.api_key_env, re.ASCII)
        ):
            raise EmbeddingError("Нужно имя переменной окружения, а не ключ.")
        parsed = _address(self.base_url)
        if self.provider == "perplexity":
            if self.base_url not in (_PPLX_BASE, _PPLX_BASE + "/") or not self.api_key_env:
                raise EmbeddingError("Для Perplexity нужны штатный адрес API и имя переменной ключа.")
            if self.model != _PPLX_MODEL or self.dimension != 1024 or self.send_dimensions:
                raise EmbeddingError("Для этой модели Perplexity требуется фиксированный размер 1024.")
            if self.batch_size > 512:
                raise EmbeddingError("Perplexity допускает не более 512 текстов в пакете.")
        if not self.is_local:
            if not self.allow_external_embeddings:
                raise EmbeddingError("Внешние эмбеддинги требуют allow_external_embeddings: true.")
            if parsed.scheme != "https":
                raise EmbeddingError("Для внешней векторизации требуется HTTPS.")

    @property
    def space_id(self) -> str:
        self.validate()
        settings = [self.provider, self.base_url.rstrip("/"), self.model, self.revision,
                    self.dimension, self.send_dimensions, "cosine-f32-v1",
                    "retrieval_document/query" if self.provider == "gemini_native" else "input"]
        if self.provider == "perplexity":
            settings[-1] = "document/query:base64_int8:v2"
        return sha256(json.dumps(settings, separators=(",", ":")).encode("utf8")).hexdigest()


class EmbeddingProvider(Protocol):
    @property
    def profile(self) -> EmbeddingProfile: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def list_embedding_profiles(path: Path = MODELS_YAML) -> list[str]:
    return list(_read(Path(path)).get("embedding_profiles", {}))


def load_embedding_profile(name: str, path: Path = MODELS_YAML) -> EmbeddingProfile:
    rows = _read(Path(path)).get("embedding_profiles", {})
    if not isinstance(name, str) or name not in rows:
        raise EmbeddingError("Неизвестный профиль эмбеддингов.")
    raw = rows[name]
    if set(raw) - {f.name for f in fields(EmbeddingProfile) if f.init and f.name != "name"}:
        raise EmbeddingError("Неизвестное поле в профиле эмбеддингов.")
    try:
        profile = EmbeddingProfile(name=name, **raw)
    except TypeError:
        raise EmbeddingError("Неполный профиль эмбеддингов.") from None
    profile.validate()
    object.__setattr__(profile, "_configured", True)
    return profile


Transport = Callable[[str, dict[str, str], dict, int], dict]


def _post(url: str, headers: dict[str, str], data: dict, timeout: int) -> dict:
    # Профиль и путь проверены до добавления фиксированного суффикса.
    # Прямое соединение: системные прокси и автоматические редиректы не используются.
    address = urlsplit(url)
    connection = HTTPSConnection if address.scheme == "https" else HTTPConnection
    host = address.hostname
    if host == "localhost" and address.scheme == "http":
        host = "127.0.0.1"
    client = connection(host, address.port, timeout=timeout)
    try:
        body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
        if len(body) > _LIMIT:
            raise EmbeddingError("Уменьшите размер пакета эмбеддингов.")
        client.request("POST", address.path, body, headers)
        with client.getresponse() as response:
            if response.status != 200:
                raise EmbeddingError(f"Провайдер эмбеддингов вернул HTTP {response.status}.")
            raw = response.read(_LIMIT + 1)
            if len(raw) > _LIMIT:
                raise EmbeddingError("Превышен размер ответа провайдера.")
            return json.loads(raw)
    finally:
        client.close()


def _vector(values, dimension: int) -> list[float]:
    if not isinstance(values, list) or len(values) != dimension:
        raise EmbeddingError("Ответ не соответствует размерности профиля.")
    if any(type(v) not in (int, float) or not -3.402823466e38 <= v <= 3.402823466e38 for v in values):
        raise EmbeddingError("Ожидались конечные значения float32.")
    if not any(abs(v) >= 1.401298464e-45 for v in values):
        raise EmbeddingError("Нулевой вектор непригоден для косинусного поиска.")
    return [float(v) for v in values]


class _Adapter:
    kind: str

    def __init__(self, profile: EmbeddingProfile, *, transport: Transport | None = None):
        profile.validate()
        if profile.provider != self.kind:
            raise EmbeddingError("Адаптер не соответствует профилю.")
        self._profile = profile
        self._transport = transport if transport is not None else _post

    @property
    def profile(self):
        return self._profile

    def _request(self, suffix, payload):
        p = self.profile
        p.validate()
        if p.provider != self.kind:
            raise EmbeddingError("Изменился тип провайдера.")
        headers = {"Content-Type": "application/json"}
        if p.model == "replace-with-your-embedding-model":
            raise EmbeddingError("Задайте реальную модель и её размерность вместо примера.")
        if p.api_key_env:
            key = os.getenv(p.api_key_env)
            if not key or not key.strip() or not key.isascii() or not key.isprintable():
                raise EmbeddingError("Недоступен ключ профиля эмбеддингов.")
            if self.kind == "gemini_native":
                headers["x-goog-api-key"] = key
            else:
                headers["Authorization"] = "Bearer " + key
        try:
            result = self._transport(p.base_url.rstrip("/") + suffix, headers, payload, p.timeout)
        except EmbeddingError:
            raise
        except (OSError, HTTPException, ValueError, RecursionError):
            raise EmbeddingError("Провайдер эмбеддингов недоступен или вернул неверный ответ.") from None
        if not isinstance(result, dict) or "error" in result:
            raise EmbeddingError("Ошибка формата ответа сервера эмбеддингов.")
        return result

    def _checked(self, texts):
        self.profile.validate()
        if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
            raise EmbeddingError("Нужна последовательность текстов.")
        snapshot = tuple(texts)
        policy = FilePolicy(self.profile.api_key_env)
        for text in snapshot:
            if not isinstance(text, str) or not text.strip():
                raise EmbeddingError("Пустой или некорректный вход эмбеддингов.")
            try:
                policy.check_text(text, "векторизация")
            except FileBlocked:
                raise EmbeddingError("Векторизация закрытого текста запрещена.") from None
        return snapshot

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._encode(self._checked(texts), query=False)

    def embed_query(self, text: str) -> list[float]:
        return self._encode(self._checked([text]), query=True)[0]

    def _encode(self, texts: tuple[str, ...], *, query: bool) -> list[list[float]]:
        raise NotImplementedError


class OpenAICompatEmbeddingProvider(_Adapter):
    """base_url включает версию API, например http://127.0.0.1:8080/v1."""
    kind = "openai_compat"

    def _encode(self, texts, *, query):
        p = self.profile
        result = []
        for start in range(0, len(texts), p.batch_size):
            batch = list(texts[start:start + p.batch_size])
            payload = {"model": p.model, "input": batch}
            if p.send_dimensions:
                payload["dimensions"] = p.dimension
            rows = self._request("/embeddings", payload).get("data")
            if not isinstance(rows, list) or len(rows) != len(batch):
                raise EmbeddingError("Сервер вернул не все эмбеддинги.")
            ordered = {}
            for row in rows:
                idx = row.get("index") if isinstance(row, dict) else None
                if type(idx) is not int or not 0 <= idx < len(batch) or idx in ordered:
                    raise EmbeddingError("Нарушена нумерация эмбеддингов.")
                ordered[idx] = _vector(row.get("embedding"), p.dimension)
            result.extend(ordered[i] for i in range(len(batch)))
        return result


class PerplexityEmbeddingProvider(_Adapter):
    """Один вектор на текст. Модель v2 возвращает знаковые байты, не числа JSON."""
    kind = "perplexity"

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        """Пакет независимых запросов, без переключения в режим документа."""
        return self._encode(self._checked(texts), query=True)

    @staticmethod
    def _decode(value, dimension):
        if not isinstance(value, str) or len(value) != 4 * ((dimension + 2) // 3):
            raise EmbeddingError("Неверный размер ответа Perplexity.")
        try:
            raw = base64.b64decode(value, validate=True)
        except (ValueError, binascii.Error):
            raise EmbeddingError("Неверный формат base64_int8 в ответе Perplexity.") from None
        if len(raw) != dimension or base64.b64encode(raw).decode("ascii") != value:
            raise EmbeddingError("Неверный формат или размер вектора Perplexity.")
        return _vector(list(memoryview(raw).cast("b")), dimension)

    def _encode(self, texts, *, query):
        p = self.profile
        vectors = []
        for start in range(0, len(texts), p.batch_size):
            batch = list(texts[start:start + p.batch_size])
            result = self._request("/embeddings", {
                "model": p.model, "input": batch, "encoding_format": "base64_int8",
                "input_type": "query" if query else "document",
            })
            rows = result.get("data")
            if result.get("model") != p.model or not isinstance(rows, list) or len(rows) != len(batch):
                raise EmbeddingError("Не совпадает модель или число векторов Perplexity.")
            ordered = {}
            for row in rows:
                idx = row.get("index") if isinstance(row, dict) else None
                if type(idx) is not int or not 0 <= idx < len(batch) or idx in ordered:
                    raise EmbeddingError("Нарушена нумерация векторов Perplexity.")
                ordered[idx] = self._decode(row.get("embedding"), p.dimension)
            vectors.extend(ordered[i] for i in range(len(batch)))
        return vectors


class GeminiNativeEmbeddingProvider(_Adapter):
    """Нативный embedContent различает задачи документа и запроса."""
    kind = "gemini_native"

    def _encode(self, texts, *, query):
        p = self.profile
        result = []
        for text in texts:
            data = {"model": "models/" + p.model, "content": {"parts": [{"text": text}]},
                    "taskType": "RETRIEVAL_QUERY" if query else "RETRIEVAL_DOCUMENT",
                    "outputDimensionality": p.dimension}
            row = self._request(f"/models/{p.model}:embedContent", data).get("embedding")
            if not isinstance(row, dict):
                raise EmbeddingError("В ответе Gemini отсутствует эмбеддинг.")
            result.append(_vector(row.get("values"), p.dimension))
        return result


def create_embedding_provider(profile: EmbeddingProfile, *, transport: Transport | None = None) -> EmbeddingProvider:
    profile.validate()
    adapter = {"gemini_native": GeminiNativeEmbeddingProvider,
               "perplexity": PerplexityEmbeddingProvider,
               "openai_compat": OpenAICompatEmbeddingProvider}[profile.provider]
    return adapter(profile, transport=transport)
