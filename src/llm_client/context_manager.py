from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from importlib.metadata import version
import os
from pathlib import Path
import tempfile
from threading import Lock


def _cached_cl100k() -> bool:
    """Не запускаем загрузчик tiktoken при отсутствии локального словаря."""
    directory = os.environ.get("TIKTOKEN_CACHE_DIR", os.environ.get("DATA_GYM_CACHE_DIR"))
    if directory is None:
        directory = Path(tempfile.gettempdir()) / "data-gym-cache"
    if not directory:
        return False
    # Имя файла и контрольная сумма штатного словаря tiktoken cl100k_base.
    path = Path(directory) / "9b5ad71b2ce5302211f9c61530b329a4922fc6a4"
    try:
        return sha256(path.read_bytes()).hexdigest() == (
            "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7")
    except OSError:
        return False


try:
    import tiktoken
    TOKENIZER = "cl100k_base"
    TOKENIZER_VERSION = version("tiktoken")
    _enc = tiktoken.get_encoding(TOKENIZER) if _cached_cl100k() else None

    def _count(text: str) -> int:
        global _enc
        if _enc is None:
            # Сохраняем прежнюю ленивую инициализацию для одиночных запросов.
            _enc = tiktoken.get_encoding(TOKENIZER)
        return len(_enc.encode_ordinary(text))  # маркеры токенизатора в коде являются текстом
except ImportError:
    TOKENIZER = "chars_div_4"
    TOKENIZER_VERSION = "1"
    def _count(text: str) -> int:
        return len(text) // 4


def require_local_tokenizer(name: str | None):
    """Цепочка и её предпросмотр не скачивают недостающий словарь."""
    global _enc
    name = name or TOKENIZER
    if name == "utf8_bytes":
        return
    if name != TOKENIZER:
        raise ValueError("Токенизатор недоступен.")
    if name == "cl100k_base" and _enc is None:
        if not _cached_cl100k():
            raise ValueError("Для цепочки требуется локальный словарь cl100k_base в кеше tiktoken.")
        _enc = tiktoken.get_encoding(name)


_active_tokenizer = ContextVar("llmc_tokenizer", default=None)


@contextmanager
def use_tokenizer(name: str | None):
    """У каждого запроса свой счётчик, в том числе во вложенных вызовах."""
    if name not in (None, TOKENIZER, "utf8_bytes"):
        raise ValueError("Токенизатор недоступен.")
    token = _active_tokenizer.set(name)
    try:
        yield
    finally:
        _active_tokenizer.reset(token)


_CACHE_LIMIT = 2048
_token_cache: OrderedDict[tuple[str, str, bytes], int] = OrderedDict()
_cache_lock = Lock()


def _cached_count(text: str) -> int:
    name = _active_tokenizer.get() or TOKENIZER
    raw = text.encode("utf-8", "surrogatepass")
    key = name, "1" if name == "utf8_bytes" else TOKENIZER_VERSION, sha256(raw).digest()
    with _cache_lock:
        if key in _token_cache:
            _token_cache.move_to_end(key)
            return _token_cache[key]
    # Долгая токенизация не задерживает другие потоки, исходный текст не сохраняем.
    count = len(raw) if name == "utf8_bytes" else _count(text)
    with _cache_lock:
        _token_cache[key] = count
        _token_cache.move_to_end(key)
        if len(_token_cache) > _CACHE_LIMIT:
            _token_cache.popitem(last=False)
    return count


def estimate_tokens(text: str, safety: float) -> int:
    """Оценка с коэффициентом безопасности профиля модели."""
    return int(_cached_count(text or "") * safety)


def select_history_pairs(history: list, budget: int, safety: float) -> tuple[list, int]:
    """Последние полные пары и их стоимость после вычета обязательных разделов."""
    if len(history) % 2 or any(
        item["role"] != ("user" if i % 2 == 0 else "assistant")
        for i, item in enumerate(history)
    ):
        raise ValueError("Нарушен порядок сообщений истории. Ожидаются пары user/assistant.")

    start = len(history)
    total = 0
    while start >= 2:
        question, answer = history[start - 2:start]
        cost = estimate_tokens(question["content"], safety) + estimate_tokens(answer["content"], safety)
        if total + cost > budget:
            break
        total += cost
        start -= 2
    return history[start:], total


def trim_history(messages: list, budget: int, safety: float) -> list:
    """Совместимый вызов для списка с инструкцией и последним вопросом."""
    if len(messages) <= 1:
        return list(messages)
    remaining = budget - estimate_tokens(messages[-1]["content"], safety)
    selected, _ = select_history_pairs(messages[1:-1], remaining, safety)
    return [messages[0], *selected, messages[-1]]


def check_materials(materials: str, budget: int, safety: float):
    """Материалы обязаны влезть ЦЕЛИКОМ, иначе — понятная ошибка,
    а не молчаливое усечение посреди модуля."""
    cost = estimate_tokens(materials, safety)
    if cost > budget:
        raise ValueError(
            f"Материалы ≈{cost:,} токенов > бюджета {budget:,}. "
            f"Разбейте задачу на части или укажите файлы точнее."
        )
    return cost
