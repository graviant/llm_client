from collections import OrderedDict
from hashlib import sha256
from importlib.metadata import version
from threading import Lock

try:
    import tiktoken
    TOKENIZER = "cl100k_base"
    TOKENIZER_VERSION = version("tiktoken")
    _enc = tiktoken.get_encoding(TOKENIZER)
    def _count(text: str) -> int:
        return len(_enc.encode_ordinary(text))  # маркеры токенизатора в коде являются текстом
except ImportError:
    TOKENIZER = "chars_div_4"
    TOKENIZER_VERSION = "1"
    def _count(text: str) -> int:
        return len(text) // 4


_CACHE_LIMIT = 2048
_token_cache: OrderedDict[tuple[str, str, bytes], int] = OrderedDict()
_cache_lock = Lock()


def _cached_count(text: str) -> int:
    key = TOKENIZER, TOKENIZER_VERSION, sha256(text.encode("utf-8", "surrogatepass")).digest()
    with _cache_lock:
        if key in _token_cache:
            _token_cache.move_to_end(key)
            return _token_cache[key]
    # Долгая токенизация не задерживает другие потоки, исходный текст не сохраняем.
    count = _count(text)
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
