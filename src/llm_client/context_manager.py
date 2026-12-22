try:
    import tiktoken
    TOKENIZER = "cl100k_base"
    _enc = tiktoken.get_encoding(TOKENIZER)
    def _count(text: str) -> int:
        return len(_enc.encode_ordinary(text))  # маркеры токенизатора в коде являются текстом
except ImportError:
    TOKENIZER = "chars_div_4"
    def _count(text: str) -> int:
        return len(text) // 4

def estimate_tokens(text: str, safety: float) -> int:
    """Оценка с коэффициентом безопасности профиля модели."""
    return int(_count(text or "") * safety)

def trim_history(messages: list, budget: int, safety: float) -> list:
    """System + свежие сообщения <= budget. Последнее — всегда."""
    if len(messages) <= 1:
        return list(messages)
    system, body = messages[0], messages[1:]
    kept, total = [body[-1]], estimate_tokens(body[-1]["content"], safety)
    for msg in reversed(body[:-1]):
        cost = estimate_tokens(msg["content"], safety)
        if total + cost > budget:
            break
        kept.append(msg)
        total += cost
    kept.reverse()
    while len(kept) > 1 and kept[0]["role"] == "assistant":
        kept.pop(0)
    return [system] + kept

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
