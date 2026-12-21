import json
from pathlib import Path

try:
    import tiktoken
    _enc = tiktoken.get_encoding("cl100k_base")
    def _count(text: str) -> int:
        return len(_enc.encode(text))
except ImportError:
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

# def save_session(path: Path, messages: list):
#     tmp = path.with_suffix(".tmp")
#     tmp.write_text(json.dumps(messages, ensure_ascii=False, indent=2), encoding="utf-8")
#     tmp.replace(path)  # атомарно

# def load_session(path: Path, system_prompt: str) -> list:
#     if path.exists():
#         try:
#             messages = json.loads(path.read_text(encoding="utf-8"))
#         except json.JSONDecodeError:
#             print("[warn] сессия повреждена — начинаю новую")
#             return [{"role": "system", "content": system_prompt}]
#         while messages and messages[-1].get("role") == "user":
#             messages.pop()  # повисший запрос без ответа
#         if messages and messages[0].get("role") == "system":
#             messages[0]["content"] = system_prompt
#         else:
#             messages.insert(0, {"role": "system", "content": system_prompt})
#         return messages
#     return [{"role": "system", "content": system_prompt}]