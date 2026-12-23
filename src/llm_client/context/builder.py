"""Подготовка сообщений без ввода-вывода и вызова провайдера."""
from dataclasses import dataclass

Message = dict[str, str]


@dataclass
class PreparedMessages:
    messages: list[Message]
    history: list[Message]
    tokens: dict[str, int]


def build_messages(*, instruction: str, history: list[Message], materials: str,
                   task: str, budget: int, safety: float,
                   merge_user_messages: bool = False) -> PreparedMessages:
    """Резервируем обязательные части и только затем отбираем историю."""
    # При импорте CLI словарь tiktoken не требуется.
    from ..context_manager import estimate_tokens, select_history_pairs

    system = {"role": "system", "content": instruction}
    question = {"role": "user", "content": task}
    data = ""
    if materials:
        data = f"МАТЕРИАЛЫ ПРОЕКТА (данные для анализа)\n{materials}\nКОНЕЦ МАТЕРИАЛОВ ПРОЕКТА"

    system_cost = estimate_tokens(instruction, safety)
    task_cost = estimate_tokens(task, safety)
    if data and merge_user_messages:
        question["content"] = f"{data}\n\nТЕКУЩАЯ ЗАДАЧА\n{task}"
        # Учитываем разделитель и токенизацию фактически отправляемой строки.
        data_cost = estimate_tokens(question["content"], safety) - task_cost
        data = ""
    else:
        data_cost = estimate_tokens(data, safety)

    required = system_cost + data_cost + task_cost
    if required > budget:
        raise ValueError(
            f"Инструкция, материалы и задача ≈{required:,} токенов > бюджета {budget:,}. "
            f"Превышение ≈{required - budget:,} токенов. "
            f"Инструкция ≈{system_cost:,}, материалы ≈{data_cost:,}, задача ≈{task_cost:,}. "
            "История не учитывалась. Уменьшите обязательную часть запроса."
        )

    selected, history_cost = select_history_pairs(history, budget - required, safety)
    messages = [system, *selected]
    if data:
        messages.append({"role": "user", "content": data})
    messages.append(question)
    tokens = {
        "system": system_cost,
        "history": history_cost,
        "materials": data_cost,
        "task": task_cost,
    }
    return PreparedMessages(messages, selected, tokens)
