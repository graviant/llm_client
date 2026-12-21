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
    from ..context_manager import estimate_tokens, trim_history

    if len(history) % 2 or any(
        item["role"] != ("user" if i % 2 == 0 else "assistant")
        for i, item in enumerate(history)
    ):
        raise ValueError("Нарушен порядок сообщений истории. Ожидаются пары user/assistant.")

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
            f"Превышение ≈{required - budget:,} токенов. Уменьшите набор файлов или текст задачи."
        )

    # trim_history сам учитывает последнее сообщение. Отдельный блок материалов
    # не входит в историю и не может исчезнуть при её сокращении.
    reserved = system_cost + (data_cost if data else 0)
    selected = trim_history([system, *history, question], budget - reserved, safety)[1:-1]
    messages = [system, *selected]
    if data:
        messages.append({"role": "user", "content": data})
    messages.append(question)
    tokens = {
        "system": system_cost,
        "history": sum(estimate_tokens(m["content"], safety) for m in selected),
        "materials": data_cost,
        "task": task_cost,
    }
    return PreparedMessages(messages, selected, tokens)
