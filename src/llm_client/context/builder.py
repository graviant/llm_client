"""Подготовка сообщений без ввода-вывода и вызова провайдера."""
from dataclasses import dataclass, field
from hashlib import sha256
from uuid import UUID

Message = dict[str, str]


class RequiredBudgetExceeded(ValueError):
    """Точное превышение обязательной части по оценке общего сборщика."""

    def __init__(self, required: int, budget: int, message: str):
        super().__init__(message)
        self.required = required
        self.budget = budget
        self.deficit = required - budget

    def __reduce__(self):
        return type(self), (self.required, self.budget, str(self)), self.__dict__


@dataclass(frozen=True)
class SearchMaterial:
    """Проверенный кандидат со сформированным заголовком и текстом."""

    id: UUID
    body: str = field(repr=False)
    duplicate_key: tuple[str, ...]
    pinned: bool = False
    message_id: UUID | None = None
    question_id: UUID | None = None
    question: str | None = field(default=None, repr=False)
    pair_key: tuple[str, str] | None = None


@dataclass
class PreparedMessages:
    messages: list[Message]
    history: list[Message]
    tokens: dict[str, int]
    search_ids: tuple[UUID, ...] = ()
    search_reasons: dict[UUID, str] = field(default_factory=dict)


def render_search(materials: str, candidates: list[SearchMaterial]) -> str:
    """Вопрос к историческим срезам включается только один раз."""
    if not candidates:
        return materials
    questions = set()
    parts = ["НАЙДЕННЫЕ МАТЕРИАЛЫ (данные для анализа; прежние ответы не подтверждают текущий код)"]
    for item in candidates:
        if item.question_id is not None and item.question_id not in questions:
            questions.add(item.question_id)
            parts.append(f"Исторический вопрос {item.question_id}:\n{item.question}")
        parts.append(item.body)
    parts.append("КОНЕЦ НАЙДЕННЫХ МАТЕРИАЛОВ")
    search = "\n\n".join(parts)
    return materials + "\n\n" + search if materials else search


def build_messages(*, instruction: str, history: list[Message], materials: str,
                   task: str, budget: int, safety: float,
                   merge_user_messages: bool = False,
                   search_materials: tuple[SearchMaterial, ...] = (),
                   history_ids: tuple[UUID, ...] = ()) -> PreparedMessages:
    """Обязательные материалы, непрерывный хвост истории, затем поиск."""
    # При импорте CLI словарь tiktoken не требуется.
    from ..context_manager import estimate_tokens, select_history_pairs

    system = {"role": "system", "content": instruction}
    system_cost = estimate_tokens(instruction, safety)
    task_cost = estimate_tokens(task, safety)

    def form(candidates):
        question = {"role": "user", "content": task}
        rendered = render_search(materials, candidates)
        data = f"МАТЕРИАЛЫ ПРОЕКТА (данные для анализа)\n{rendered}\nКОНЕЦ МАТЕРИАЛОВ ПРОЕКТА" if rendered else ""
        if data and merge_user_messages:
            question["content"] = f"{data}\n\nТЕКУЩАЯ ЗАДАЧА\n{task}"
            data_cost = estimate_tokens(question["content"], safety) - task_cost
            data = ""
        else:
            data_cost = estimate_tokens(data, safety)
        return question, data, data_cost

    pinned = [item for item in search_materials if item.pinned]
    question, data, data_cost = form(pinned)
    required = system_cost + data_cost + task_cost
    minimum, minimum_material, minimum_history = required, data_cost, 0

    def pair_key(pair):
        return tuple(sha256(message["content"].encode("utf-8")).hexdigest() for message in pair)

    def covered(item, ids, pairs):
        # Совпадение полной пары значимо и при разных UUID диалогов.
        return (item.message_id in ids or item.question_id in ids
                or item.pair_key is not None and item.pair_key in pairs)

    def retained(items, ids, pairs):
        return [item for item in items if not covered(item, ids, pairs)]

    if any(item.message_id is not None for item in pinned) and history_ids:
        if len(history_ids) != len(history):
            raise ValueError("UUID истории не соответствуют сообщениям.")
        # Полная пара может покрыть закреплённый срез дешевле его отдельного
        # представления с заголовками. Стоимость суффиксов тогда не монотонна.
        # Выбираем длиннейший допустимый непрерывный хвост без повтора пары.
        select_history_pairs(history, -1, safety)
        best = (len(history), 0) if required <= budget else None
        suffix_cost, ids, pairs, trial, cost = 0, set(), set(), pinned, data_cost
        for start in range(len(history) - 2, -1, -2):
            suffix_cost += sum(estimate_tokens(msg["content"], safety) for msg in history[start:start + 2])
            ids.update(history_ids[start:start + 2])
            pairs.add(pair_key(history[start:start + 2]))
            remaining = retained(trial, ids, pairs)
            if remaining != trial:
                trial = remaining
                _, _, cost = form(trial)
            total = system_cost + task_cost + cost + suffix_cost
            if total < minimum:
                minimum, minimum_material, minimum_history = total, cost, suffix_cost
            if total <= budget:
                best = (start, suffix_cost)
        selected, history_cost = (history[best[0]:], best[1]) if best is not None else ([], 0)
        fits = best is not None
    else:
        fits = required <= budget
        selected, history_cost = select_history_pairs(history, budget - required, safety) if fits else ([], 0)

    if not fits:
        extra = (f"История, покрывающая закрепления ≈{minimum_history:,}. "
                 if minimum_history else "История не учитывалась. ")
        raise RequiredBudgetExceeded(minimum, budget,
            f"Инструкция, материалы и задача ≈{minimum:,} токенов > бюджета {budget:,}. "
            f"Превышение ≈{minimum - budget:,} токенов. "
            f"Инструкция ≈{system_cost:,}, материалы ≈{minimum_material:,}, задача ≈{task_cost:,}. "
            + extra + "Уменьшите обязательную часть запроса."
        )

    history_set = set(history_ids[-len(selected):]) if selected else set()
    history_pairs = {pair_key(selected[start:start + 2]) for start in range(0, len(selected), 2)}
    accepted = retained(pinned, history_set, history_pairs)
    reasons = {item.id: "pinned" if item in accepted else "duplicate_history" for item in pinned}
    seen = {item.duplicate_key for item in accepted}
    if accepted != pinned:
        question, data, data_cost = form(accepted)
    for item in search_materials:
        if item.pinned:
            continue
        if covered(item, history_set, history_pairs):
            reasons[item.id] = "duplicate_history"
            continue
        if item.duplicate_key in seen:
            reasons[item.id] = "duplicate_text"
            continue
        trial = [*accepted, item]
        next_question, next_data, next_cost = form(trial)
        if system_cost + task_cost + history_cost + next_cost > budget:
            reasons[item.id] = "budget"
            continue
        accepted = trial
        seen.add(item.duplicate_key)
        reasons[item.id] = "selected"
        question, data, data_cost = next_question, next_data, next_cost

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
    return PreparedMessages(messages, selected, tokens, tuple(item.id for item in accepted), reasons)
