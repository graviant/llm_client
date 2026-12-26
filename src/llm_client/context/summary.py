"""Локальное сжатие проверенного префикса диалога без вызовов провайдера."""
from dataclasses import dataclass, field
from hashlib import sha256
import re
from uuid import UUID


@dataclass(frozen=True)
class HistorySummary:
    summary_text: str = field(repr=False)
    covered_message_ids: tuple[UUID, ...] = ()
    covered_pair_keys: tuple[tuple[str, str], ...] = ()
    source_hashes: tuple[tuple[str, str], ...] = ()
    last_sequence_number: int = 0
    version: str = "summary-3"
    project_id: UUID | None = None
    session_id: UUID | None = None
    revision: int | None = None

    @property
    def is_empty(self):
        return not self.summary_text.strip()


def pair_key(user_msg: dict, assistant_msg: dict) -> tuple[str, str]:
    return (sha256(user_msg["content"].encode()).hexdigest(),
            sha256(assistant_msg["content"].encode()).hexdigest())


def _keys(messages):
    if len(messages) % 2 or any(m["role"] != ("user", "assistant")[i % 2]
                                for i, m in enumerate(messages)):
        raise ValueError("Для резюме нужны полные пары user/assistant")
    return tuple(pair_key(*messages[i:i+2]) for i in range(0, len(messages), 2))


# Сохраняем исходные формулировки. Версию меняет только явное утверждение.
_VERSION = re.compile(
    r"^(?:(?:принято|решено)[:.,]?\s*)?(?:"
    r"(?:используется|используем|переходим на|оста[её]мся на|решено использовать|"
    r"начинаем проект на|выбрали|утверждена версия)\s+(?:более новую версию\s+)?python\s+"
    r"|выполнена смена python\s+\d+(?:\.\d+)+\s+на\s+(?:python\s+)?)"
    r"(\d+(?:\.\d+)+)[.!]?$", re.I)
_CONFIRM = re.compile(r"^(?:принято|решено|утверждено)[:.,]\s*", re.I)
_CONSTRAINT = re.compile(r"запре[тщ]|нельзя|ограничени|\bне\s+\w+|только|обязател|долж[ен]|никогда|"
                         r"исключен[аоы]?|недопустим|must|never", re.I)
_FACT = re.compile(r"цель|задача|требовани|решено|принято|выбрано|используется|факт|подтверждено", re.I)
_UNCERTAIN = re.compile(r"\?|\b(если|возможно|предлагаю|предложено|обсудим|может быть|"
                        r"например|пример\w*|гипотетически|условно|пока не|не принято)\b", re.I)


def _blocks(text):
    """После заголовка ограничения сохраняем весь блок, включая вложенные списки."""
    lines = text.splitlines()
    for i, raw in enumerate(lines):
        line = raw.strip()
        if not line:
            continue
        if _CONSTRAINT.search(line) and line.endswith(":"):
            yield "\n".join(lines[i:]).strip()
            break
        if "python" in line.casefold() and not _UNCERTAIN.search(line):
            # Граница после предложения, но не внутри номера версии.
            yield from re.split(r"(?<=[.!;])\s+", line)
        else:
            yield line


def extract_facts_and_constraints(pairs: list[dict]) -> str:
    """Нормализуем только явное решение целиком, не начало произвольной фразы."""
    _keys(pairs)
    constraints, facts = {}, {}
    version = None
    user_decided = False
    for i, message in enumerate(pairs):
        user = message["role"] == "user"
        for line in _blocks(message["content"]):
            if _CONSTRAINT.search(line):
                constraints[line] = None
                continue
            if _UNCERTAIN.search(line) and ("python" not in line.casefold() or "?" in line):
                continue
            match = _VERSION.fullmatch(line)
            if match:
                # Ответ модели сам по себе не отменяет решение пользователя.
                confirmed = (not user and _CONFIRM.match(line) and not user_decided
                             and not re.search(r"сравни|не принято|гипотез|пример|предложи|если\b",
                                               pairs[i-1]["content"], re.I))
                if user or confirmed:
                    version = match[1]
                    user_decided = user
                elif not version:
                    facts[f"Ассистент (без подтверждения): {line}"] = None
                continue
            if "python" in line.casefold():
                # Сохраняем область действия исторических и частных сведений.
                role = "Пользователь" if user else "Ассистент"
                facts[f"{role} (контекст): {line}"] = None
            elif _FACT.search(line):
                facts[line] = None
    lines = [*constraints, *facts]
    if version:
        lines.append(f"Используется Python {version}")
    if not lines:
        # Не приписываем неизвестным темам решения. Сохраняем исходные реплики дословно.
        lines = list(dict.fromkeys(m["content"] for m in pairs if m["content"].strip()))
    return "\n".join(lines)


def build_history_summary(pairs, message_ids=(), source_hashes=(), existing_summary=None,
                          custom_text=None, *, project_id=None, session_id=None, revision=None):
    keys = _keys(pairs)
    if message_ids and len(message_ids) != len(pairs):
        raise ValueError("Число ID не соответствует покрытию резюме")
    text = custom_text if custom_text is not None else extract_facts_and_constraints(pairs)
    if text.strip() and custom_text is None:
        text = f"РЕЗЮМЕ ({len(keys)} пар)\n{text}"
    return HistorySummary(text, tuple(message_ids), keys, tuple(source_hashes), len(pairs),
                          project_id=project_id, session_id=session_id, revision=revision)


def validate_summary(summary, current_source_hashes=(), current_history_pairs=None, *,
                     message_ids=(), project_id=None, session_id=None, revision=None):
    """Проверяется именно покрытый префикс, включая порядок и кратность пар."""
    if not summary or summary.is_empty or summary.version != "summary-3" or not current_history_pairs:
        return False
    try:
        return (summary.last_sequence_number == len(current_history_pairs)
                and summary.covered_pair_keys == _keys(current_history_pairs)
                and summary.source_hashes == tuple(current_source_hashes)
                and (summary.project_id, summary.session_id, summary.revision)
                == (project_id, session_id, revision)
                and (summary.covered_message_ids == tuple(message_ids)
                     or not message_ids and project_id is None and session_id is None))
    except (ValueError, KeyError, TypeError, AttributeError):
        return False


def safe_summarize_history(pairs, message_ids=(), source_hashes=(), existing_summary=None,
                           custom_text=None, *, project_id=None, session_id=None, revision=None):
    """При отказе или смене источника возвращаем управление обычному отбору пар."""
    try:
        scope = dict(project_id=project_id, session_id=session_id, revision=revision)
        if existing_summary:
            if (existing_summary.source_hashes != tuple(source_hashes)
                    or existing_summary.project_id != project_id or existing_summary.session_id != session_id):
                return None
            if (custom_text is None and existing_summary.covered_message_ids == tuple(message_ids)
                    and validate_summary(existing_summary, source_hashes, pairs, message_ids=message_ids, **scope)):
                return existing_summary
        result = build_history_summary(pairs, message_ids, source_hashes, custom_text=custom_text, **scope)
        if validate_summary(result, source_hashes, pairs, message_ids=message_ids, **scope):
            return result
    except Exception:
        # Ошибка локального сокращения не прерывает подготовку обычного запроса.
        return None
    return None


def recognize_summary(text, history, ids):
    """Совместимость строкового API. Одного заголовка недостаточно для удаления пар."""
    match = re.match(r"РЕЗЮМЕ \(([0-9]{1,9}) пар\)\n", text)
    if match:
        size = int(match[1]) * 2
        if 0 < size <= len(history):
            summary = build_history_summary(history[:size], ids[:size])
            if summary.summary_text == text:
                return summary
    return HistorySummary(text)
