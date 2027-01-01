"""Локальное сжатие проверенного префикса диалога без вызовов провайдера."""
from dataclasses import dataclass, field
from hashlib import sha256
import re
from uuid import UUID

VERSION = "summary-9"
# strong сохраняет явные факты, medium любые утверждения, light всё, кроме пустых реплик и повторов.
LEVELS = ("strong", "medium", "light")
DEFAULT_LEVEL = "medium"


@dataclass(frozen=True)
class HistorySummary:
    summary_text: str = field(repr=False)
    covered_message_ids: tuple[UUID, ...] = ()
    covered_pair_keys: tuple[tuple[str, str], ...] = ()
    source_hashes: tuple[tuple[str, str], ...] = ()
    last_sequence_number: int = 0
    version: str = VERSION
    project_id: UUID | None = None
    session_id: UUID | None = None
    revision: int | None = None
    level: str = DEFAULT_LEVEL
    # Более краткий вариант на случай, если этот не помещается в бюджет.
    fallback: "HistorySummary | None" = field(default=None, repr=False)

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


# Разбираем только явные решения. Неоднозначную формулировку сохраняем дословно.
_LEAD = (r"(?:(?:итак|хорошо|ладно|ок|окей|да|значит|вс[её]|в итоге|решили|принято|решено|"
         r"решение|итог|хотя нет|нет|вс[её][- ]таки|вс[её] же)\s*[:,—-]?\s+|"
         # «Отмена: …» отменяет само решение, поэтому двоеточие не допускаем.
         r"(?:отбой|отмена|передумал\w*)\s*[,.!—–-]\s+|(?:теперь|сейчас|отныне|с сегодняшнего дня|официально|"
         r"окончательно|мы|в проекте|для проекта)\s*,?\s+)*")
_PYTHON = r"python\s*(?:верси[июя]\s+|v)?"
_RETURN = (r"(?:возвращаемся|вернулись|откатываемся|откатились)\s+(?:(?:обратно|назад)\s+)?(?:на|к|до)"
           r"|оста[её]мся на")
_VERSION = re.compile(
    rf"^{_LEAD}(?:(?:я|мы)\s+(?:(?:тут|вот|уже|сегодня)\s+)*обновил(?:ся|ись)\s*,\s*)?(?:"
    r"(?:(?:я\s+)?пиш(?:у|ем)\s+(?:пока\s+)?на|используется|используем|используй(?:те)?|будем использовать|решено использовать|"
    r"решили использовать|решили перейти на|переходим на|перейди(?:те)? на|перешли на|"
    rf"переводим проект на|проект переводим на|{_RETURN}|начинаем проект на|работаем на|выбрали|выбираем|"
    r"бер[её]м|обновляемся до|обновились до|утверждена версия)\s+"
    rf"(?:(?:(?:более\s+)?новую\s+)?версию\s+)?{_PYTHON}"
    rf"|(?:теперь|отныне)\s+(?:у нас\s+)?{_PYTHON}"
    r"|(?:обнови(?:те)?|обновляем|обновили)\s+python\s+до\s+(?:версии\s+)?"
    rf"|(?:переходим|перешли)\s+с\s+python\s+\d+(?:\.\d+)+\s+на\s+(?:{_PYTHON})?"
    rf"|(?:переходим|перешли)\s+с\s+\d+(?:\.\d+)+\s+на\s+{_PYTHON}"
    rf"|выполнена смена python\s+\d+(?:\.\d+)+\s+на\s+(?:{_PYTHON})?"
    r")(\d+(?:\.\d+)+)(?![\w+])", re.I)
_PROPOSAL = re.compile(rf"^{_LEAD}давай(?:те)?\s+(?:перейд[её]м на|использовать|возьм[её]м)\s+"
                       rf"{_PYTHON}(\d+(?:\.\d+)+)", re.I)
_CONFIRM = re.compile(r"^(?:принято|решено|утверждено)[:.,]\s*", re.I)
_CONSTRAINT = re.compile(r"запре[тщ]|нельзя|никак(?:их|ой|ая|ого|ие)|ограничени|\bне\s+\w+|только|(?<!не )\bобязател|долж[ен]|никогда|"
                         r"исключен[аоы]?|недопустим|must|never", re.I)
_FACT = re.compile(r"цель|задача|требовани|решено|принято|выбрано|используется|факт|подтверждено", re.I)
_UNCERTAIN = re.compile(r"\?|\b(если|возможно|предлагаю|предложено|обсудим|может быть|"
                        r"например|пример\w*|гипотетически|условно|пока не|не принято)\b", re.I)

_OLD_SCOPE = r"(?:стар|прежн|друг|предыдущ|чуж)\w*\s+(?:\w+\s+)?(?:ветк|верси|проект)\w*"
# Заголовок сам задаёт область примера, а не упоминает документацию или историю в задании.
_CONTEXT_HEADER = re.compile(
    r"^(?:(?:вот|ниже|это|только|просто|как|для|в|во|из|на|по)\s+)*(?:"
    r"(?:\w+(?:ый|ий|ой|ая|яя|ое|ее|ые|ие|ого|его|ом|ем|ых|их)\s+)?"
    r"(?:пример\w*|образец|образц\w*|документаци\w*|эксперимент\w*|истори\w*|гипотез\w*|"
    r"вариант\w*|предложени\w*|альтернатив\w*|черновик\w*|цитат\w*)\b"
    rf"|{_OLD_SCOPE}|(?:план\s+)?на случай\b|(?:раньше|ранее|было)\s*:)"
    r"|^(?:но\s+)?(?:если|при условии)\b", re.I)
_DECISION_HEADER = re.compile(
    r"^(?:(?:актуальн|нов|окончательн|текущ|принят)\w*\s+)?"
    r"(?:решени[ея]|итоги?|текущая версия|для проекта|сейчас|теперь|стало)\s*:$", re.I)
_HEDGE = re.compile(
    r"\b(?:если|при условии|возможно|может быть|пример\w*|например|гипотетически|условно|"
    r"не принято|не утверждено|не решение|только после|пока не|не сейчас|позже|когда)\b"
    rf"|{_OLD_SCOPE}", re.I)
_EXAMPLE_NOTE = re.compile(
    r"^(?:(?:но|пока|хотя)\s+)*это\s+(?:(?:всего|лишь|только|просто|был|была)\s+)*"
    r"(?:пример|образец|гипотез|предположени|предложени|черновик|вариант|цитат)\w*"
    r"|^(?:гипотетически|условно|предположим|допустим|для примера|как пример|"
    r"(?:только|просто)\s+пример|пример\s+(?:из|для))\b", re.I)
# Оборот «Если …, сделай …» самостоятелен, а «Если пройдут тесты.» уточняет решение.
_REVOKE = re.compile(
    r"^(?:(?:но|однако|хотя)\s+)?(?:это\s+)?(?:окончательное\s+)?(?:решение\s+)?"
    r"(?:(?:ещ[её]|пока|окончательно|официально)\s+)*не\s+"
    r"(?:принято|утверждено|согласовано|решено|решение|окончательно)\b"
    r"|^(?:(?:но|и|правда|однако)[,\s]+)?(?:только|лишь|разве что)\s+"
    r"(?:если|когда|после(?!\s+(?:этого|чего)\b)|при (?:условии|успе\w+))\b"
    # «Отмена бесплатная за сутки» описывает правило, а не отзывает решение.
    r"|^(?:отбой|передумал\w*|отмена(?=\s*(?:[.!,—–-]|$|решени)))\b"
    r"|^(?:но\s+)?при условии\b"
    r"|^(?:(?:но|и)\s+)?если\b[^,]*(?:,\s*(?:конечно|разумеется))?[.!]?$"
    r"|^(?:соглас\w+|как думаешь|что думаешь|что скажешь|стоит ли|подходит(?=\s*\?)|(?:верно|правильно)(?=\s*\?)|"
    r"что выбрать|что выбираем|какой вариант)\b.*\?$", re.I)
_NUMBER = r"\d+(?:\.\d+)+(?![\w+])"
_PRIOR = (rf"(?:{_RETURN}|оставляем)\s+(?:прежн|стар|предыдущ)\w*\s+верси\w*(?:\s+python)?"
          r"(?=\s*(?:[.,;!]|$))")
_CANCEL_WORD = re.compile(r"^(?:отбой|отмена|передумал\w*)[\s.!]*$", re.I)
# Отмена перехода. Версия может быть названа, подразумеваться или стоять после запятой.
_CANCEL = re.compile(
    rf"^{_LEAD}(?:"
    rf"(?:переход|обновление)(?:\s+python)?(?:\s+с\s+(?:{_PYTHON})?{_NUMBER})?"
    rf"(?:\s+(?:на|до)\s+(?:(?:{_PYTHON})?(?P<a>{_NUMBER})|python))?\s+отмен(?:[её]н|яется|яем|или|ил)\b"
    rf"|(?:отменяем|отменяю|отменили|отменил|отмена)\s+(?:переход|обновлени)\w*(?:\s+python)?"
    rf"(?:\s+(?:на|до)\s+(?:(?:{_PYTHON})?(?P<b>{_NUMBER})|python))?(?=\s*(?:[.,;!—–-]|$))"
    rf"|(?:пока\s+)?не\s+(?:переходим на|обновляемся до)\s+(?:{_PYTHON})?(?P<c>{_NUMBER})"
    rf"|(?:на|до)\s+(?:{_PYTHON})?(?P<d>{_NUMBER})\s+(?:пока\s+)?не\s+(?:переходим|обновляемся)\b"
    rf"|{_PRIOR})", re.I)
# Обороты отмены не перечислить. Похожее, но неразобранное сообщение требует проверки версии.
_MAYBE_CANCEL = re.compile(
    r"отмен|отбой|передум|отклад|отлож|верн[её]м|верну|возвра|откат|оста[её]мся|останемся|оставля|остав[иь]"
    r"|\bне\s+(?:переход|перейд|обновля|бер|буд|состо|нуж|подош|подход)", re.I)
_BACK_TO = re.compile(rf"^{_LEAD}(?:{_RETURN}|оставляем)\s+(?:{_PYTHON})?({_NUMBER})[\s.!]*$", re.I)
_LIST_ITEM = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_OTHER_VERSION = re.compile(r"\d+\.\d+")
# Поручения и реплики о ходе беседы не являются сведениями о проекте.
_REQUEST = re.compile(
    r"^(?:(?:а|и|ну|теперь|затем|потом|пожалуйста|давай(?:те)?)[,\s]+)*(?:"
    r"(?:обнов|провер|исправ|добав|удал|сдела|напиш|покаж|расскаж|объясн|посмотр|созда|запуст|"
    r"подготов|сравн|опиш|найд|убер|измен|замен|перепиш|привед|отдел|прочита|использу|сообщ|"
    r"переда|сохран|отправ|постав|состав|предлож|оцен|разбер|продолж|помог)(?:и|й|ь)(?:те)?\b"
    r"|\w+(?:йте|ите|ьте)\b"
    r"|(?:обсудим|обсуждаем|продолж\w+|посмотрим|разбер[её]м|разбираем|рассмотрим|проверим|начн[её]м|"
    r"верн[её]мся|далее|дальше|смотри|привет|здравствуй|спасибо|хорошо|понял|понятно|принял)\b"
    r"|(?!(?:память|печать|сеть|нить|путь|суть|кровать)\b)\w+(?:ить|ать|ять|еть|уть|ыть)\b)", re.I)
_STATE = re.compile(
    r"\s[—–-]\s|\d|[a-z]{2,}|\b(?:работа[ею]т|хран[ия]т\w*|наход[ия]тся|сто[ия]т|леж[иа]т|называ[ею]тся|"
    r"рав[её]?н\w*|состо[ия]т|написан\w*|подключ[её]н\w*|установлен\w*|настроен\w*|нуж[её]?н\w*|"
    r"требу[ею]тся|прос[ия]т|хо(?:чет|тят)|есть|нет|отвеча[ею]т|поддержива[ею]т)\b", re.I)
# Реплика целиком из этих слов ничего не сообщает о проекте.
_FILLER = re.compile(
    r"^(?:(?:добр(?:ый день|ый вечер|ое утро)|ладно|ок|окей|да|нет|угу|ага|ясно|понял|понятно|спасибо|пожалуйста|привет|здравствуй(?:те)?|"
    r"хорошо|отлично|принято|принял|учту|записал|запомнил|договорились|готово|вс[её]|я|вернулся|отойду|"
    r"на минуту|давай|дальше|продолжим|продолжаем)(?:[\s,.!]+|$))+$", re.I)
_OPENING = re.compile(
    r"^(?:(?:добр(?:ый день|ый вечер|ое утро)|ладно|ок|окей|да|ясно|понял|понятно|спасибо|привет|здравствуй(?:те)?|хорошо|отлично|"
    r"принято|принял|кстати)[\s,.!]+)+", re.I)
_GUESS = re.compile(
    r"\?|\b(?:возможно|предлагаю|предложено|обсудим|может быть|например|пример\w*|гипотетически|условно|"
    r"не принято|наверное?|вероятно|скорее всего|кажется)\b|^(?:а\s+)?(?:может|вдруг)\b"
    r"|\bбуд[уе]т\s+\w+(?:ен|[её]н|ена|ено|ены)\s+(?:позже|потом)\b", re.I)
# «Записывать клиентов будет Ольга» сообщает порядок работы, хотя начинается с инфинитива.
_ARRANGEMENT = re.compile(
    r"^\w+ть(?:ся)?\b.*\b(?:буд(?:ет|ут|ем|у)|можно|нужно|надо|может|могут|уме[ею]т)\b", re.I)
_GOAL = re.compile(r"\b(?:помоги(?:те)?|хо(?:чу|тим)|делаем|делаю|созда\w+|разраб\w+|напиши(?:те)?|"
                   r"сделай(?:те)?|нуж[её]?н\w*)\b", re.I)


def _clean(line):
    """Убираем разметку только для сравнения. В резюме идёт исходный текст."""
    line = _LIST_ITEM.sub("", line.strip())
    return re.sub(r"[*`]|__", "", line).lstrip("# ").strip()


def _sentences(line):
    return re.split(r"(?<=[.!;?])\s+", line)


def _decision(statement):
    """Возвращаем статус, версию и остаток фразы либо None, если решения нет."""
    text = _clean(statement)
    if text.endswith("?"):
        return None
    match = _VERSION.match(text)
    if not match:
        match = _PROPOSAL.match(text)
        return ("context" if _HEDGE.search(text) else "unclear", match[1], "") if match else None
    version, tail = match[1], text[match.end():].strip()
    if not tail.strip(" .!;,:"):
        return "accepted", version, ""
    if _HEDGE.search(tail):
        # «…, если тесты упадут, сообщи» может быть и условием, и отдельным поручением.
        aside = re.match(r",\s*(?:если|когда)\b[^,]+,\s*(?!конечно|разумеется)\w", tail, re.I)
        return "unclear" if aside else "context", version, ""
    replaced = re.match(r"(?:,?\s*а не (?:на\s+)?|вместо\s+)(?:python\s+)?\d+(?:\.\d+)+", tail, re.I)
    if replaced:
        tail = tail[replaced.end():].strip()
    tail = re.sub(r"^(?:уже|сейчас|сегодня|везде|окончательно|в проекте|для проекта)\b\s*",
                  "", tail, flags=re.I)
    if not tail.strip(" .!;,:"):
        return "accepted", version, ""
    rest = re.match(r"(?:[,;:]\s*|[—–-]\s+|(?=\()|(?=(?:и|потому что|так как|поскольку)\s))(.+)$",
                    tail, re.I | re.S)
    reason = re.match(r",?\s*(?:потому что|так как|поскольку)\b", tail, re.I)
    cancelled = _cancellation(rest[1]) if rest else None
    if cancelled and cancelled[0] not in (None, version) and not cancelled[1]:
        return "accepted", version, rest[1]
    if (not rest or _OTHER_VERSION.search(tail) and not reason
            or re.match(r"(?:но|однако|кроме|или|либо)\b", rest[1], re.I)):
        return "unclear", version, ""
    return "accepted", version, rest[1]


def _cancellation(sentence):
    """Возвращаем отменённую и новую версии и признак явного решения либо None, если отмены нет."""
    text = _clean(sentence)
    if text.endswith("?"):
        return None
    if _CANCEL_WORD.match(text):
        return None, None, False
    back = _BACK_TO.match(text)
    if back:
        return None, back[1], False
    match = _CANCEL.match(text)
    if not match:
        return None
    tail = re.sub(r"^(?:[,;:—–-]\s*|(?:и|а|поэтому|значит)\s+)+", "", text[match.end():].strip(), flags=re.I)
    back, found = _BACK_TO.match(tail), _decision(tail)
    certain = bool(found and found[0] == "accepted")
    new = found[1] if certain else back[1] if back else None
    # Условие и «отменён не будет» не отменяют действующее решение.
    rest = "" if new else re.sub(_PRIOR, "", tail, flags=re.I)
    if _HEDGE.search(rest) or re.match(r"(?:не|но|однако|кроме)\b", rest, re.I):
        return None
    return next((x for x in match.group("a", "b", "c", "d") if x), None), new, certain


def _maybe_cancelled(sentence, version):
    """Фраза о действующей версии похожа на отмену, но точный смысл не разобран."""
    # «Пока не берём» тоже ставит решение под вопрос, здесь это не оговорка.
    text = re.sub(r"\bпока\s+(?=не\b)", "", _clean(sentence), flags=re.I)
    about = re.search(r"python\D*\d", text, re.I) or re.search(rf"(?<![\d.]){re.escape(version)}(?![\d.]*\d)", text)
    return bool(about and _MAYBE_CANCEL.search(text) and not text.endswith("?")
                and not _CANCEL.match(text) and not _HEDGE.search(text))


def _paragraphs(text):
    """Пустая строка внутри списка, кода или после заголовка не прерывает блок."""
    raw_lines = text.splitlines()
    marks = [i for i, raw in enumerate(raw_lines) if raw.lstrip().startswith(("```", "~~~"))]
    starts = set(marks[::2])
    fenced = {i for a, b in zip(marks[::2], marks[1::2]) for i in range(a, b + 1)}
    lines, blank = [], False
    for i, raw in enumerate(raw_lines):
        if not raw.strip():
            blank = True
            continue
        inside = i in fenced and i not in starts
        if (blank and lines and not inside and not _clean(lines[-1][0]).endswith(":")
                and not _LIST_ITEM.match(raw)):
            yield lines
            lines = []
        lines.append((raw, i in fenced))
        blank = False
    if lines:
        yield lines


def _units(text):
    """Делим реплику на фразы. Второе поле запрещает искать во фразе решение."""
    for lines in _paragraphs(text):
        i = 0
        while i < len(lines):
            line, fenced = lines[i][0].strip(), lines[i][1]
            i += 1
            if fenced:
                yield line, True
                continue
            heading = _clean(line)
            if heading.endswith((":", ",")) and _CONTEXT_HEADER.search(heading):
                start = i - 1
                if heading.endswith(","):
                    i = min(i + 1, len(lines))
                elif i < len(lines) and lines[i][1]:
                    # Область примера с кодом заканчивается вместе с этим блоком кода.
                    i += 1
                    while i < len(lines) and not lines[i][0].lstrip().startswith(("```", "~~~")):
                        i += 1
                    i = min(i + 1, len(lines))
                else:
                    while i < len(lines) and not _DECISION_HEADER.fullmatch(_clean(lines[i][0])):
                        i += 1
                yield " ".join(s.strip() for s, _ in lines[start:i]), True
                continue
            parts = _sentences(line) if "python" in line.casefold() else [line]
            # Перенос строки внутри предложения не отделяет оговорку от решения.
            while (_decision(parts[-1]) and not parts[-1].endswith((".", "!", ";")) and i < len(lines)
                   and not lines[i][1] and not _LIST_ITEM.match(lines[i][0])
                   and not _clean(lines[i][0]).endswith(":")
                   and (parts[-1].endswith(",") or lines[i][0].strip()[0].islower())):
                parts[-1:] = _sentences(parts[-1] + " " + lines[i][0].strip())
                i += 1
            last = parts[-1]
            if (_CONSTRAINT.search(last) and not _decision(last)
                    and not last.endswith((".", "!", "?"))):
                yield from ((s, False) for s in parts[:-1])
                start = i
                while i < len(lines):
                    following, code = lines[i]
                    # Пункт списка под заголовком запрета остаётся частью запрета.
                    own_item = not _LIST_ITEM.match(following) or _LIST_ITEM.match(line)
                    if not code and (_DECISION_HEADER.fullmatch(_clean(following))
                                     or own_item and any(map(_decision, _sentences(following)))):
                        break
                    i += 1
                yield "\n".join([last, *(s for s, _ in lines[start:i])]).strip(), True
            else:
                yield from ((s, False) for s in parts)


def _statements(text):
    """Связываем решение с оговорками до следующего решения или раздела."""
    units = list(_units(text))
    i, previous = 0, ""
    while i < len(units):
        line, closed = units[i]
        found = None if closed else _decision(line)
        i += 1
        if not found:
            yield "closed" if closed else "text", None, line, ""
            previous = "" if closed else line
            continue
        status, version, rest = found
        note = _clean(_sentences(previous)[-1])
        # «Отбой.» перед решением отзывает сказанное раньше, а не само это решение.
        if _EXAMPLE_NOTE.search(note) or _REVOKE.search(note) and not _CANCEL_WORD.match(note):
            status, line = "context", previous + " " + line
        end, adjacent = i, True
        for j in range(i, len(units)):
            if status != "accepted":
                break
            following, closed = units[j]
            if closed:
                continue
            if _decision(following) or _clean(following).endswith(":"):
                break
            for sentence in map(_clean, _sentences(following)):
                if _REVOKE.search(sentence):
                    status, end = "context", j + 1
                    break
                if _EXAMPLE_NOTE.search(sentence):
                    # Далёкое «это пример» может относиться к другой фразе.
                    status, end = "context" if adjacent else "unclear", j + 1
                    break
                adjacent = False
        if end > i:
            line = " ".join([line, *(s for s, _ in units[i:end])])
            i = end
        yield status, version, line, rest
        previous = ""


def _is_statement(sentence, level="strong", first=False):
    """Короткое утверждение по-русски без вопроса, предположения и поручения."""
    text = _clean(sentence)
    if level != "strong":
        if (len(text) > 500 or text.startswith(">") or not re.search(r"[а-яё]{3}", text, re.I)
                or text.endswith(":") or _FILLER.match(text)):
            return False
        text = _OPENING.sub("", text)
        # Просьба в первой реплике задаёт цель диалога. Условие «если» остаётся частью правила.
        return not _GUESS.search(text) and bool(
            first and _GOAL.search(text) or not _REQUEST.search(text) or _ARRANGEMENT.search(text))
    return (len(text) <= 200 and not text.endswith(":") and re.search(r"[а-яё]{3}", text, re.I)
            and not text.startswith(">") and not _UNCERTAIN.search(text) and not _REQUEST.search(text)
            and (_STATE.search(text) or _FACT.search(text)))


def _labeled(message):
    """Слова ассистента не выдаём за решение пользователя."""
    text = message["content"].strip()
    return text if message["role"] == "user" else f"Ассистент: {text}"


def _nearly_all(pairs):
    """Исходные реплики по порядку без пустых ответов и более ранних точных повторов."""
    blocks = []
    for i, message in enumerate(pairs):
        text = message["content"].strip()
        if not text:
            continue
        # Вопрос и ответ несут смысл только вместе. Повтором считаем совпадение всего обмена.
        answer = i > 0 and "?" in pairs[i-1]["content"]
        if _FILLER.match(text) and not answer:
            continue
        if answer:
            blocks[-1] += (_labeled(message),)
        else:
            blocks.append((_labeled(message),))
    kept = {}
    for block in blocks:
        kept.pop(block, None)
        kept[block] = None
    return [line for block in kept for line in block]


def extract_facts_and_constraints(pairs: list[dict], level: str = DEFAULT_LEVEL) -> str:
    """Меняем версию по явному решению. При неоднозначности не называем её действующей."""
    if level not in LEVELS:
        raise ValueError("Неизвестный уровень сжатия истории")
    _keys(pairs)
    constraints, facts = {}, {}
    version = doubt = None  # doubt хранит версию из неоднозначной формулировки или «?»
    past = []  # версии, действовавшие до текущей
    user_decided = alone = False
    decided_at = -3

    def accept(found):
        nonlocal version, doubt
        if found != version:
            past.append(version)
        version, doubt = found, None

    def revert(old=None):
        nonlocal version, doubt
        if old == version or not doubt:
            version = past.pop() if past else None
        doubt = None

    def keep(line, user):
        if _FILLER.match(_clean(line)):
            return False
        signed = line if user else f"Ассистент: {line}"
        if _CONSTRAINT.search(line):
            constraints[signed] = None
        elif _UNCERTAIN.search(line) and ("python" not in line.casefold() or "?" in line):
            return False
        elif "python" in line.casefold():
            # Сохраняем область действия исторических и частных сведений.
            facts[f"{'Пользователь' if user else 'Ассистент'} (контекст): {line}"] = None
        elif _FACT.search(line):
            facts[signed] = None
        else:
            return False
        return True

    for i, message in enumerate(pairs):
        user = message["role"] == "user"
        last = None
        statements = list(_statements(message["content"]))
        settled, vague, other = False, [], False
        for status, found, line, rest in statements:
            for sentence in _sentences(line) if user and status == "text" else ():
                cancel = _cancellation(sentence)
                if not cancel:
                    if version and not settled and _maybe_cancelled(sentence, version):
                        doubt = doubt or "?"
                    other = other or not _FILLER.match(_clean(sentence))
                    continue
                old, new, certain = cancel
                current = bool(old) and old in (version, doubt)
                if new and (certain or current or new == version or new in past):
                    accept(new)
                    settled = True
                elif current:
                    revert(old)
                    settled = True
                elif not old and not new:
                    vague.append(sentence.strip())
            if status != "accepted":
                stored = keep(line, user)
                if not user or status != "text":
                    last = None
                for sentence in _sentences(line) if user and status == "text" else ():
                    note = _clean(sentence)
                    if _EXAMPLE_NOTE.search(note) or _REVOKE.search(note):
                        # Оговорка относится к утверждению прямо перед ней. Храним их вместе.
                        if last:
                            facts.pop(last, None)
                            if stored:
                                constraints.pop(line, None)
                                constraints[f"{last} {line}"] = None
                        elif not stored and level != "strong" and _is_statement(sentence, level):
                            # «Отмена бесплатная за сутки» ни к чему не относится и сообщает правило.
                            facts[sentence.strip()] = None
                        last = None
                    elif stored:
                        last = None
                    elif _is_statement(sentence, level, i == 0):
                        # Повторённое сведение ставим последним, чтобы сохранить порядок изменений.
                        last = sentence.strip()
                        facts.pop(last, None)
                        facts[last] = None
                    else:
                        last = None
                if status == "unclear" and user and found != version:
                    doubt, decided_at, alone = found, i, len(statements) == 1
                    settled = True
                continue
            # Ответ модели сам по себе не отменяет решение пользователя.
            confirmed = (not user and not rest and _CONFIRM.match(_clean(line)) and not user_decided
                         and not re.search(r"сравни|не принято|гипотез|пример|предложи|если\b",
                                           pairs[i-1]["content"], re.I))
            if user or confirmed:
                decided_at, alone = i, len(statements) == 1 and not rest and found != version
                accept(found)
                user_decided = user
                settled = True
            elif not version:
                facts[f"Ассистент (без подтверждения): {line}"] = None
            if rest:
                keep(rest, user)
        if vague and not settled and version:
            # Отмену без номера относим к версии, только если прямо перед ней говорили лишь о версии.
            if i - decided_at <= 2 and alone and not other:
                revert()
                settled = True
            elif i - decided_at <= 2 or any(past) and any(not _CANCEL_WORD.match(_clean(s)) for s in vague):
                doubt = doubt or "?"
        if settled:
            for sentence in vague:
                if _CANCEL_WORD.match(_clean(sentence)):
                    facts.pop(sentence, None)
    lines = _nearly_all(pairs) if level == "light" else [*constraints, *facts]
    if version and doubt:
        lines.append(f"Ранее решено: Python {version}. Новая формулировка неоднозначна, нужна проверка.")
    elif version:
        lines.append(f"Используется Python {version}")
    if not lines:
        # Не приписываем неизвестным темам решения. Сохраняем исходные реплики дословно.
        lines = list(dict.fromkeys(_labeled(m) for m in pairs if m["content"].strip()))
    return "\n".join(lines)


def build_history_summary(pairs, message_ids=(), source_hashes=(), existing_summary=None,
                          custom_text=None, *, project_id=None, session_id=None, revision=None,
                          level=DEFAULT_LEVEL):
    keys = _keys(pairs)
    if message_ids and len(message_ids) != len(pairs):
        raise ValueError("Число ID не соответствует покрытию резюме")
    if level not in LEVELS:
        raise ValueError("Неизвестный уровень сжатия истории")
    result = None
    # Собираем от краткого к подробному. Совпавший текст не считаем отдельным вариантом.
    for name in LEVELS[:LEVELS.index(level) + 1] if custom_text is None else (level,):
        text = custom_text if custom_text is not None else extract_facts_and_constraints(pairs, name)
        if text.strip() and custom_text is None:
            text = f"РЕЗЮМЕ ({len(keys)} пар)\n{text}"
        shorter = result.fallback if result and result.summary_text == text else result
        result = HistorySummary(text, tuple(message_ids), keys, tuple(source_hashes), len(pairs),
                                project_id=project_id, session_id=session_id, revision=revision,
                                level=name, fallback=shorter)
    return result


def validate_summary(summary, current_source_hashes=(), current_history_pairs=None, *,
                     message_ids=(), project_id=None, session_id=None, revision=None):
    """Проверяется именно покрытый префикс, включая порядок и кратность пар."""
    if not summary or summary.is_empty or summary.version != VERSION or not current_history_pairs:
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
                           custom_text=None, *, project_id=None, session_id=None, revision=None,
                           level=DEFAULT_LEVEL):
    """При отказе или смене источника возвращаем управление обычному отбору пар."""
    try:
        scope = dict(project_id=project_id, session_id=session_id, revision=revision)
        if existing_summary:
            if (existing_summary.source_hashes != tuple(source_hashes)
                    or existing_summary.project_id != project_id or existing_summary.session_id != session_id):
                return None
            if (custom_text is None and existing_summary.level == level
                    and existing_summary.covered_message_ids == tuple(message_ids)
                    and validate_summary(existing_summary, source_hashes, pairs, message_ids=message_ids, **scope)):
                return existing_summary
        result = build_history_summary(pairs, message_ids, source_hashes, custom_text=custom_text,
                                       level=level, **scope)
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
            for level in LEVELS:
                summary = build_history_summary(history[:size], ids[:size], level=level)
                if summary.summary_text == text:
                    return summary
    return HistorySummary(text)
