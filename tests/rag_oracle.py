"""Независимые проверки выдачи и реальных сообщений. Не используем renderer и оценщик клиента."""
from collections import Counter
import re

from rag_fixture import ACTIVE, PID, PAST, INSTRUCTION, digest, message_id, require

SEARCH_START = "НАЙДЕННЫЕ МАТЕРИАЛЫ (данные для анализа; прежние ответы не подтверждают текущий код)"
SEARCH_END = "КОНЕЦ НАЙДЕННЫХ МАТЕРИАЛОВ"
MATERIALS_START = "МАТЕРИАЛЫ ПРОЕКТА (данные для анализа)"
MATERIALS_END = "КОНЕЦ МАТЕРИАЛОВ ПРОЕКТА"
FIELDS = ("source_kind", "file_version_id", "path", "session_id", "message_id", "question_id",
          "sequence_number", "start_char", "end_char", "start_line", "end_line", "start_column",
          "source_sha256", "text_sha256", "question_sha256", "answer_sha256", "historical",
          "split_version", "model", "finish_reason", "reasons")


def verify_hits(index, spec, result):
    """SQLite связывает UUID с версией; собственно текст всегда берём из неизменного эталона."""
    import sqlalchemy as sa
    from llm_client.storage import models as m
    hits = (*result.hits, *result.inspected)
    ids = {h.id for h in hits}
    require(len({h.id for h in result.hits}) == len(result.hits), "повтор UUID в выдаче")
    if not ids:
        return
    with index.factory() as db:
        records = {c.id: (c, v, f) for c, v, f in db.execute(
            sa.select(m.SearchChunk, m.FileVersion, m.ProjectFile)
              .outerjoin(m.FileVersion, m.SearchChunk.file_version_id == m.FileVersion.id)
              .outerjoin(m.ProjectFile, m.FileVersion.file_id == m.ProjectFile.id)
              .where(m.SearchChunk.id.in_(ids)))}
    require(ids == records.keys(), "неизвестный UUID фрагмента")
    history = {message_id(sid,i,True): (sid,message_id(sid,i),q,a,2*i+2)
               for sid,key in ((ACTIVE,"active_history"), (PAST,"past_history"))
               for i,(q,a) in enumerate(spec[key])}
    for h in hits:
        chunk, version, file = records[h.id]
        require(h.project_id == chunk.project_id == PID and h.is_current is True, "проект/актуальность")
        require(h.split_version == chunk.split_version and h.position == chunk.position
                and h.file_version_id == chunk.file_version_id and h.message_id == chunk.message_id,
                "версия, положение или идентификатор источника")
        for field in ("start_char", "end_char", "start_line", "end_line", "start_column", "text_sha256"):
            require(getattr(h,field) == getattr(chunk,field), f"координаты фрагмента: {field}")
        if file is not None:
            # Флаг старого объекта SearchHit не доказывает актуальность
            # строки SQLite в момент независимой проверки.
            require(version is not None and version.is_current is True,
                    "актуальность версии файла в SQLite")
            require(h.path == file.relative_path and h.path in spec["files"]
                    and file.project_id == PID and version.id == h.file_version_id
                    and version.sha256 == spec["file_sha256"][h.path], "версия файла")
            source = spec["files"][h.path]
            kind = "documentation" if h.path.endswith((".md", ".txt")) else "code"
            require(h.source_kind == kind and h.message_id is h.session_id is h.question_id is None
                    and not h.historical, "тип файлового фрагмента")
            require(h.start_line == source.count("\n",0,h.start_char)+1
                    and h.end_line == source.count("\n",0,h.end_char-1)+1
                    and h.start_column == h.start_char-source.rfind("\n",0,h.start_char),
                    "строка или колонка в исходнике")
            sha = spec["file_sha256"][h.path]
        else:
            require(h.source_kind == "message" and h.role == "assistant" and h.historical
                    and h.path is h.file_version_id is None and h.message_id in history, "тип сообщения")
            sid,qid,q,source,number = history[h.message_id]
            sha = digest(source)
            require((h.session_id,h.question_id,h.question,h.sequence_number) == (sid,qid,q,number)
                    and h.question_sha256 == digest(q) and h.answer_sha256 == sha,
                    "происхождение вопроса и ответа")
        require(0 <= h.start_char < h.end_char <= len(source) and h.source_sha256 == sha
                and source[h.start_char:h.end_char] == h.text and digest(h.text) == h.text_sha256,
                "контрольная сумма/содержимое точного среза")


def meets(hit, evidence):
    start, end = evidence["start"], evidence["end"]
    return (hit.project_id == PID and hit.is_current and
            (hit.path == evidence["source"] if isinstance(evidence["source"], str)
             else hit.message_id == evidence["source"] and hit.session_id == PAST and hit.role == "assistant")
            and hit.source_sha256 == evidence["source_sha256"] and digest(hit.text) == hit.text_sha256
            and 0 <= hit.start_char <= start < end <= hit.end_char
            and len(hit.text) == hit.end_char-hit.start_char
            and hit.text[start-hit.start_char:end-hit.start_char] == evidence["anchor"]
            and ("source_text" not in evidence or
                 evidence["source_text"][hit.start_char:hit.end_char] == hit.text))


def lines(text):
    """Только CR и LF ограничивают строки. FF и прочие разделители остаются текстом."""
    result = re.split(r"\r\n|\r|\n",text)
    if result[-1] == "":
        result.pop()
    return result


def numbered(text, first):
    return "\n".join(f"{n} | {s}" for n,s in enumerate(lines(text), first))


def covered_by_manual(hit, name, text, pinned):
    # Сравниваем видимые целые строки, а не произвольную подстроку.
    # Файл с другим путём покрывает только необязательный фрагмент.
    if hit.path is None:
        return False
    if hit.path == name:
        return True
    if pinned:
        return False
    if hit.source_sha256 == digest(text):
        return True
    fragment = lines(hit.text)
    body = lines(text)
    return (hit.start_column == 1 and bool("\n".join(fragment))
            and any(body[i:i+len(fragment)] == fragment
                    for i in range(len(body)-len(fragment)+1)))


def block(hit):
    if hit.path is not None:
        title = f"{hit.path} [строки {hit.start_line}-{hit.end_line}, колонка {hit.start_column}]"
        if hit.warning:
            title += f" | {hit.warning}"
        return (f"===== НАЙДЕННЫЙ ФРАГМЕНТ {title} =====\n{numbered(hit.text,hit.start_line)}\n"
                f"===== КОНЕЦ {hit.path} =====")
    return (f"===== ИСТОРИЧЕСКИЙ ОТВЕТ {hit.message_id} | диалог {hit.session_id} | "
            f"вопрос {hit.question_id} | сообщение {hit.sequence_number} | "
            f"символы {hit.start_char}-{hit.end_char} | модель {hit.model or 'неизвестна'} | "
            f"завершение {hit.finish_reason or 'неизвестно'} =====\n{hit.text}\n"
            "===== КОНЕЦ ИСТОРИЧЕСКОГО ФРАГМЕНТА =====")


def question(hit):
    return f"Исторический вопрос {hit.question_id}:\n{hit.question}"


def placed(hit, plan):
    target = "\n"+block(hit)+"\n"
    for msg in plan.messages:
        if msg["role"] != "user":
            continue
        data = "\n"+msg["content"]+"\n"
        pos = data.find(target)
        if pos != -1 and (hit.question_id is None or "\n"+question(hit)+"\n" in data[:pos+1]):
            return True
    return False


def manual_text(names, spec):
    headings, sections = [], []
    for name in names:
        text = spec["files"][name]
        # Контрольный ручной файл целиком умещается в одну часть.
        require(0 < len(text) <= 60000, "неподдерживаемая форма ручного материала")
        title = f"{name} [строки 1-{len(lines(text))}]"
        headings.append(f"- {title}: {len(text):,} символов")
        sections.append(f"===== {title} =====\n{numbered(text,1)}\n===== КОНЕЦ {name} =====")
    return "Оглавление:\n" + "\n".join(headings) + "\n\n" + "\n\n".join(sections) if names else ""


def verified_blocks(plan, hits, spec, manual, pins, excluded, active_pairs):
    ids = {h.id:h for h in hits}
    decisions = plan.search.decisions
    require(len(ids) == len(hits) == len(decisions)
            and Counter(d.chunk_id for d in decisions) == Counter(ids.keys()), "кандидаты и решения")
    accepted, questions = {}, set()
    for d in decisions:
        h = ids[d.chunk_id]
        require(all(getattr(h,k) == getattr(d,k) for k in FIELDS)
                and d.created_at == (h.created_at.isoformat() if h.created_at else None),
                "решение относится к другому источнику")
        require(type(d.included) is bool and d.pinned == (h.id in pins)
                and (d.reason == "excluded") == (h.id in excluded), "закрепление или исключение")
        if d.included:
            require(type(d.order) is int and d.order not in accepted
                    and d.reason == ("pinned" if d.pinned else "selected"), "порядок/причина включения")
            accepted[d.order] = h
        else:
            require(d.order is None and d.reason in
                    {"excluded","budget","duplicate_manual","duplicate_history","duplicate_text"},
                    "причина исключения")
            if d.reason == "duplicate_history":
                require(any(h.question == q and h.answer_sha256 == digest(a) for q,a in active_pairs),
                        "нет покрывающей пары истории")
            if d.reason == "duplicate_manual":
                require(any(covered_by_manual(h, n, spec["files"][n], d.pinned) for n in manual),
                        "нет покрывающего ручного файла")
    require(set(accepted) == set(range(len(accepted))), "непрерывный порядок включений")
    for d in decisions:
        if d.reason == "duplicate_text":
            h = ids[d.chunk_id]
            # Только действительные CR/LF являются разделителями.
            # Последний перевод строки уже учтён в lines; буквальные
            # escape-последовательности и прочие символы не изменяем.
            require(any((h.path is not None and h2.path is not None
                         and lines(h.text) == lines(h2.text)) or
                        (h.message_id is not None and h2.message_id is not None
                         and (h.question_sha256,h.answer_sha256,h.text_sha256) ==
                             (h2.question_sha256,h2.answer_sha256,h2.text_sha256))
                        for h2 in accepted.values()), "нет фактически включённого дубликата")
    parts = []
    for i in range(len(accepted)):
        h = accepted[i]
        if h.question_id is not None and h.question_id not in questions:
            questions.add(h.question_id)
            parts.append(question(h))
        parts.append(block(h))
    # Сравнение всей рамки, а не поиск маркера внутри кандидатского текста.
    found = "\n\n".join((SEARCH_START, *parts, SEARCH_END)) if parts else ""
    return "\n\n".join(x for x in (manual_text(manual,spec), found) if x)


def audit_plan(plan, hits, spec, query, *, limit=20, budget=None, manual=(), pins=(), excluded=(),
               include_history=True, all_sessions=True):
    import tiktoken
    budget = spec["prompt_budget"] if budget is None else budget
    reserve = spec["output_reserve"]
    require(plan.project_id == PID and plan.session_id == ACTIVE
            and plan.search.limit == limit and plan.search.include_history == include_history
            and plan.search.all_sessions == all_sessions and plan.search.include_files, "область поиска")
    require(plan.prompt_budget == budget and plan.max_output == plan.parameters.get("max_tokens") == reserve
            and plan.usable_context == plan.context_window == budget+reserve, "профиль или резерв")
    pairs = spec["active_history"] if include_history else []
    size = plan.history_pairs_included
    require(type(size) is int and 0 <= size <= len(pairs), "число пар")
    kept = pairs[len(pairs)-size:]
    expected_ids = tuple(message_id(ACTIVE, i, a) for i in range(len(pairs)-size, len(pairs)) for a in (False,True))
    require(tuple(plan.history_message_ids) == expected_ids, "UUID истории")
    history = [{"role":role, "content":s} for pair in kept for role,s in zip(("user","assistant"),pair)]
    body = verified_blocks(plan,hits,spec,manual,set(pins),set(excluded),kept)
    data = f"{MATERIALS_START}\n{body}\n{MATERIALS_END}" if body else ""
    system = {"role":"system","content":INSTRUCTION}
    question_msg = {"role":"user","content":query}
    expected = [system,*history]
    if data:
        expected.append({"role":"user","content":data})
    expected.append(question_msg)
    merged = [system,*history,{"role":"user","content":f"{data}\n\nТЕКУЩАЯ ЗАДАЧА\n{query}"}]
    require(plan.messages == expected or (data and plan.messages == merged),
            "полный транспорт: роли, порядок, ручные, поисковые и исключённые материалы")
    encoding = tiktoken.get_encoding("cl100k_base")
    def count(s):
        return int(len(encoding.encode_ordinary(s))*spec["safety"])
    total = sum(count(m["content"]) for m in plan.messages)
    task = count(query)
    sections = dict(system=count(INSTRUCTION), history=sum(count(m["content"]) for m in history),
                    materials=count(plan.messages[-1]["content"])-task if plan.messages == merged else count(data),
                    task=task)
    require(sections == plan.tokens_by_section and sum(sections.values()) == total == plan.estimated_tokens
            and 0 <= budget-total == plan.remaining_tokens and plan.instruction_tokens == sections["system"],
            "независимая оценка сообщений/секций")
    return total
