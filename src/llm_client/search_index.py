"""Отдельный локальный поиск: метаданные SQLite и временный полнотекстовый индекс."""
from __future__ import annotations

import ast
from bisect import bisect_right
from contextlib import closing
from dataclasses import dataclass, field, replace
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
from uuid import UUID

import sqlalchemy as sa

from . import code_index
from .catalog import InputError, load_selection, parse_id, selection_path
from .code_index import CodeIndex, Dependency, IndexEntry, Symbol
from .file_policy import FileBlocked, FilePolicy
from .project_loader import _LINE, _spans
from .storage import models as m
from .storage.database import SEARCH_REVISIONS, create_session_factory, create_sqlite_engine, schema_revision
from .settings.profiles import ROOT, IndexKeyPolicy

SPLIT_VERSION = "search-2"
_CHARS = 4000
_WORD = re.compile(r"\w+(?:\.\w+)*", re.UNICODE)
_HEADING = re.compile(r"^ {0,3}#{1,6}(?=[ \t]|$)(.*)$")
_ATX_CLOSING = re.compile(r"[ \t]+#+[ \t]*$")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


def _hash(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SearchHit:
    id: UUID
    project_id: UUID
    source_kind: str
    position: int
    start_char: int
    end_char: int
    text_sha256: str
    source_sha256: str
    text: str = field(repr=False)
    estimated_tokens: int = 0
    file_version_id: UUID | None = None
    path: str | None = None
    start_line: int | None = None
    end_line: int | None = None
    start_column: int | None = None
    symbols: tuple[Symbol, ...] = ()
    heading: str | None = field(default=None, repr=False)
    session_id: UUID | None = None
    message_id: UUID | None = None
    sequence_number: int | None = None
    role: str | None = None
    question_id: UUID | None = None
    question: str | None = field(default=None, repr=False)
    created_at: datetime | None = None
    model: str | None = None
    finish_reason: str | None = None
    historical: bool = False
    is_current: bool = True
    warning: str | None = None
    reasons: tuple[str, ...] = ()
    bm25: float | None = None
    split_version: str = SPLIT_VERSION
    encoding: str | None = None
    question_sha256: str | None = None
    answer_sha256: str | None = None


@dataclass(frozen=True)
class SearchResult:
    hits: tuple[SearchHit, ...]
    fts_available: bool
    # Внутренний снимок для повторной проверки уже известного UUID.
    inspected: tuple[SearchHit, ...] = ()
    # Только для узкого поиска: отпечаток проверенного корпуса, не
    # ограниченного выдачей limit. Не содержит исходные тексты или пути.
    scope_signature: str | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class SearchUpdate:
    added: int
    unchanged: int
    removed: int


@dataclass(frozen=True)
class _Chunk:
    values: dict
    text: str = field(repr=False)
    source_sha256: str
    path: str | None = None
    entry: IndexEntry | None = None
    symbols: tuple[Symbol, ...] = ()
    definitions: tuple[Symbol, ...] = ()
    dependencies: tuple[Dependency, ...] = ()
    heading: str | None = field(default=None, repr=False)
    session_id: UUID | None = None
    sequence_number: int | None = None
    role: str | None = None
    question_id: UUID | None = None
    question: str | None = field(default=None, repr=False)
    created_at: datetime | None = None
    model: str | None = None
    finish_reason: str | None = None

    @property
    def key(self):
        return self.values["file_version_id"], self.values["message_id"], self.values["position"]

    def hit(self, row_id, reasons, score):
        v = self.values
        return SearchHit(
            id=row_id, project_id=v["project_id"], source_kind=v["chunk_metadata"]["kind"],
            position=v["position"], start_char=v["start_char"], end_char=v["end_char"],
            text_sha256=v["text_sha256"], source_sha256=self.source_sha256, text=self.text,
            # Локальная грубая оценка без загрузки словаря токенизатора.
            estimated_tokens=len(self.text.encode("utf-8")) + len((self.question or "").encode("utf-8")),
            file_version_id=v["file_version_id"], path=self.path,
            start_line=v["start_line"], end_line=v["end_line"], start_column=v["start_column"],
            symbols=self.symbols, heading=self.heading, session_id=self.session_id,
            message_id=v["message_id"], sequence_number=self.sequence_number, role=self.role,
            question_id=self.question_id, question=self.question, created_at=self.created_at,
            model=self.model, finish_reason=self.finish_reason, historical=v["message_id"] is not None,
            warning="Синтаксическая ошибка Python: текстовый режим" if self.entry and
            self.entry.status == "syntax_error" else None, reasons=reasons, bm25=score,
            split_version=v["split_version"], encoding=self.entry.encoding if self.entry else None,
            question_sha256=v["chunk_metadata"].get("question_sha256"),
            answer_sha256=v["chunk_metadata"].get("answer_sha256"),
        )


def _values(pid, position, text, start, end, *, version=None, message=None, lines=None, kind):
    first, last, column = lines or (None, None, None)
    return dict(project_id=pid, file_version_id=version, message_id=message,
                position=position, split_version=SPLIT_VERSION, start_char=start, end_char=end,
                start_line=first, end_line=last, start_column=column,
                text_sha256=_hash(text), chunk_metadata={"kind": kind})


def _headings(lines):
    fence = None
    result = {}
    for number, line in enumerate(lines, 1):
        content = line.rstrip("\r\n")
        marker = _FENCE.match(content)
        if marker:
            signs, tail = marker.groups()
            if fence is None:
                fence = signs
            elif signs[0] == fence[0] and len(signs) >= len(fence) and not tail.strip():
                fence = None
        elif fence is None:
            match = _HEADING.match(content)
            if match:
                # Закрывающие решётки ATX отделены пробелом; C# остаётся C#.
                result[number] = _ATX_CLOSING.sub("", match.group(1)).strip()
    return result


def _structure(source, entry, offsets, lines):
    # В индексе 0.6.0 сохранены строки символов и связей. Дополнительные
    # координаты извлекаем из того же проверенного текста без изменения схемы.
    if entry.status != "python":
        return {}, {}, {}
    try:
        tree = ast.parse(source.text, filename=entry.path)
    except (SyntaxError, ValueError, RecursionError):
        return {}, {}, {}

    def offset(node):
        # AST считает колонку в байтах UTF-8, SearchHit — в символах.
        prefix = lines[node.lineno - 1].encode("utf-8")[:node.col_offset]
        return offsets[node.lineno - 1] + len(prefix.decode("utf-8"))

    module = code_index._module(entry.path)
    package = module if Path(entry.path).stem == "__init__" else module.rpartition(".")[0]
    ends, imports, definitions = {}, {}, {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            ends[node.lineno] = max(ends.get(node.lineno, node.lineno), node.end_lineno or node.lineno)
            for alias, target in zip(node.names, code_index._import_targets(node, package)):
                imports.setdefault((node.lineno, target), []).append(offset(alias))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            first = min([node.lineno, *(d.lineno for d in node.decorator_list)])
            key = first, node.end_lineno or node.lineno, node.name
            definitions[key] = offset(node)
    return ends, imports, definitions


def _file_chunks(pid, version, source, entry):
    lines = list(_LINE.finditer(source.text))
    offsets = [line.start() for line in lines]
    text_lines = [line.group() for line in lines]
    boundaries = {0, len(source.text)}
    headings = _headings(text_lines) if Path(entry.path).suffix.lower() == ".md" else {}
    if headings:
        boundaries.update(offsets[line - 1] for line in headings)
    for symbol in entry.symbols:
        if symbol.start_line <= len(offsets):
            boundaries.add(offsets[symbol.start_line - 1])
        if symbol.end_line < len(offsets):
            boundaries.add(offsets[symbol.end_line])
    import_ends, import_offsets, definition_offsets = _structure(source, entry, offsets, text_lines)
    for dep in entry.dependencies:
        if dep.kind == "import" and dep.line <= len(offsets):
            boundaries.add(offsets[dep.line - 1])
            end_line = import_ends.get(dep.line, dep.line)
            if end_line < len(offsets):
                boundaries.add(offsets[end_line])
    ordered = sorted(boundaries)
    position = 0
    for left, right in zip(ordered, ordered[1:]):
        base = bisect_right(offsets, left) - 1
        for start, end, first, last, column in _spans(source.text[left:right], _CHARS):
            fragment = source.text[left + start:left + end]
            if not fragment:
                continue
            first, last = first + base, last + base
            symbols = tuple(s for s in entry.symbols if s.start_line <= last and s.end_line >= first)
            heading = next((title for line, title in reversed(tuple(headings.items())) if line <= first), None)
            v = _values(pid, position, fragment, left + start, left + end, version=version,
                        lines=(first, last, column), kind="documentation" if Path(entry.path).suffix.lower() in
                        {".md", ".txt"} else "code")
            definitions = tuple(s for s in symbols if left + start <= definition_offsets.get(
                (s.start_line, s.end_line, s.name.rsplit(".", 1)[-1]), -1) < left + end)
            dependencies = []
            for dep in entry.dependencies:
                positions = import_offsets.get((dep.line, dep.target)) if dep.kind == "import" else None
                if positions:
                    # Для длинного импорта связь относится к тому срезу, где
                    # начинается нужное импортируемое имя, а не только к открывающей строке.
                    matched = any(left + start <= pos < left + end for pos in positions)
                else:
                    matched = first <= dep.line <= last
                if matched:
                    dependencies.append(dep)
            yield _Chunk(v, fragment, source.sha256, entry.path, entry, symbols, definitions,
                         tuple(dependencies), heading)
            position += 1


def _import_provenance(session, sequence):
    # Импортированный JSON формата 2 хранит метаданные ответа в сессии,
    # а не в LLMRequest. В прежних записях эти поля могут отсутствовать.
    metadata = session.import_metadata
    messages = metadata.get("messages") if isinstance(metadata, dict) else None
    details = messages.get(str(sequence)) if isinstance(messages, dict) else None
    if not isinstance(details, dict):
        return None, None
    def known(key):
        value = details.get(key)
        return value if isinstance(value, str) and value.strip() else None
    return known("model"), known("finish_reason")


def _pairs(db, pid, session_id, all_sessions, api_key_env=None):
    query = sa.select(m.Message, m.LLMRequest).join(m.ChatSession, m.ChatSession.id == m.Message.session_id)
    query = query.outerjoin(m.LLMRequest, sa.and_(m.LLMRequest.id == m.Message.request_id,
                                                m.LLMRequest.session_id == m.Message.session_id))
    query = query.where(m.ChatSession.project_id == pid)
    if not all_sessions:
        if session_id is None:
            return
        query = query.where(m.Message.session_id == session_id)
    query = query.order_by(m.Message.session_id, m.Message.sequence_number)
    previous = None
    sessions = {}
    for msg, request in db.execute(query):
        if msg.role == "user":
            previous = msg
            continue
        if previous is None:
            continue
        user, previous = previous, None
        if (msg.role != "assistant" or user.session_id != msg.session_id or
                user.sequence_number + 1 != msg.sequence_number or user.request_id != msg.request_id):
            continue
        if msg.request_id is not None:
            if request is None or request.status != "COMPLETED":
                continue
            model, reason = request.model_name, request.finish_reason
        else:
            if msg.session_id not in sessions:
                sessions[msg.session_id] = db.get(m.ChatSession, msg.session_id)
            model, reason = _import_provenance(sessions[msg.session_id], msg.sequence_number)
        if reason and reason.strip().casefold() in {"length", "content_filter", "tool_calls"}:
            continue
        try:
            policy = FilePolicy(api_key_env)
            policy.check_text(user.content, "вопрос из истории")
            policy.check_text(msg.content, "ответ из истории")
            for value in (model, reason):
                if value is not None:
                    policy.check_text(value, "метаданные ответа")
        except FileBlocked:
            continue
        yield user, msg, model, reason


def _message_chunks(db, pid, sid, all_sessions, *, assistant_only=False, api_key_env=None):
    for question, answer, model, reason in _pairs(db, pid, sid, all_sessions, api_key_env):
        for msg in (answer,) if assistant_only else (question, answer):
            for position, (start, end, _, _, _) in enumerate(_spans(msg.content, _CHARS)):
                fragment = msg.content[start:end]
                if not fragment:
                    continue
                values = _values(pid, position, fragment, start, end, message=msg.id, kind="message")
                values["chunk_metadata"].update(source_sha256=_hash(msg.content),
                                                question_sha256=_hash(question.content),
                                                answer_sha256=_hash(answer.content))
                yield _Chunk(values, fragment, _hash(msg.content), session_id=msg.session_id,
                             sequence_number=msg.sequence_number, role=msg.role, question_id=question.id,
                             question=question.content if msg.role == "assistant" else None,
                             created_at=msg.created_at, model=model, finish_reason=reason)



def _forms(name):
    if not name or name == "<dynamic>":
        return set()
    value = name.casefold()
    return {value, value.rsplit(".", 1)[-1]}


def _fts(chunks, terms):
    """FTS5 в памяти видит только проверенные источники текущей области."""
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("PRAGMA temp_store=MEMORY")
        try:
            conn.execute("CREATE VIRTUAL TABLE search USING fts5(body, labels)")
        except sqlite3.OperationalError as exc:
            if "no such module: fts5" in str(exc).casefold():
                return False, {}
            raise
        if not terms:
            return True, {}
        for i, chunk in enumerate(chunks):
            labels = " ".join([chunk.path or "", chunk.heading or "", *(s.name for s in chunk.symbols)])
            body = chunk.text if chunk.question is None else chunk.text + "\n" + chunk.question
            # Нормализация симметрична запросу (например, Straße → strasse).
            # Исходный текст, координаты и хеши при этом не изменяются.
            conn.execute("INSERT INTO search(rowid,body,labels) VALUES(?,?,?)",
                         (i + 1, body.casefold(), labels.casefold()))
        query = " OR ".join('"' + term.replace('"', '""') + '"' for term in sorted(terms))
        return True, {i - 1: rank for i, rank in conn.execute(
            "SELECT rowid, bm25(search) FROM search WHERE search MATCH ?", (query,))}


def _rank(chunks, query, fts_scores):
    terms = set(_WORD.findall(query.casefold()))
    related = set()
    entries = {c.path: c.entry for c in chunks if c.entry}
    for path, entry in entries.items():
        module = code_index._module(path)
        for dep in entry.dependencies:
            if dep.target_path in entries and (terms & (_forms(dep.source) | _forms(f"{module}.{dep.source}"))):
                related.add((dep.target_path, dep.target, dep.uncertain))
    ranked = []
    for i, chunk in enumerate(chunks):
        reasons = []
        priority = 5
        if chunk.entry:
            module = code_index._module(chunk.path)
            for symbol in chunk.symbols:
                names = _forms(symbol.name) | _forms(f"{module}.{symbol.name}")
                if terms & names:
                    definition = symbol in chunk.definitions
                    priority = min(priority, 0 if definition else 1)
                    reasons.append("Определение символа" if definition else "Область символа")
            if terms & {chunk.path.casefold(), Path(chunk.path).name.casefold(),
                        Path(chunk.path).stem.casefold(), module.casefold()} or chunk.path.casefold() in query.casefold():
                priority = min(priority, 2)
                reasons.append("Совпадение имени файла")
            for dep in chunk.dependencies:
                if terms & (_forms(dep.target) | _forms(dep.source) | _forms(f"{module}.{dep.source}")):
                    priority = min(priority, 3)
                    reasons.append("Статическая связь (неопределённая)" if dep.uncertain else "Статическая связь")
            for path, target, uncertain in sorted(related):
                if chunk.path == path and (any(target == f"{module}.{s.name}" for s in chunk.symbols)
                                            or target == module and chunk.values["position"] == 0):
                    priority = min(priority, 3)
                    reasons.append("Связанный источник (неопределённый)" if uncertain else "Связанный источник")
        if chunk.heading and terms & set(_WORD.findall(chunk.heading.casefold())):
            priority = min(priority, 2)
            reasons.append("Совпадение заголовка")
        if i in fts_scores:
            priority = min(priority, 4)
            reasons.append("Текст (FTS5)")
        if reasons:
            ranked.append((priority, fts_scores.get(i, float("inf")), i,
                           tuple(dict.fromkeys(reasons)), fts_scores.get(i)))
    return sorted(ranked)


def _matches(row, chunk):
    return all(getattr(row, name) == value for name, value in chunk.values.items())


def _scope_signature(chunks, row_ids, fts_available, hits):
    """Отпечаток всего проверенного узкого корпуса и его выдачи."""
    digest = sha256()

    def add(value):
        digest.update(json.dumps(value, default=str, sort_keys=True, ensure_ascii=False,
                                 separators=(",", ":")).encode("utf-8"))
        digest.update(b"\n")

    add(fts_available)
    for chunk in chunks:
        # Метаданные совпали с актуальной строкой и прочитанным источником.
        # В отпечаток входят также фрагменты за пределами limit; список
        # метаданных всего корпуса не сохраняется в результате предпросмотра.
        add((row_ids[chunk.key], chunk.path, chunk.source_sha256, chunk.values))
    add(tuple((hit.id, hit.reasons, hit.bm25) for hit in hits))
    return digest.hexdigest()


class SearchUnavailable(InputError):
    """Нет схемы поиска; ручной режим остаётся доступен."""


class SearchIndex:
    def __init__(self, database, *, base_dir=ROOT, api_key_env=None):
        path = Path(database).resolve()
        if not path.is_file():
            raise SearchUnavailable("База не найдена. Сначала выполните миграции Alembic.")
        self.database = path
        self.base_dir = Path(base_dir).resolve()
        self._key_policy = IndexKeyPolicy(self.base_dir, api_key_env)
        self._key_policy.names()
        self.engine = create_sqlite_engine(path)
        try:
            with self.engine.connect() as connection:
                if schema_revision(connection) not in SEARCH_REVISIONS:
                    raise SearchUnavailable("Для поиска нужна миграция Alembic 0005.")
        except BaseException:
            self.engine.dispose()
            raise
        self.factory = create_session_factory(self.engine)

    @property
    def api_key_env(self):
        return self._key_policy.names()

    @api_key_env.setter
    def api_key_env(self, names):
        self._key_policy.set_explicit(names)

    def __enter__(self):
        return self

    def close(self):
        self.engine.dispose()

    def __exit__(self, *exc):
        self.close()

    def _active(self, project_id, session_id, all_sessions):
        if session_id is not None or all_sessions:
            return session_id
        path = selection_path(self.base_dir, self.database)
        if not path.exists():
            return None
        binding = load_selection(path)
        return binding.session_id if binding.project_id == parse_id(project_id, "project_id") else None

    def _scope(self, db, project_id, session_id, names):
        pid = parse_id(project_id, "project_id")
        sid = parse_id(session_id, "session_id") if session_id is not None else None
        root = CodeIndex._root(db, pid, api_key_env=names)
        if sid is not None:
            session = db.get(m.ChatSession, sid)
            if session is None or session.project_id != pid:
                raise InputError("Диалог не относится к проекту.")
        return pid, sid, root

    @staticmethod
    def _collect(db, pid, sid, root, all_sessions, *, include_files=True,
                 include_history=True, assistant_only=False, api_key_env=None):
        current = []
        for file, version in CodeIndex._current(db, pid) if include_files else ():
            relative = Path(file.relative_path)
            if relative.is_absolute() or ".." in relative.parts:
                continue
            path = root / relative
            try:
                FilePolicy(api_key_env).check_text(file.relative_path, "путь поиска")
            except FileBlocked:
                continue
            source = CodeIndex._read(root, path, api_key_env=api_key_env)
            if (source is None or source.sha256 != version.sha256 or source.path != path
                    or version.parser_version != code_index.PARSER_VERSION):
                continue
            entry = CodeIndex._entry(db, file, version)
            if CodeIndex._allowed_entry(entry, api_key_env):
                current.append((version.id, source, entry))
        inventory = CodeIndex._inventory([entry for _, _, entry in current])
        chunks = []
        for version, source, entry in current:
            entry = replace(entry, dependencies=tuple(code_index._resolved(dep, inventory)
                                                       for dep in entry.dependencies))
            chunks.extend(_file_chunks(pid, version, source, entry))
        if include_history:
            chunks.extend(_message_chunks(db, pid, sid, all_sessions, assistant_only=assistant_only,
                                          api_key_env=api_key_env))
        return chunks

    @staticmethod
    def _rows(db, pid, sid, all_sessions, *, include_files=True, include_history=True,
              assistant_only=False, **_):
        messages = sa.select(m.Message.id).join(m.ChatSession).where(m.ChatSession.project_id == pid)
        if not all_sessions:
            messages = messages.where(m.Message.session_id == sid) if sid is not None else messages.where(sa.false())
        if assistant_only:
            messages = messages.where(m.Message.role == "assistant")
        query = sa.select(m.SearchChunk).where(m.SearchChunk.project_id == pid,
            sa.or_(m.SearchChunk.file_version_id.is_not(None) if include_files else sa.false(),
                   m.SearchChunk.message_id.in_(messages) if include_history else sa.false()))
        return db.scalars(query).all()

    @staticmethod
    def _verified(db, pid, sid, root, all_sessions, candidates, **options):
        latest = {chunk.key: chunk for chunk in SearchIndex._collect(db, pid, sid, root, all_sessions, **options)}
        result = []
        for chunk in candidates:
            now = latest.get(chunk.key)
            if now is not None and now == chunk:
                result.append(now)
        return result

    def refresh(self, project_id, *, session_id=None, all_sessions=False, force=False,
                use_active=True) -> SearchUpdate:
        if type(all_sessions) is not bool or type(use_active) is not bool:
            raise InputError("Явно укажите область истории.")
        names, stamp = self._key_policy.snapshot()
        if use_active:
            session_id = self._active(project_id, session_id, all_sessions)
        # Проверяем область до изменения индекса кода.
        with self.factory() as db:
            pid, sid, _ = self._scope(db, project_id, session_id, names)
            # Удаление файла в CodeIndex каскадно удаляет его фрагменты.
            # Считаем их до обновления кода, не затрагивая другие диалоги.
            before_ids = {row.id for row in self._rows(db, pid, sid, all_sessions)}
        # Унаследованные из профилей имена не становятся явными во вложенном индексе.
        with CodeIndex(self.database, _key_policy=self._key_policy) as index:
            index.refresh(pid, force=force)
        with self.factory.begin() as db:
            pid, sid, root = self._scope(db, pid, sid, names)
            options = dict(api_key_env=names)
            chunks = self._collect(db, pid, sid, root, all_sessions, **options)
            chunks = self._verified(db, pid, sid, root, all_sessions, chunks, **options)
            existing = {(r.file_version_id, r.message_id, r.position): r for r in self._rows(db, pid, sid, all_sessions)}
            added = unchanged = 0
            removed = len(before_ids - {row.id for row in existing.values()})
            pending = []
            for chunk in chunks:
                row = existing.pop(chunk.key, None)
                if row is not None and _matches(row, chunk):
                    unchanged += 1
                    continue
                if row is not None:
                    db.delete(row)
                    removed += 1
                pending.append(m.SearchChunk(**chunk.values))
                added += 1
            for row in existing.values():
                db.delete(row)
                removed += 1
            db.flush()
            db.add_all(pending)
            db.flush()
            self._key_policy.ensure_current(names, stamp)
        return SearchUpdate(added, unchanged, removed)

    def _embedding_scope(self, db, pid, sid, all_sessions, names):
        from .semantic import document

        _, _, root = self._scope(db, pid, sid, names)
        rows = {(r.file_version_id, r.message_id, r.position): r
                for r in self._rows(db, pid, sid, all_sessions)}
        result = {}
        policy = FilePolicy(names)
        for chunk in self._collect(db, pid, sid, root, all_sessions, api_key_env=names):
            row = rows.get(chunk.key)
            if row is not None and _matches(row, chunk):
                text = document(chunk)
                policy.check_text(text, "вход эмбеддинга")
                result[row.id] = chunk, _hash(text)
        return root, result

    def refresh_embeddings(self, project_id, provider, *, session_id=None, all_sessions=False, use_active=True):
        """Только явное обновление. Запросы к модели вне читающей и пишущей транзакций."""
        from .semantic import EmbeddingUpdate, SQLiteVectorStore, check_profile, document, encode

        if type(all_sessions) is not bool or type(use_active) is not bool:
            raise InputError("Явно укажите область истории.")
        profile = provider.profile
        profile.validate()
        configured = check_profile(self.base_dir, profile)
        space = profile.space_id
        names, stamp = self._key_policy.snapshot()
        keys = (names,) if isinstance(names, str) else tuple(names)
        if profile.api_key_env:
            keys += (profile.api_key_env,)
        for label in (profile.model, profile.revision):
            FilePolicy(keys).check_text(label, "метаданные эмбеддинга")
        if use_active:
            session_id = self._active(project_id, session_id, all_sessions)
        store = SQLiteVectorStore()
        with self.factory() as db:
            pid, sid, root = self._scope(db, project_id, session_id, names)
            root, snapshot = self._embedding_scope(db, pid, sid, all_sessions, keys)
            expected = {uid: value[1] for uid, value in snapshot.items()}
            current = dict(store.read(db, pid, profile, expected))

        def verify(db):
            if (provider.profile != profile or profile.space_id != space or
                    self._embedding_scope(db, pid, sid, all_sessions, keys) != (root, snapshot)):
                raise InputError("Изменился профиль или источник эмбеддингов. Повторите индексацию.")
            self._key_policy.ensure_current(names, stamp)
            check_profile(self.base_dir, profile, required=configured)

        cached = {expected[uid]: blob for uid, blob in current.items()}
        pending = {key: document(chunk) for chunk, key in snapshot.values() if key not in cached}
        hashes = list(pending)
        # Gemini выполняет по одному запросу на документ.
        size = 1 if profile.provider == "gemini_native" else profile.batch_size
        for offset in range(0, len(hashes), size):
            batch = hashes[offset:offset + size]
            with self.factory() as db:
                verify(db)
            texts = [pending[key] for key in batch]
            for text in texts:
                FilePolicy(keys).check_text(text, "вход эмбеддинга")
            check_profile(self.base_dir, profile, required=configured)
            try:
                values = provider.embed_documents(texts)
            except Exception:
                raise InputError("Не удалось векторизовать документы. Индекс не изменён.") from None
            if not isinstance(values, (list, tuple)) or len(values) != len(batch):
                raise InputError("Неверное число эмбеддингов в пакете.")
            for key, vector in zip(batch, values):
                cached[key] = encode(vector, profile.dimension)

        updates = [(uid, key, cached[key]) for uid, key in expected.items() if uid not in current]
        with self.factory.begin() as db:
            verify(db)
            store.write(db, profile, updates)
            if updates:
                verify(db)
        return EmbeddingUpdate(len(pending), len(updates) - len(pending), len(current))

    def require_semantic_index(self, project_id, embedding_profile: str, *, session_id=None,
                               all_sessions=False, include_files=True, include_history=True) -> None:
        """Проверить явную область и все её векторы до обращения к провайдеру."""
        from .embeddings import load_embedding_profile
        from .semantic import SQLiteVectorStore, check_profile, document
        from .settings.profiles import config_dir

        if (any(type(flag) is not bool for flag in (all_sessions, include_files, include_history))
                or all_sessions and session_id is not None):
            raise InputError("Явно укажите одну область поиска.")
        names, stamp = self._key_policy.snapshot()
        try:
            profile = load_embedding_profile(embedding_profile, config_dir(self.base_dir) / "models.yaml")
        except (OSError, ValueError):
            raise InputError("Недоступен профиль эмбеддингов.") from None
        keys = (names,) if isinstance(names, str) else tuple(names)
        if profile.api_key_env:
            keys += (profile.api_key_env,)
        options = dict(include_files=include_files, include_history=include_history, api_key_env=keys)
        error = "Индекс эмбеддингов пуст или неполон. Обновите его для выбранной области."
        with self.factory() as db:
            pid, sid, root = self._scope(db, project_id, session_id, keys)
            SQLiteVectorStore.require_schema(db)
            rows = {(r.file_version_id, r.message_id, r.position): r
                    for r in self._rows(db, pid, sid, all_sessions, **options)}
            expected = {}
            policy = FilePolicy(keys)
            for chunk in self._collect(db, pid, sid, root, all_sessions, **options):
                row = rows.get(chunk.key)
                if row is None or not _matches(row, chunk):
                    raise InputError(error)
                text = document(chunk)
                policy.check_text(text, "вход эмбеддинга")
                expected[row.id] = _hash(text)
            if not expected or {uid for uid, _ in SQLiteVectorStore().read(db, pid, profile, expected)} != expected.keys():
                raise InputError(error)
        self._key_policy.ensure_current(names, stamp)
        check_profile(self.base_dir, profile, required=True)

    def prepare_semantic(self, project_id, text, embedding_profile, *, session_id=None,
                         mode="hybrid", rerank=False, task_path=None, explicit_request_id=False):
        """Единственная явная точка получения вектора запроса по имени профиля."""
        from .embeddings import create_embedding_provider, load_embedding_profile
        from .semantic import SQLiteVectorStore, SemanticQuery, check_profile
        from .settings.profiles import config_dir

        if mode not in ("semantic", "hybrid") or type(rerank) is not bool:
            raise InputError("Некорректный режим поиска или ранжирования.")
        if not isinstance(text, str) or not text.strip():
            raise InputError("Нужен непустой запрос.")
        names, stamp = self._key_policy.snapshot()
        with self.factory() as db:
            self._scope(db, project_id, session_id, names)
            SQLiteVectorStore.require_schema(db)
        path = config_dir(self.base_dir) / "models.yaml"
        profile = load_embedding_profile(embedding_profile, path)
        if explicit_request_id and not profile.is_local:
            raise InputError("Для внешнего профиля и UUID запроса заранее подготовьте SemanticQuery.")
        provider = create_embedding_provider(profile)
        self._key_policy.ensure_current(names, stamp)
        FilePolicy(names).check_text(text, "поисковый запрос")
        FilePolicy(profile.api_key_env).check_text(text, "поисковый запрос")
        if task_path is not None:
            try:
                current = FilePolicy(names).require(task_path)
                if current.read_text("utf-8-sig").strip() != text or FilePolicy(names).require(task_path) != current:
                    raise ValueError
            except (OSError, ValueError):
                raise InputError("Файл задачи изменился или недоступен.") from None
        check_profile(self.base_dir, profile, required=True)
        if provider.profile != profile:
            raise InputError("Провайдер не соответствует выбранному профилю.")
        try:
            vector = provider.embed_query(text)
        except Exception:
            raise InputError("Не удалось векторизовать поисковый запрос.") from None
        self._key_policy.ensure_current(names, stamp)
        check_profile(self.base_dir, profile, required=True)
        return SemanticQuery.from_vector(profile, text, vector, mode=mode, rerank=rerank)

    def search(self, project_id, query: str, *, session_id=None, all_sessions=False,
               limit=20, include_files=True, include_history=True, assistant_only=False,
               use_active=True, pinned=(), _inspect_ids=(), _require_pins=True,
               _allowed_paths: frozenset[str] | None = None, semantic=None) -> SearchResult:
        """Поиск и явные закрепления в одной проверяемой области."""
        if any(type(value) is not bool for value in (all_sessions, include_files, include_history,
                                                       assistant_only, use_active, _require_pins)):
            raise InputError("Явно укажите область поиска.")
        if not isinstance(pinned, (tuple, list)):
            raise InputError("Закрепления должны быть списком UUID.")
        pinned = tuple(dict.fromkeys(parse_id(value, "UUID фрагмента") for value in pinned))
        inspected_ids = tuple(dict.fromkeys(parse_id(value, "UUID фрагмента") for value in _inspect_ids))
        if _allowed_paths is not None and (type(_allowed_paths) is not frozenset
                or any(type(path) is not str for path in _allowed_paths)):
            raise InputError("Некорректная область файлового поиска.")
        names, stamp = self._key_policy.snapshot()
        options = dict(include_files=include_files, include_history=include_history,
                       assistant_only=assistant_only, api_key_env=names)
        if not isinstance(query, str) or not query.strip() or type(limit) is not int or limit <= 0:
            raise InputError("Нужны непустой запрос и положительный лимит поиска.")
        FilePolicy(names).check_text(query, "поисковый запрос")
        if semantic is not None:
            from .semantic import SemanticQuery, SQLiteVectorStore, check_profile, combine, document
            if not isinstance(semantic, SemanticQuery):
                raise InputError("Ожидается подготовленный SemanticQuery.")
            semantic.validate(query)
            configured = check_profile(self.base_dir, semantic.profile)
            store = SQLiteVectorStore()
            if semantic.profile.api_key_env:
                keys = (names,) if isinstance(names, str) else tuple(names)
                options["api_key_env"] = (*keys, semantic.profile.api_key_env)
        if use_active:
            session_id = self._active(project_id, session_id, all_sessions)
        with self.factory() as db:
            pid, sid, root = self._scope(db, project_id, session_id, names)
            rows = {(r.file_version_id, r.message_id, r.position): r for r in self._rows(db, pid, sid, all_sessions, **options)}
            chunks = [c for c in self._collect(db, pid, sid, root, all_sessions, **options)
                      if c.key in rows and _matches(rows[c.key], c)]
            row_ids = {c.key: rows[c.key].id for c in chunks}
            if _allowed_paths is not None:
                # Узкая область до ранжирования и отсечения по limit.
                # Явные закрепления сохраняются только из проверенной области проекта.
                chunks = [c for c in chunks if c.path in _allowed_paths or row_ids[c.key] in pinned]
        terms = set(re.findall(r"\w+", query.casefold(), re.UNICODE))
        # Проверяем не только сами результаты, но и все источники связей
        # и корпус BM25. При изменении ранжируем только сохранившиеся
        # проверенные фрагменты. Число попыток ограничено: если источники
        # продолжают меняться, безопаснее не выдавать устаревшие причины.
        for _ in range(2):
            # Закрепления вне необязательной области остаются в общем
            # наборе проверки UUID и актуальности, но не образуют корпус
            # BM25 и не служат источниками причин автоматического отбора.
            # Закреплённый фрагмент внутри области уже входит в её корпус.
            rank_positions = None
            corpus = chunks
            if _allowed_paths is not None:
                rank_positions = [i for i, chunk in enumerate(chunks) if chunk.path in _allowed_paths]
                corpus = [chunks[i] for i in rank_positions]
            if semantic is not None and semantic.mode == "semantic":
                fts_available, _ = _fts((), set())
                ranked = _rank(corpus, query, {}) if semantic.rerank else []
            else:
                fts_available, scores = _fts(corpus, terms)
                ranked = _rank(corpus, query, scores)
            if semantic is not None:
                ids = [row_ids[c.key] for c in corpus]
                expected = {uid: _hash(document(c)) for uid, c in zip(ids, corpus)}
                with self.factory() as db:
                    similarities = store.scores(db, pid, semantic, expected)
                ranked = combine(semantic, ids, similarities, ranked)
            if rank_positions is not None:
                # После ранжирования возвращаем координаты полного набора
                # для проверки, закреплений и прежнего отсечения по limit.
                ranked = [(priority, rank, rank_positions[i], reasons, score)
                          for priority, rank, i, reasons, score in ranked]
            with self.factory() as db:
                pid, sid, root = self._scope(db, pid, sid, names)
                # В узкой области проверяем весь текущий набор заново,
                # в том числе появившиеся за время ранжирования фрагменты.
                # Прежний поиск без заданной области сохраняет проверку
                # только первоначального списка кандидатов.
                if _allowed_paths is None:
                    latest = self._verified(db, pid, sid, root, all_sessions, chunks, **options)
                else:
                    latest = self._collect(db, pid, sid, root, all_sessions, **options)
                rows = {(r.file_version_id, r.message_id, r.position): r for r in self._rows(db, pid, sid, all_sessions, **options)}
                checked = {}
                valid, valid_ids = [], {}
                for now in latest:
                    row = rows.get(now.key)
                    if (row is None or (_allowed_paths is None and row.id != row_ids[now.key])
                            or not _matches(row, now)):
                        continue
                    if _allowed_paths is not None and now.path not in _allowed_paths and row.id not in pinned:
                        continue
                    if now.path is not None:
                        if now.path not in checked:
                            source = CodeIndex._read(root, root / now.path, api_key_env=names)
                            checked[now.path] = (source is not None and source.path == root / now.path
                                                 and source.sha256 == now.source_sha256)
                        if not checked[now.path]:
                            continue
                    valid.append(now)
                    valid_ids[now.key] = row.id
                if semantic is not None and valid == chunks:
                    if similarities != store.scores(db, pid, semantic, expected):
                        raise InputError("Векторный индекс изменился. Повторите поиск.")
            same_ids = _allowed_paths is None or all(row_ids.get(key) == uid for key, uid in valid_ids.items())
            if valid == chunks and same_ids:
                positions = {row_ids[chunk.key]: i for i, chunk in enumerate(valid)}
                if _require_pins and any(uid not in positions for uid in pinned):
                    raise InputError("Закреплённый фрагмент недоступен в выбранной области или устарел.")
                by_position = {i: (reasons, score) for _, _, i, reasons, score in ranked}

                def inspected(uid):
                    i = positions[uid]
                    reasons, score = by_position.get(i, ((), None))
                    if uid in pinned:
                        reasons = ("Закреплён пользователем", *reasons)
                    return valid[i].hit(uid, reasons, score)

                hits = [inspected(uid) for uid in pinned if uid in positions]
                automatic = [(i, reasons, score) for _, _, i, reasons, score in ranked
                             if row_ids[valid[i].key] not in pinned]
                hits.extend(valid[i].hit(row_ids[valid[i].key], reasons, score)
                            for i, reasons, score in automatic[:limit])
                # Проверяем уже известные UUID вне отсечения списка. Это не
                # дополнительные автоматические кандидаты для отбора.
                known = tuple(inspected(uid) for uid in inspected_ids if uid in positions)
                signature = (_scope_signature(valid, valid_ids, fts_available, hits)
                             if _allowed_paths is not None else None)
                result = SearchResult(tuple(hits), fts_available, known, signature)
                self._key_policy.ensure_current(names, stamp)
                if semantic is not None:
                    check_profile(self.base_dir, semantic.profile, required=configured)
                return result
            chunks = valid
            if _allowed_paths is not None:
                row_ids = valid_ids
        if _allowed_paths is not None:
            # При повторном изменении узкого корпуса нельзя выдавать
            # пустой список как подтверждённый снимок материалов.
            self._key_policy.ensure_current(names, stamp)
            raise SearchUnavailable("Область поискового индекса изменилась. Повторите поиск.")
        if pinned and _require_pins:
            raise InputError("Закреплённый фрагмент недоступен в выбранной области или устарел.")
        self._key_policy.ensure_current(names, stamp)
        return SearchResult((), fts_available)
