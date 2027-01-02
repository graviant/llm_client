"""Получение и проверка материалов поиска для одного запроса."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cached_property
from hashlib import sha256
import logging
from pathlib import Path
from threading import Lock
from typing import Callable
from uuid import UUID

from sqlalchemy.exc import SQLAlchemyError

from .catalog import InputError
from .context.builder import SearchMaterial, render_search
from .file_policy import FileBlocked, FilePolicy
from .project_loader import Source, _LINE, read_source
from .search_index import SearchHit, SearchIndex, SearchUnavailable
from .storage.entities import SearchDecision, SearchPlan

from .semantic import SemanticQuery

_warning_lock = Lock()
_warned_fts = False


def _warn_no_fts():
    global _warned_fts
    with _warning_lock:
        if _warned_fts:
            return
        _warned_fts = True
    logging.getLogger(__name__).warning(
        "FTS5 недоступен: лексический поиск ограничен именами, заголовками и связями.")


@dataclass(frozen=True)
class SearchValidation:
    invalid: frozenset[UUID]
    selected_ok: bool


@dataclass(frozen=True)
class SearchRequest:
    """Область поиска фиксируется по реальному диалогу, а не активному выбору."""

    database: Path | None
    base_dir: Path
    project_id: UUID | None
    session_id: UUID | None
    task: str = field(repr=False)
    include_files: bool = True
    include_history: bool = True
    all_sessions: bool = False
    limit: int = 20
    pinned: tuple[UUID, ...] = ()
    excluded: tuple[UUID, ...] = ()
    api_key_env: str | tuple[str, ...] | None = None
    allowed_paths: frozenset[str] | None = None
    semantic: SemanticQuery | None = field(default=None, repr=False)
    query_loader: Callable[[], SemanticQuery] | None = field(default=None, repr=False)

    @cached_property
    def _query(self):
        # Первый доступ после оценки обязательного ядра. Все последующие
        # проверки используют тот же вектор и не обращаются к провайдеру.
        return self.semantic if self.query_loader is None else self.query_loader()

    def _scope_options(self):
        options = {} if self.allowed_paths is None else {"_allowed_paths": self.allowed_paths}
        if self._query is not None:
            options["semantic"] = self._query
        return options

    def lookup(self) -> tuple[SearchPlan, tuple[SearchHit, ...]]:
        plan, hits, _ = self._lookup()
        return plan, hits

    def _lookup(self) -> tuple[SearchPlan, tuple[SearchHit, ...], str | None]:
        status, fts, message, hits, scope_signature = "ready", None, None, (), None
        try:
            if self.database is None or self.project_id is None:
                raise SearchUnavailable("Поиск недоступен без привязки к SQLite 0005.")
            with SearchIndex(self.database, base_dir=self.base_dir, api_key_env=self.api_key_env) as index:
                result = index.search(self.project_id, self.task, session_id=self.session_id,
                                      all_sessions=self.all_sessions, use_active=False,
                                      include_files=self.include_files, include_history=self.include_history,
                                      assistant_only=True, limit=self.limit, pinned=self.pinned,
                                      **self._scope_options())
                hits, fts = result.hits, result.fts_available
                if fts is False and (self._query is None or self._query.mode != "semantic"):
                    _warn_no_fts()
                if self.allowed_paths is not None:
                    scope_signature = result.scope_signature
                if not hits:
                    message = "Нет актуальных кандидатов; при необходимости обновите индекс командой search-index."
        except SearchUnavailable as exc:
            if self.semantic is not None or self.query_loader is not None:
                raise InputError("Семантический поиск требует доступной SQLite 0006.") from None
            if self.pinned:
                raise InputError("Закреплённый фрагмент недоступен: нет поискового индекса.") from None
            status, message = "unavailable", str(exc)
        plan = SearchPlan(status, fts, self.all_sessions, self.include_files,
                          self.include_history, self.limit, message=message)
        if self._query is not None:
            suffix = "+rerank" if self._query.rerank else ""
            plan = replace(plan, version=f"selection-3:{self._query.mode}{suffix}:{self._query.profile.space_id}")
        return plan, hits, scope_signature

    def validate(self, selected: tuple[SearchHit, ...], detailed: tuple[SearchHit, ...],
                 *, scope_signature: str | None = None) -> SearchValidation:
        """Проверяет причины, доступ и полный снимок узкой области."""
        scoped = self.allowed_paths is not None
        if self.query_loader is not None and "_query" not in self.__dict__:
            return SearchValidation(frozenset(h.id for h in detailed), False)
        if self._query is None and not scoped and not selected and not detailed and not self.pinned:
            return SearchValidation(frozenset(), True)
        known = tuple(dict.fromkeys(hit.id for hit in detailed))
        if scoped and scope_signature is None:
            return SearchValidation(frozenset(known), False)
        try:
            if self.database is None or self.project_id is None:
                raise SearchUnavailable("Нет поискового индекса.")
            with SearchIndex(self.database, base_dir=self.base_dir, api_key_env=self.api_key_env) as index:
                result = index.search(self.project_id, self.task, session_id=self.session_id,
                                      all_sessions=self.all_sessions, use_active=False,
                                      include_files=self.include_files, include_history=self.include_history,
                                      assistant_only=True, limit=self.limit, pinned=self.pinned,
                                      _inspect_ids=known, _require_pins=False, **self._scope_options())
        except (ValueError, OSError, SQLAlchemyError):
            # При невозможности подтвердить доступ не сохраняем подробности.
            return SearchValidation(frozenset(known), False)

        def same(hit, current):
            # BM25 может измениться при правке другого документа; текст,
            # происхождение и основания решения не должны стать устаревшими.
            return hit.id in current and replace(hit, bm25=None) == replace(current[hit.id], bm25=None)

        current = {hit.id: hit for hit in result.hits}
        inspected = {hit.id: hit for hit in result.inspected}
        invalid = frozenset(hit.id for hit in detailed if not same(hit, inspected))
        selected_ok = all(same(hit, current) for hit in selected) and all(uid in current for uid in self.pinned)
        if self._query is not None:
            original = tuple(uid for uid in known if uid not in self.excluded)
            latest = tuple(uid for uid in current if uid not in self.excluded)
            # Удаление исключённого кандидата допускает появление нового
            # в конце списка. Самого исключённого обезличиваем как прежде.
            removed = sum(uid in self.excluded and uid not in current for uid in known)
            if latest[:len(original)] != original or len(latest) > len(original) + removed:
                selected_ok = False
        if scoped and result.scope_signature != scope_signature:
            selected_ok = False
        return SearchValidation(invalid, selected_ok)


def current_source(path: Path, api_key_env: str | None, *, snapshot=False) -> Source:
    """Читает байты с новой политикой, затем снова проверяет канонический путь."""
    policy = FilePolicy(api_key_env)
    if policy.require(path) != path:
        raise FileBlocked("Изменился путь источника.")
    source = read_source(path, policy=policy, snapshot=snapshot)
    latest = FilePolicy(api_key_env)
    if latest.require(path) != path or source.path != path:
        raise FileBlocked("Изменился путь источника.")
    latest.check_text(source.text, "исходный файл")
    return source


def _display_text(text: str) -> str:
    # Ключ равен видимому содержимому без различия LF/CRLF и конечного
    # перевода строки. SHA-256 исходника и координаты не изменяются.
    return "\n".join(line.group().rstrip("\r\n") for line in _LINE.finditer(text))


def _covered_by_manual(text: str, manual_texts: tuple[str, ...]) -> bool:
    # Сравниваем непрерывный срез целых отображаемых строк. Частичное
    # совпадение внутри другой строки не считаем покрытием файла.
    return bool(text) and any(f"\n{text}\n" in f"\n{manual}\n" for manual in manual_texts)


def _render(hit: SearchHit, pinned: bool) -> SearchMaterial:
    if hit.source_kind == "message":
        model = hit.model or "неизвестна"
        finish = hit.finish_reason or "неизвестно"
        body = (f"===== ИСТОРИЧЕСКИЙ ОТВЕТ {hit.message_id} | диалог {hit.session_id} | "
                f"вопрос {hit.question_id} | сообщение {hit.sequence_number} | "
                f"символы {hit.start_char}-{hit.end_char} | модель {model} | завершение {finish} =====\n"
                f"{hit.text}\n===== КОНЕЦ ИСТОРИЧЕСКОГО ФРАГМЕНТА =====")
        return SearchMaterial(hit.id, body, ("message", hit.question_sha256, hit.answer_sha256, hit.text_sha256),
                              pinned, hit.message_id, hit.question_id, hit.question,
                              pair_key=(hit.question_sha256, hit.answer_sha256))
    lines = (m.group().rstrip("\r\n") for m in _LINE.finditer(hit.text))
    text = "\n".join(f"{n} | {line}" for n, line in enumerate(lines, hit.start_line))
    title = f"{hit.path} [строки {hit.start_line}-{hit.end_line}, колонка {hit.start_column}]"
    if hit.warning:
        title += f" | {hit.warning}"
    body = f"===== НАЙДЕННЫЙ ФРАГМЕНТ {title} =====\n{text}\n===== КОНЕЦ {hit.path} ====="
    display_hash = sha256(_display_text(hit.text).encode("utf-8")).hexdigest()
    return SearchMaterial(hit.id, body, ("file", display_hash), pinned)


def _decision(hit: SearchHit, *, pinned=False, reason="unavailable", tokens=0) -> SearchDecision:
    return SearchDecision(hit.id, False, reason, pinned, tokens,
        source_kind=hit.source_kind, path=hit.path, file_version_id=hit.file_version_id,
        session_id=hit.session_id, message_id=hit.message_id, question_id=hit.question_id,
        sequence_number=hit.sequence_number, start_char=hit.start_char, end_char=hit.end_char,
        start_line=hit.start_line, end_line=hit.end_line, start_column=hit.start_column,
        source_sha256=hit.source_sha256, text_sha256=hit.text_sha256,
        question_sha256=hit.question_sha256, answer_sha256=hit.answer_sha256,
        split_version=hit.split_version, historical=hit.historical,
        created_at=hit.created_at.isoformat() if hit.created_at else None,
        model=hit.model, finish_reason=hit.finish_reason, reasons=hit.reasons)


@dataclass
class Retrieval:
    plan: SearchPlan
    hits: dict[UUID, SearchHit] = field(repr=False)
    materials: tuple[SearchMaterial, ...] = field(repr=False)
    decisions: list[SearchDecision]
    sources: dict[UUID, Source] = field(repr=False)
    scope_signature: str | None = field(default=None, repr=False)

    def finish(self, selected, reasons) -> tuple[SearchPlan, tuple[SearchHit, ...]]:
        orders = {uid: i for i, uid in enumerate(selected)}
        decisions = tuple(replace(d, included=d.chunk_id in orders,
                                  order=orders.get(d.chunk_id), reason=reasons.get(d.chunk_id, d.reason))
                          for d in self.decisions)
        return replace(self.plan, decisions=decisions), tuple(self.hits[uid] for uid in selected)


def prepare_retrieval(request: SearchRequest, root: Path | None, manual: dict[Path, Source],
                      *, snapshot: bool, safety: float,
                      manual_ranges: dict[Path, tuple[tuple[int, int], ...]] | None = None) -> Retrieval:
    """Повторно проверяет кандидатов при построении плана, не сохраняет текст."""
    from .context_manager import estimate_tokens

    if request.allowed_paths is None:
        plan, hits = request.lookup()
        scope_signature = None
    else:
        plan, hits, scope_signature = request._lookup()
    decisions, materials, sources, eligible = [], [], {}, {}
    cached: dict[Path, Source] = {}
    manual_ranges = manual_ranges or {}
    restricted = {manual[path].sha256: ranges for path, ranges in manual_ranges.items()}
    whole = [source for path, source in manual.items() if path not in manual_ranges]
    manual_hashes = {source.sha256 for source in whole}
    manual_texts = tuple(_display_text(source.text) for source in whole)
    for hit in hits:
        pinned = hit.id in request.pinned
        outside_manual = False
        if hit.id in request.excluded:
            eligible[hit.id] = hit
            decisions.append(_decision(hit, reason="excluded"))
            continue
        try:
            if (hit.project_id != request.project_id or not hit.is_current
                    or request.allowed_paths is not None and not pinned and hit.path not in request.allowed_paths):
                raise FileBlocked("Источник вне области поиска.")
            policy = FilePolicy(request.api_key_env)
            policy.check_text(hit.text, "найденный фрагмент")
            if sha256(hit.text.encode("utf-8")).hexdigest() != hit.text_sha256:
                raise FileBlocked("Изменился хеш фрагмента.")
            if hit.source_kind == "message":
                if (not request.include_history or not hit.session_id or
                        (not request.all_sessions and hit.session_id != request.session_id)
                        or hit.role != "assistant" or hit.question is None or hit.question_id is None
                        or hit.message_id is None or not hit.answer_sha256 or hit.source_sha256 != hit.answer_sha256):
                    raise FileBlocked("История вне области поиска.")
                policy.check_text(hit.question, "вопрос истории")
                if sha256(hit.question.encode("utf-8")).hexdigest() != hit.question_sha256:
                    raise FileBlocked("Изменился хеш вопроса.")
                source = None
                duplicate_manual = False
            else:
                if not request.include_files or root is None or hit.path is None:
                    raise FileBlocked("Файлы исключены из поиска.")
                relative = Path(hit.path)
                if relative.anchor or ".." in relative.parts:
                    raise FileBlocked("Недопустимый путь фрагмента.")
                path = root / relative
                policy.check_text(hit.path, "путь фрагмента")
                if path in manual:
                    source = manual[path]
                else:
                    if path not in cached:
                        cached[path] = current_source(path, request.api_key_env, snapshot=snapshot)
                    source = cached[path]
                if (source.sha256 != hit.source_sha256 or source.encoding != hit.encoding or
                        source.text[hit.start_char:hit.end_char] != hit.text):
                    raise FileBlocked("Изменился источник фрагмента.")
                # Ручной выбор ограничивает выдачу даже при поиске по тому же
                # файлу. Закрепление вне границ нельзя молча считать покрытым.
                ranges = manual_ranges.get(path) if path in manual else restricted.get(source.sha256)
                if ranges:
                    outside_manual = (hit.start_line is None or hit.end_line is None
                                      or not any(first <= hit.start_line <= hit.end_line <= last
                                                 for first, last in ranges))
                    if outside_manual and pinned:
                        raise InputError("Закрепление выходит за выбранные вручную строки")
                duplicate_manual = bool(ranges) or path in manual or (not pinned and (
                    source.sha256 in manual_hashes or (hit.start_column == 1 and
                        _covered_by_manual(_display_text(hit.text), manual_texts))))
            material = _render(hit, pinned)
            rendered = render_search("", [material])
            policy.check_text(rendered, "найденные материалы")
            tokens = estimate_tokens(rendered, safety)
        except (FileBlocked, OSError, UnicodeError):
            if pinned:
                raise InputError("Закреплённый фрагмент изменился или недоступен.") from None
            # Не возвращаем даже метаданные отозванного или закрытого источника.
            decisions.append(SearchDecision(hit.id, False, "unavailable"))
            continue
        eligible[hit.id] = hit
        if duplicate_manual:
            reason = "outside_manual" if outside_manual else "duplicate_manual"
            decisions.append(_decision(hit, pinned=pinned, reason=reason, tokens=tokens))
            continue
        decisions.append(_decision(hit, pinned=pinned, tokens=tokens))
        materials.append(material)
        if source is not None:
            sources[hit.id] = source
    used = {d.chunk_id for d in decisions}
    decisions.extend(SearchDecision(uid, False, "excluded") for uid in request.excluded if uid not in used)
    return Retrieval(plan, eligible, tuple(materials), decisions, sources, scope_signature)
