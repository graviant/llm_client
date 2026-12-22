"""Явный перенос одной сессии формата 2 без обращения к модели."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from uuid import UUID, uuid4

from .catalog import InputError, _title
from .context.history import SESSION_VERSION
from .file_policy import FilePolicy
from .storage import UnitOfWorkFactory
from .storage.entities import Message, SelectedFile, SessionInfo, SessionState


@dataclass(frozen=True)
class ImportResult:
    session: SessionInfo | None
    created: bool
    messages: int | None = None
    files: int | None = None
    skipped: int | None = None


def _offset(value: str | None) -> timezone | None:
    if value is None:
        return None
    if value == "UTC":
        return timezone.utc
    if not re.fullmatch(r"[+-](?:[01][0-9]|2[0-3]):[0-5][0-9]", value):
        raise InputError("Для --timezone укажите UTC или смещение ±HH:MM")
    delta = timedelta(hours=int(value[1:3]), minutes=int(value[4:]))
    return timezone(delta if value[0] == "+" else -delta)


def _date(value, zone: timezone | None) -> datetime:
    if not isinstance(value, str) or not re.fullmatch(
            r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:\.\d{1,6})?(?:Z|[+-](?:[01]\d|2[0-3]):[0-5]\d)?", value):
        raise InputError("Нужны дата и время ISO 8601 в created и time")
    try:
        date = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if date.tzinfo is not None or zone is not None:
            return date.replace(tzinfo=date.tzinfo or zone).astimezone(timezone.utc)
    except (ValueError, OverflowError):
        raise InputError("Некорректная дата в JSON") from None
    raise InputError("Для местного времени укажите --timezone (UTC или ±HH:MM)")


def _unique_fields(pairs: list) -> dict:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise InputError("Повторяющиеся поля в JSON-сессии")
    return fields


def _parse(raw: bytes) -> dict:
    try:
        data = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique_fields)
    except InputError:
        raise
    except (ValueError, RecursionError):
        raise InputError("Невозможно прочитать JSON в UTF-8") from None
    if (not isinstance(data, dict) or type(data.get("version")) is not int
            or data["version"] != SESSION_VERSION):
        raise InputError("Поддерживается только JSON формата 2")
    if (not isinstance(data.get("files"), list) or not isinstance(data.get("messages"), list)
            or (data.get("project_root") is not None and not isinstance(data["project_root"], str))):
        raise InputError("Неверная структура JSON-сессии")
    return data


def _history(rows: list, zone: timezone | None, policy: FilePolicy):
    if len(rows) % 2:
        raise InputError("Незавершённая пара сообщений")
    messages, details = [], {}
    for number, row in enumerate(rows, 1):
        role = "user" if number % 2 else "assistant"
        if (not isinstance(row, dict) or row.get("role") != role
                or not isinstance(row.get("content"), str) or not row["content"].strip()):
            raise InputError(f"Ожидалось непустое сообщение {role} под номером {number}")
        try:
            row["content"].encode("utf-8")
        except UnicodeEncodeError:
            raise InputError(f"Некорректный Unicode в сообщении {number}") from None
        policy.check_text(row["content"], "сообщение")
        messages.append(Message(uuid4(), number, role, row["content"], _date(row.get("time"), zone)))
        if role == "user":
            labels = row.get("files", [])
            if not isinstance(labels, list) or not all(isinstance(s, str) for s in labels):
                raise InputError("Неверный список материалов сообщения")
            for label in labels:
                policy.check_text(label, "метка файла")
            details[str(number)] = {"files": labels}
            continue
        meta = {}
        for key in ("profile", "model", "finish_reason"):
            if row.get(key) is not None:
                if not isinstance(row[key], str):
                    raise InputError(f"Неверное поле {key}")
                policy.check_text(row[key], key)
                meta[key] = row[key]
        if "usage" in row:
            usage = row["usage"]
            if not isinstance(usage, dict) or any(
                    k not in {"prompt", "completion", "total"} or type(v) is not int or v < 0
                    for k, v in usage.items()):
                raise InputError("Неверная статистика usage")
            meta["usage"] = usage
        details[str(number)] = meta
    return tuple(messages), details


def _files(entries: list, root: Path, policy: FilePolicy) -> tuple[SelectedFile, ...]:
    selected, seen = [], set()
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str) or not entry["path"].strip():
            raise InputError("Неверный путь в files")
        digest = entry.get("sha256", "")
        if not isinstance(digest, str) or (digest and not re.fullmatch("[0-9a-fA-F]{64}", digest)):
            raise InputError("Неверный SHA-256 в files")
        path = Path(entry["path"])
        if ".." in path.parts or (path.anchor and not path.is_absolute()) or path.is_reserved():
            continue
        candidate = root / path
        if not candidate.is_relative_to(root):
            continue
        try:
            target = policy.require(candidate)
            if not target.is_relative_to(root) or target in seen or not target.is_file():
                continue
            relative = target.relative_to(root).as_posix()
            policy.check_text(relative, "путь")
            if relative.startswith("[внешний файл "):
                continue
            with target.open("rb") as stream:
                stream.read(1)
        except (OSError, ValueError):
            continue
        seen.add(target)
        selected.append(SelectedFile(relative, digest.lower() or None))
    return tuple(selected)


def import_json(factory: UnitOfWorkFactory, source: Path, project_id: UUID,
                zone_name: str | None, title: str | None, as_new: bool, dry_run: bool) -> ImportResult:
    try:
        raw = source.read_bytes()
    except OSError:
        raise InputError("Не удалось прочитать файл сессии") from None
    digest = sha256(raw).hexdigest()
    with factory() as work:
        project = work.projects.get(project_id)
        if project is None:
            raise InputError("Проект не найден")
        existing = work.sessions.find_import(project_id, digest)
        if existing:
            return ImportResult(existing, False)
        work.sessions.check_import_schema()

    data = _parse(raw)
    zone = _offset(zone_name)
    created = _date(data.get("created"), zone)
    policy = FilePolicy()
    messages, details = _history(data["messages"], zone, policy)
    files = _files(data["files"], Path(project.root_path), policy)
    info = SessionInfo(uuid4(), project_id, _title(source.stem if title is None else title),
                       created, messages[-1].created_at if messages else created, import_hash=digest)
    key = sha256(str(source.resolve()).casefold().encode()).hexdigest()
    metadata = dict(source_key=key, created=data["created"], timezone=zone_name,
                    usage_source="json_v2", messages=details)
    counts = dict(messages=len(messages), files=len(files), skipped=len(data["files"]) - len(files))
    with factory() as work:
        if dry_run:
            saved = None
        else:
            saved = work.sessions.import_once(SessionState(info, files, messages), metadata)
            if saved.id != info.id:
                return ImportResult(saved, False)
        # После захвата записи SQLite видны и конкурирующие импорты другой версии.
        if work.sessions.related_import(info, key, data["created"]) and not as_new:
            raise InputError("Возможна изменённая копия. Для отдельного диалога укажите --as-new")
        if saved:
            work.commit()
    return ImportResult(saved, saved is not None, **counts)
