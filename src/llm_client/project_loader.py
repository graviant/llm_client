"""Чтение исходников и подготовка материалов с координатами строк."""
import fnmatch
import hashlib
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypedDict

from .file_policy import FilePolicy

TEXT_EXTS = {".py", ".txt", ".md", ".bas", ".vba", ".sql", ".json", ".yaml", ".yml", ".xml", ".csv"}


@dataclass(frozen=True)
class Source:
    path: Path
    sha256: str
    encoding: str
    text: str = field(repr=False)
    snapshot: bytes | None = field(default=None, repr=False)


def read_source(path: Path, *, policy: FilePolicy | None = None, snapshot: bool = False) -> Source:
    policy = policy or FilePolicy()
    path = policy.require(path)
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1251", "latin-1"):  # Access/VBA часто cp1251
        try:
            text = raw.decode(enc)
            policy.check_text(text, path.name)
            return Source(path, hashlib.sha256(raw).hexdigest(), enc, text, raw if snapshot else None)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Не удалось прочитать {path}")


def read_text(path: Path, *, policy: FilePolicy | None = None) -> str:
    return read_source(path, policy=policy).text


def scan_project(root: Path, patterns: list[str] | None = None, *,
                 policy: FilePolicy | None = None, log=print) -> list[Path]:
    policy = policy or FilePolicy()
    root = policy.require(root, directory=True)
    files = []
    skipped = 0
    for folder, dirs, names in os.walk(root, topdown=True, followlinks=False):
        base = Path(folder)
        allowed = [d for d in dirs if not policy.reason(base / d, directory=True)]
        skipped += len(dirs) - len(allowed)
        dirs[:] = allowed
        for name in names:
            path = base / name
            if path.suffix.lower() not in TEXT_EXTS:
                continue
            if patterns and not any(fnmatch.fnmatch(name, p) for p in patterns):
                continue
            if policy.reason(path):
                skipped += 1
            elif path.is_file():
                files.append(path)
    if skipped:
        log(f"[ignore] Пропущено файлов и каталогов: {skipped}")
    return sorted(files)


class CodeChunk(TypedDict):
    name: str
    text: str
    start_line: int
    end_line: int
    start_column: int
    part: int
    total_parts: int


def common_root(files: list[Path]) -> Path | None:
    """Общий каталог для явного списка файлов, в том числе из старой сессии."""
    if not files:
        return None
    try:
        return Path(os.path.commonpath([p.parent for p in files]))
    except ValueError:  # разные диски Windows
        return None


def file_label(path: Path, root: Path | None, index: int) -> str:
    """Для внешних файлов не раскрываем модели абсолютные пути пользователя."""
    if root is not None and path.anchor.casefold() == root.anchor.casefold():
        return Path(os.path.relpath(path, root)).as_posix()
    # На разных дисках относительного пути нет. Метка не является путём на диске.
    return f"[внешний файл {index}] {path.name}"


# В отличие от splitlines(), не считаем переводом строки символы вроде \f.
_LINE = re.compile(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+$")


def _spans(text: str, limit: int) -> Iterator[tuple[int, int, int, int, int]]:
    """Начало и конец среза, первая и последняя строки, начальная колонка."""
    start = 0
    first = 1
    last = 0
    for last, match in enumerate(_LINE.finditer(text), 1):
        left, right = match.span()
        if right - start <= limit:
            continue
        if left > start:
            yield start, left, first, last - 1, 1
        start, first = left, last
        if right - left > limit:
            # Строка длиннее лимита. Все её части имеют один номер строки.
            while start < right:
                end = min(start + limit, right)
                if limit > 1 and end < right and text[end - 1:end + 1] == "\r\n":
                    end -= 1
                yield start, end, last, last, start - left + 1
                start = end
            first = last + 1
    if start < len(text):
        yield start, len(text), first, last, 1
    elif not text:
        yield 0, 0, 0, 0, 0


def build_chunks(files: list[Path], max_chars_per_chunk: int = 60_000, *,
                 project_root: Path | None = None, policy: FilePolicy | None = None,
                 log=print) -> list[CodeChunk]:
    """Лимит относится к исходному тексту до добавления заголовков и номеров."""
    if max_chars_per_chunk < 1:
        raise ValueError("max_chars_per_chunk должен быть положительным")
    policy = policy or FilePolicy()
    paths = [policy.require(p) for p in files]
    root = project_root.resolve() if project_root is not None else common_root(paths)
    return [chunk for index, path in enumerate(paths, 1)
            for chunk in split_source(read_source(path, policy=policy), file_label(path, root, index),
                                      max_chars_per_chunk, log=log)]


def normalize_ranges(ranges: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
    """Включительные координаты. Объединение не добавляет промежуточных строк."""
    if not isinstance(ranges, (tuple, list)) or len(ranges) > 1000:
        raise ValueError("Нужно не более 1000 диапазонов строк")
    for pair in ranges:
        if (not isinstance(pair, (tuple, list)) or len(pair) != 2
                or any(type(number) is not int for number in pair)
                or not 1 <= pair[0] <= pair[1] < 2**63):
            raise ValueError("Неверные границы строк")
    result = []
    for first, last in sorted(map(tuple, ranges)):
        if result and first <= result[-1][1] + 1:
            result[-1] = result[-1][0], max(result[-1][1], last)
        else:
            result.append((first, last))
    return tuple(result)


def _range_spans(text: str, limit: int, ranges: tuple[tuple[int, int], ...]):
    lines = enumerate(_LINE.finditer(text), 1)
    for first, last in ranges:
        for number, line in lines:
            if number == first:
                offset = line.start()
            if number == last:
                for start, end, left, right, column in _spans(text[offset:line.end()], limit):
                    yield offset + start, offset + end, first + left - 1, first + right - 1, column
                break
        else:
            raise ValueError("Диапазон выходит за границы исходника")


def split_source(source: Source, name: str, limit: int = 60_000, *, log=print,
                 ranges: tuple[tuple[int, int], ...] = ()) -> Iterator[CodeChunk]:
    if limit < 1:
        raise ValueError("Лимит фрагмента должен быть положительным")
    ranges = normalize_ranges(ranges)
    spans = list(_range_spans(source.text, limit, ranges) if ranges else _spans(source.text, limit))
    if len(spans) > 1:
        log(f"[file] {name}: фрагментов {len(spans)}")
    for part, (start, end, first, last, column) in enumerate(spans, 1):
        yield CodeChunk(name=name, text=source.text[start:end], start_line=first, end_line=last,
                        start_column=column, part=part, total_parts=len(spans))


def _heading(chunk: CodeChunk) -> str:
    title = chunk["name"]
    if not chunk["text"]:
        return f"{title} (пустой файл)"
    title += f" [строки {chunk['start_line']}-{chunk['end_line']}]"
    if chunk["total_parts"] > 1:
        title += f" [часть {chunk['part']}/{chunk['total_parts']}]"
    if chunk["start_column"] > 1:
        title += f" [с символа {chunk['start_column']}]"
    return title


def render_materials(chunks: list[CodeChunk]) -> str:
    """Нумерация с единицы по исходному файлу, включая пустые строки."""
    index, sections = [], []
    for chunk in chunks:
        heading = _heading(chunk)
        index.append(f"- {heading}: {len(chunk['text']):,} символов")
        lines = (m.group().rstrip("\r\n") for m in _LINE.finditer(chunk["text"]))
        body = "\n".join(f"{n} | {line}" for n, line in enumerate(lines, chunk["start_line"]))
        sections.append(f"===== {heading} =====\n{body}\n===== КОНЕЦ {chunk['name']} =====")
    return "Оглавление:\n" + "\n".join(index) + "\n\n" + "\n\n".join(sections)
