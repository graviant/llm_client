"""Одинаковое представление ответа при первом и повторном экспорте."""
from __future__ import annotations

import os
from pathlib import Path
from uuid import uuid4

from .providers.base import Usage
from .storage.entities import StoredAnswer


def write_answer(path: Path, answer: StoredAnswer, *, overwrite: bool = False,
                 elapsed_seconds: float | None = None) -> Path:
    stats = answer.stats
    usage = Usage(stats.prompt_tokens, stats.completion_tokens, stats.total_tokens, stats.reasoning_tokens)
    if elapsed_seconds is None and stats.elapsed_ms is not None:
        elapsed_seconds = stats.elapsed_ms / 1000
    elapsed = "нет данных" if elapsed_seconds is None else f"{elapsed_seconds:.1f} c"
    text = (f"# Ответ {answer.profile_name}\n\nmodel: {answer.model_name}\n"
            f"finish_reason: {answer.finish_reason}\n"
            f"usage: {usage}\n"
            f"время: {elapsed}\n"
            f"файлы: {answer.file_count}\n\n---\n\n{answer.content}")
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_name(f".{uuid4()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        if overwrite:
            tmp.replace(path)
        else:
            # Публикуем готовый файл без перезаписи чужих правок даже при гонке.
            try:
                if os.name == "nt":
                    tmp.rename(path)
                else:
                    path.hardlink_to(tmp)
            except FileExistsError:
                if path.is_symlink() or path.read_bytes() != tmp.read_bytes():
                    raise FileExistsError("Markdown уже существует и отличается. Для замены укажите --overwrite") from None
    finally:
        tmp.unlink(missing_ok=True)
    return path
