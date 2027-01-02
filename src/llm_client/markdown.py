"""Одинаковое представление ответа при первом и повторном экспорте."""
from __future__ import annotations

import os
from pathlib import Path
from uuid import uuid4

from .pricing import format_cost, format_cost_reason
from .storage.entities import StoredAnswer
from .usage import UsageComparison


def render_answer(answer: StoredAnswer, *, elapsed_seconds: float | None = None) -> str:
    """Сформировать Markdown без создания файла на диске."""
    stats = answer.stats
    usage = stats.usage()
    comparison = UsageComparison.from_usage(answer.estimated_prompt_tokens, usage)
    if elapsed_seconds is None and stats.elapsed_ms is not None:
        elapsed_seconds = stats.elapsed_ms / 1000
    elapsed = "нет данных" if elapsed_seconds is None else f"{elapsed_seconds:.1f} c"
    billing = f"Стоимость: {format_cost(stats.cost_usd_nano)}\n"
    if stats.usage_details and stats.usage_details.get("cost_reason"):
        billing += f"Причина отсутствия стоимости: {format_cost_reason(stats.usage_details['cost_reason'])}\n"
    if answer.tariff is not None:
        rate = answer.tariff
        cached = answer.cached_tokens if answer.cached_tokens is not None else "—"
        billing += (f"Тариф: {rate.provider}, {rate.effective_from}, USD за 1 млн токенов. "
                    f"Вход {rate.input}, чтение кеша {rate.cached_input or rate.input}, "
                    f"ответ {rate.output}. Из кеша: {cached}. Источник: {rate.source}\n")
    return (f"# Ответ {answer.profile_name}\n\nmodel: {answer.model_name}\n"
            f"finish_reason: {answer.finish_reason}\n"
            f"usage: {usage}\n"
            f"Токены: {comparison.summary()}\n{billing}"
            f"время: {elapsed}\n"
            f"файлы: {answer.file_count}\n\n---\n\n{answer.content}")


def write_answer(path: Path, answer: StoredAnswer, *, overwrite: bool = False,
                 elapsed_seconds: float | None = None) -> Path:
    text = render_answer(answer, elapsed_seconds=elapsed_seconds)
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
