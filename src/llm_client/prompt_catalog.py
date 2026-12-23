"""Безопасный каталог системных инструкций."""
from pathlib import Path
import re

from .catalog import InputError
from .file_policy import FileBlocked, FilePolicy

DEFAULT_PROMPT = "analyst"
# Среди разрешённых имён без расширения эти устройства Windows недоступны.
_RESERVED_NAME = re.compile(r"(?:CON|PRN|AUX|NUL|(?:COM|LPT)[1-9¹²³])", re.IGNORECASE | re.ASCII)


class PromptCatalog:
    def __init__(self, base_dir: Path, policy: FilePolicy):
        self._directory = base_dir / "prompts"
        self._policy = policy

    def load(self, name: str | None = None) -> tuple[str, str]:
        chosen = DEFAULT_PROMPT if name is None else name
        if (not isinstance(chosen, str) or not re.fullmatch(r"[\w-]+", chosen)
                or _RESERVED_NAME.fullmatch(chosen)):
            raise InputError("Имя инструкции должно состоять из букв, цифр, дефисов и подчёркиваний без пути и расширения.")
        self._policy.check_text(chosen, "имя инструкции")
        try:
            directory = self._policy.require(self._directory, directory=True)
            path = self._policy.require(directory / f"{chosen}.md")
            if path.parent != directory:
                raise InputError("Инструкция находится за пределами каталога prompts.")
            if not path.is_file():
                raise InputError("Инструкция не найдена в каталоге prompts.")
            instruction = path.read_text("utf-8-sig").strip()
        except FileBlocked:
            raise
        except (OSError, UnicodeError) as exc:
            raise InputError("Не удалось прочитать инструкцию в UTF-8.") from exc
        if not instruction:
            raise InputError("Инструкция пуста или содержит только пробелы.")
        self._policy.check_text(instruction, "системная инструкция")
        return path.stem, instruction

    def names(self) -> list[str]:
        directory = self._policy.require(self._directory, directory=True)
        if not directory.is_dir():
            raise InputError("Каталог prompts не найден.")
        names = []
        for path in directory.iterdir():
            if path.suffix.casefold() != ".md":
                continue
            try:
                name, _ = self.load(path.stem)
            except (InputError, FileBlocked):
                continue
            names.append(name)
        return sorted(set(names))
