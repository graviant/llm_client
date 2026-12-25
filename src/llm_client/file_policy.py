"""Правила отбора файлов. Экземпляр FilePolicy живёт один запрос."""
from __future__ import annotations

import fnmatch
import os
import re
import stat
from functools import lru_cache
from pathlib import Path


class FileBlocked(ValueError):
    """Файл или текст нельзя включить в запрос."""


class ContextChanged(ValueError):
    """Подготовленный контекст нельзя отправить после изменения источника."""


_DIRS = {
    ".git", ".hg", ".svn", ".idea", ".vscode", "__pycache__", ".venv", "venv",
    "node_modules", "sessions", "outputs", ".ssh", ".aws", ".gnupg", ".azure",
    ".kube", ".gcloud", "secrets", ".secrets",
}
_NAMES = (
    ".llmignore", ".gitignore", ".git-credentials", ".netrc", "_netrc", ".npmrc",
    ".pypirc", ".pgpass", ".htpasswd", ".dockerconfigjson", "auth.json",
    "id_rsa*", "id_dsa*", "id_ecdsa*", "id_ed25519*", "*.pem", "*.key", "*.p12",
    "*.pfx", "*.ppk", "*.jks", "*.keystore", "*.kdbx", "*.sqlite*", "*.db", "*.db-*",
    "credentials", "credentials.*", "*_credentials.*", "client_secret*",
    "service-account*.json", "service_account*.json", "secret.*", "secrets.*",
    "tokens.*", "token.*", "passwords.*", "api_key.*", "api_keys.*",
    "session*.json", "answer*.md",
)


def _matches(pattern: str, parts: tuple[str, ...]) -> bool:
    """* и ? ограничены одним компонентом пути, ** охватывает любое их число."""
    if "/" not in pattern:
        return fnmatch.fnmatchcase(parts[-1], pattern)
    tokens = pattern.lstrip("/").split("/")

    @lru_cache(None)
    def match(i: int, j: int) -> bool:
        if i == len(tokens):
            return j == len(parts)
        if tokens[i] == "**":
            return match(i + 1, j) or (j < len(parts) and match(i, j + 1))
        return (j < len(parts) and fnmatch.fnmatchcase(parts[j], tokens[i])
                and match(i + 1, j + 1))

    return match(0, 0)


def _is_link(path: Path) -> bool:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    return (stat.S_ISLNK(info.st_mode) or
            bool(getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT))


def _read_rules(folder: Path) -> list[tuple[str, bool]]:
    path = folder / ".llmignore"
    if _is_link(path):
        raise FileBlocked(f"Недопустимая ссылка на файл правил: {path}")
    try:
        text = path.read_text("utf-8-sig")
    except FileNotFoundError:
        return []
    except (OSError, UnicodeError) as exc:
        raise FileBlocked(f"Не удалось прочитать правила {path}") from exc
    rules = []
    for number, line in enumerate(text.splitlines(), 1):
        rule = line.strip().replace("\\", "/").casefold()
        if not rule or rule.startswith("#"):
            continue
        rule = rule.removeprefix("./")
        if not rule.strip("/") or rule.startswith("!") or ".." in rule.split("/") or ":" in rule:
            raise FileBlocked(f"Недопустимое правило {path}, строка {number}")
        rules.append((rule.rstrip("/"), rule.endswith("/")))
    return rules


class FilePolicy:
    def __init__(self, api_key_env: str | tuple[str, ...] | None = None):
        names = (api_key_env,) if isinstance(api_key_env, str) else api_key_env or ()
        self._api_keys = tuple(value for name in names if (value := os.getenv(name)))
        self._rules: dict[Path, list[tuple[str, bool]]] = {}
        self._directories: dict[Path, str | None] = {}

    def reason(self, path: Path, *, directory: bool = False) -> str | None:
        path = Path(os.path.abspath(path))
        try:
            self.check_text(str(path), "путь источника")
        except FileBlocked:
            # При сканировании защищённый путь пропускается без вывода имени.
            return "возможный секрет в пути"
        if path == path.parent:
            return None
        parent = path.parent
        if parent not in self._directories:
            self._directories[parent] = self.reason(parent, directory=True)
        if self._directories[parent]:
            return self._directories[parent]

        name = path.name.casefold().rstrip(" .")
        if name == "gcloud" and parent.name.casefold() == ".config":
            return "каталог учётных данных"
        if ":" in name or name.startswith(".env") or name in _DIRS:
            return "защищённое имя или каталог"
        if any(fnmatch.fnmatchcase(name, mask) for mask in _NAMES):
            return "защищённый файл"
        if _is_link(path):
            return "ссылка или точка повторной обработки"
        for folder in path.parents:
            if folder not in self._rules:
                self._rules[folder] = _read_rules(folder)
            if not self._rules[folder]:
                continue
            parts = tuple(p.casefold().rstrip(" .") for p in path.relative_to(folder).parts)
            for pattern, dirs_only in self._rules[folder]:
                if (directory or not dirs_only) and _matches(pattern, parts):
                    return "исключён по .llmignore"
        return None

    def require(self, path: Path, *, directory: bool = False) -> Path:
        # Проверяем исходное имя до resolve, затем канонический путь (включая 8.3).
        original = Path(os.path.abspath(path))
        # До диагностики с именем проверяем секреты в самом пути.
        self.check_text(str(original), "путь источника")
        reason = self.reason(original, directory=directory)
        if reason:
            raise FileBlocked(f"Передача запрещена ({reason}): {original}")
        resolved = path.resolve()
        self.check_text(str(resolved), "путь источника")
        if resolved != original:
            reason = self.reason(resolved, directory=directory)
            if reason:
                raise FileBlocked(f"Передача запрещена ({reason}): {original}")
        return resolved

    def check_text(self, text: str, source: str) -> None:
        if any(key in text for key in self._api_keys) or _MARKER.search(text):
            raise FileBlocked(f"Возможный секрет в источнике {source}. Отправка остановлена.")


# Дополнительная проверка явных признаков секрета в разрешённом тексте.
_MARKER = re.compile(
    r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----"
    r"|(?:pplx-|sk-|ghp_|github_pat_)[a-zA-Z0-9_-]{20,}"
    r"|AKIA[A-Z0-9]{16}"
    r"""|(?im:(?:^|[{,])[ \t]*(?:export\s+)?["']?(?:\w+_)?(?:api[_-]?key|access_token|client_secret|password)"""
    r"""["']?\s*[:=]\s*["']?[\w./+=~-]{12,}["']?[ \t]*(?:[,;}]|\r?$))"""
)
