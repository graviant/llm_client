"""Сессия: история диалога и набор файлов.

В истории хранятся только задачи, ответы и списки файлов. Тексты файлов
не хранятся: при каждом запросе они читаются с диска заново.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

SESSION_VERSION = 2


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_manifest_digest(owner: str, files: list[str], hashes: list[str]) -> str:
    """Отпечаток упорядоченных источников пары, включая пустой набор."""
    data = json.dumps([owner, files, hashes], separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


@dataclass
class Session:
    path: Path
    files: list[Path] = field(default_factory=list)       # текущий набор файлов
    hashes: dict[str, str] = field(default_factory=dict)  # путь -> sha256 последней отправленной версии
    messages: list[dict] = field(default_factory=list)    # user/assistant + служебные поля
    created: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    replace_existing: bool = False  # перед сохранением сделать копию старого файла
    project_root: Path | None = None

    # ── загрузка и сохранение ──────────────────────────────────────────
    @classmethod
    def new(cls, path: Path, replace_existing: bool = True) -> "Session":
        return cls(path=path, replace_existing=replace_existing and path.exists())

    @classmethod
    def load(cls, path: Path, *, log=print) -> "Session":
        if not path.exists():
            return cls(path=path)
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            log("[warn] Сессия повреждена: начинаю новую. Старый файл сохранится как копия.")
            return cls.new(path)
        if not isinstance(data, dict) or data.get("version") != SESSION_VERSION:
            log("[warn] Сессия в старом формате: начинаю новую. Старый файл сохранится как копия.")
            return cls.new(path)
        entries = data.get("files", [])
        messages = data.get("messages", [])
        root = data.get("project_root")
        if (not isinstance(entries, list) or not isinstance(messages, list)
                or (root is not None and not isinstance(root, str))
                or any(not isinstance(f, dict) or not isinstance(f.get("path"), str)
                       or not f["path"] for f in entries)
                or any(not isinstance(m, dict) or not isinstance(m.get("content"), str)
                       or "role" not in m for m in messages)):
            log("[warn] Неверная структура сессии. Начинаю новую с резервной копией при сохранении.")
            return cls.new(path)
        files = [Path(f["path"]) for f in entries]
        hashes = {f["path"]: f.get("sha256", "") for f in entries}
        return cls(path=path, files=files, hashes=hashes, project_root=Path(root) if root else None,
                   messages=messages,
                   created=data.get("created", ""))

    def save(self, stamp: str) -> Path | None:
        """Атомарная запись. Возвращает путь копии, если старый файл заменён."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        backup = None
        if self.replace_existing and self.path.exists():
            backup = self.path.with_name(f"{self.path.stem}_{stamp}.json")
            shutil.copy2(self.path, backup)
            self.replace_existing = False
        data = {
            "version": SESSION_VERSION,
            "created": self.created,
            "project_root": str(self.project_root) if self.project_root else None,
            "files": [{"path": str(p), "sha256": self.hashes.get(str(p), "")} for p in self.files],
            "messages": self.messages,
        }
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)
        return backup

    # ── работа с содержимым ────────────────────────────────────────────
    def file_status(self, path: Path, sha: str) -> str:
        """'новый', 'изменён' или '' относительно последней отправки."""
        old = self.hashes.get(str(path))
        if old is None:
            return "новый"
        return "изменён" if old != sha else ""

    def transport_history(self) -> list[dict]:
        """История для API: только role и content."""
        return [{"role": m["role"], "content": m["content"]} for m in self.messages]

    def add_turn(self, task: str, sent_files: list[str], answer: str, **meta) -> None:
        now = datetime.now().isoformat(timespec="seconds")
        if "project_root_sha256" in meta and "source_hashes" in meta:
            meta["source_manifest_sha256"] = source_manifest_digest(
                meta["project_root_sha256"], sent_files, meta["source_hashes"])
        self.messages.append({"role": "user", "content": task, "files": sent_files, "time": now})
        self.messages.append({"role": "assistant", "content": answer, "time": now, **meta})
