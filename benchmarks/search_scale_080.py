"""Автономный замер SearchIndex на синтетических проектах, без LLM и сети."""
from argparse import ArgumentParser
from contextlib import nullcontext
from datetime import datetime, timezone
import gc
import json
from math import ceil
import os
from pathlib import Path
import platform
import sqlite3
from tempfile import TemporaryDirectory
from time import perf_counter
import tracemalloc
from unittest.mock import patch
from uuid import UUID

from alembic import command
from alembic.config import Config

os.environ["PYTHON_DOTENV_DISABLED"] = "1"
from llm_client import search_index as search
from llm_client.storage import models as m

ROOT = Path(search.__file__).resolve().parents[2]
SIZES = {"smoke": 3, "small": 10, "medium": 100, "large": 500}
SECTIONS = 10
PID, OTHER = UUID(int=1), UUID(int=2)
QUERY = "section0 payload"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def materialize(base, count):
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.attributes["database_path"] = base / "scale.sqlite3"
    command.upgrade(cfg, "0005")
    total = 0
    for folder, size in (("main", count), ("other", 1)):
        root = base / folder
        root.mkdir()
        for i in range(size):
            body = "".join(f"# section{j} unit{i}\n" +
                           f"Документ {i}, часть {j}. Контрольная строка payload.\n" * 8
                           for j in range(SECTIONS)).encode()
            (root / f"unit{i}.md").write_bytes(body)
            if folder == "main":
                total += len(body)
    return total


class NoModule(sqlite3.Connection):
    """Имитирует сборку SQLite без FTS5 только в поисковом модуле."""

    def execute(self, sql, *args):
        if sql.startswith("CREATE VIRTUAL TABLE search USING fts5"):
            raise sqlite3.OperationalError("no such module: fts5")
        return super().execute(sql, *args)


class BuildOnly(sqlite3.Connection):
    """Оставляет создание и заполнение, но не выполняет MATCH и BM25."""

    def execute(self, sql, *args):
        if sql.startswith("SELECT rowid, bm25(search)"):
            return ()
        return super().execute(sql, *args)


class MemoryDB:
    OperationalError = sqlite3.OperationalError

    def __init__(self, factory):
        self.factory = factory

    def connect(self, database):
        require(database == ":memory:", "Ожидалась временная таблица")
        return sqlite3.connect(database, factory=self.factory)


def stats(values):
    ordered = sorted(values)
    return {f"p{p}": round(ordered[ceil(len(ordered) * p / 100) - 1], 3)
            for p in (50, 95)}


def measure(call, repeats, deadline, before=None):
    samples, peaks = [], []
    for traced in (False, True):
        for _ in range(repeats if not traced else min(3, repeats)):
            require(perf_counter() < deadline, "Превышен лимит времени")
            if before:
                before()
            gc.collect()
            if traced:
                tracemalloc.start()
            try:
                start = perf_counter()
                call()
                elapsed = (perf_counter() - start) * 1000
                if traced:
                    peaks.append(tracemalloc.get_traced_memory()[1])
                else:
                    samples.append(elapsed)
            finally:
                if traced:
                    tracemalloc.stop()
            require(perf_counter() < deadline, "Превышен лимит времени")
    return dict(n=len(samples), ms=stats(samples), peak_python_bytes=max(peaks),
                memory_runs=len(peaks))


def run(base, size, repeats, limit, deadline):
    count = SIZES[size]
    total = materialize(base, count)
    with search.SearchIndex(base / "scale.sqlite3", base_dir=base) as index:
        with index.factory.begin() as db:
            for pid, name in ((PID, "main"), (OTHER, "other")):
                root = str(base / name)
                db.add(m.Project(id=pid, name=name, root_path=root, root_key=root,
                                 created_at=datetime.now(timezone.utc)))
        index.refresh(OTHER)
        def cold():
            result = index.refresh(PID)
            require(result.added == count * SECTIONS, "Неполный индекс")

        report = dict(size=size, files=count, chunks=count * SECTIONS, bytes=total,
                      limit=limit, query=QUERY)
        # Восстанавливаем исходное состояние между повторами вне таймера.
        def reset():
            with index.factory.begin() as db:
                db.query(m.ProjectFile).filter_by(project_id=PID).delete()

        report["refresh"] = measure(cold, repeats, deadline, before=reset)
        corpus = []
        original = search._fts

        def capture(chunks, terms):
            corpus.append((chunks, terms))
            return original(chunks, terms)

        def lookup():
            return index.search(PID, QUERY, limit=limit, use_active=False)

        with patch.object(search, "_fts", capture):
            result = lookup()
        require(result.fts_available and len(corpus) == 1 and
                len(corpus[0][0]) == count * SECTIONS, "Нет полного корпуса FTS5")
        with patch.object(search, "sqlite3", MemoryDB(BuildOnly)):
            report["fts_build"] = measure(lambda: original(*corpus[0]), repeats, deadline)
        corpus.clear()
        for enabled in (True, False):
            mode = "fts5" if enabled else "without_fts5"
            with nullcontext() if enabled else patch.object(search, "sqlite3", MemoryDB(NoModule)):
                def checked():
                    found = lookup()
                    expected = min(limit, count * (SECTIONS if enabled else 1))
                    require(found.fts_available is enabled and len(found.hits) == expected and
                            all(hit.project_id == PID for hit in found.hits), "Неверная выдача")

                checked()
                report[mode] = measure(checked, repeats, deadline)
        root = base / "main"
        (root / "unit0.md").unlink()
        (root / "unit1.md").write_bytes(b"# section0\npayload changed\n")
        for enabled in (True, False):
            with nullcontext() if enabled else patch.object(search, "sqlite3", MemoryDB(NoModule)):
                found = index.search(PID, QUERY, limit=count * SECTIONS, use_active=False)
                require(found.fts_available is enabled and
                        len(found.hits) == (count - 2) * (SECTIONS if enabled else 1) and
                        all(h.project_id == PID and h.path not in {"unit0.md", "unit1.md"}
                            for h in found.hits), "Нарушена изоляция или актуальность")
        return dict(report, controls="ok")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--size", choices=("small", "medium", "large", "all"), default="small")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--seconds", type=int, default=1800)
    args = parser.parse_args()
    if not (1 <= args.repeats <= 30 and 1 <= args.limit <= 100 and 1 <= args.seconds <= 7200):
        parser.error("Повторы 1..30, limit 1..100, время 1..7200 секунд")
    sizes = ["small", "medium", "large"] if args.size == "all" else [args.size]
    deadline = perf_counter() + args.seconds
    for size in (["smoke"] if args.smoke else sizes):
        with TemporaryDirectory(prefix="scale080-") as tmp:
            report = run(Path(tmp), size, 1 if args.smoke else args.repeats, args.limit, deadline)
            print(json.dumps(dict(report, python=platform.python_version(),
                                  sqlite=sqlite3.sqlite_version)), flush=True)


if __name__ == "__main__":
    main()
