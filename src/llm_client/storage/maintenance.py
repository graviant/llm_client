"""Явное обслуживание SQLite: ни пути по умолчанию, ни создания исходного файла."""
from __future__ import annotations

from contextlib import closing
from hashlib import sha256
from pathlib import Path
import os
import sqlite3

from . import database
from .coord_schema import PARENTS
from .schema_guard import verify

REVISIONS = frozenset((*PARENTS, *PARENTS.values()))


def local_file(value, *, existing=True):
    if not isinstance(value, (str, Path)) or not Path(value).is_absolute():
        raise ValueError("Явно укажите абсолютный путь на локальном томе")
    try:
        path = Path(value).resolve(strict=existing)
        if existing and not path.is_file() or not database._local_wal(path):
            raise ValueError("Нужен файл на проверенном локальном томе")
        if not existing and (not path.parent.is_dir() or path.exists() or Path(value).is_symlink()):
            raise ValueError("Назначение должно быть новым файлом в существующей папке")
    except OSError:
        raise ValueError("Не удалось подтвердить путь к SQLite") from None
    return path


def connect(path, *, writable=False):
    mode = "rw" if writable else "ro"
    db = sqlite3.connect(path.as_uri() + "?mode=" + mode, uri=True, timeout=30.0, isolation_level=None)
    try:
        db.execute("PRAGMA foreign_keys=ON")
        if db.execute("PRAGMA foreign_keys").fetchone() != (1,):
            raise ValueError("SQLite не включил внешние ключи")
        return db
    except BaseException:
        db.close()
        raise


def manifest(connection):
    """Ведомость без содержимого строк. SQLite возвращает ровно пять типов данных."""
    result = {}
    names = connection.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
    for name, in names:
        quoted = '"' + name.replace('"', '""') + '"'
        info = connection.execute(f"PRAGMA table_info({quoted})")
        keys = [row[1] for row in sorted(info, key=lambda row: row[5]) if row[5]]
        if not keys:
            raise ValueError("Не задан ключ для сверки строк")
        order = ", ".join('"' + key.replace('"', '""') + '"' for key in keys)
        digest = sha256()
        count = 0
        for row in connection.execute(f"SELECT * FROM {quoted} ORDER BY {order}"):
            count += 1
            for value in row:
                data = value if isinstance(value, bytes) else repr(value).encode("utf8")
                digest.update(type(value).__name__.encode("ascii"))
                digest.update(len(data).to_bytes(8, "big"))
                digest.update(data)
        result[name] = count, digest.hexdigest()
    return result


def _snapshot(path):
    with closing(connect(path)) as db:
        db.execute("BEGIN")
        return verify(db, REVISIONS), manifest(db)


def backup_database(source: Path, destination: Path) -> None:
    """Резервирование и восстановление в новый файл. Сравниваем данные, а не номера страниц."""
    source = local_file(source)
    destination = local_file(destination, existing=False)
    with closing(connect(source)) as db:
        db.execute("BEGIN")
        expected = verify(db, REVISIONS), manifest(db)
        with destination.open("xb"):
            pass
        with closing(connect(destination, writable=True)) as copy:
            db.backup(copy)
    if _snapshot(destination) != expected or _snapshot(source) != expected:
        raise ValueError("После резервирования данные не совпадают. Не использовать копию")


def control_record(path: Path) -> dict:
    """Для хранения рядом с защищённой копией. Не содержит путей и пользовательских текстов."""
    from importlib.metadata import PackageNotFoundError, version

    path = local_file(path)
    revision, tables = _snapshot(path)
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    try:
        app_version = version("llm-client")
    except PackageNotFoundError:
        app_version = "исходное дерево"
    return {"app_version": app_version, "revision": revision, "file_sha256": digest.hexdigest(),
            "tables": {k: {"count": n, "sha256": h} for k, (n, h) in tables.items()}}


def _checkpoint(stage):
    pass


def migrate(context, metadata, target):
    """Только один явно выбранный шаг; весь DDL и версия в одной внешней транзакции."""
    import sqlalchemy as sa

    args = context.get_x_argument(as_dictionary=True)
    attributes = context.config.attributes
    if (context.is_offline_mode() or args.keys() - {"database", "maintenance", "allow_downgrade"}
            or len(args) != len(context.get_x_argument()) or set(context.get_head_revisions()) != {target}):
        raise ValueError("Для обслуживания нужна одна известная вершина и явные параметры")
    if args.get("maintenance", attributes.get("maintenance")) not in ("1", True):
        raise ValueError("Явно включите режим обслуживания")
    allow = args.get("allow_downgrade", attributes.get("allow_downgrade")) in ("1", True)
    checkpoint = attributes.get("checkpoint", _checkpoint)
    path = local_file(args.get("database", attributes.get("database_path")))
    identity = path.stat()
    parent = PARENTS[target]

    def open_checked(writable):
        if not os.path.samestat(identity, path.stat()):
            raise ValueError("Файл SQLite изменился между проверками")
        return connect(path, writable=writable)

    def run(writable, expected=None):
        engine = sa.create_engine("sqlite://", creator=lambda: open_checked(writable),
                                  poolclass=sa.pool.NullPool, hide_parameters=True)
        with engine.connect() as conn:
            conn.exec_driver_sql("BEGIN IMMEDIATE" if writable else "BEGIN")
            raw = conn.connection.driver_connection
            revision = verify(raw, (parent, target))
            if expected and revision != expected or not os.path.samestat(identity, path.stat()):
                raise ValueError("База изменилась после предварительной проверки")
            context.configure(connection=conn, target_metadata=metadata, render_as_batch=True,
                              transactional_ddl=True, checkpoint=checkpoint, allow_downgrade=allow)
            # get_revision_argument() уже раскрыл бы head. Нужна исходная цель до
            # преобразования, в том числе для программного вызова без cmd_opts.
            opts = context.get_context().opts
            action = getattr(opts["fn"], "__name__", "")
            destination = opts.get("destination_rev")
            if action in ("display_version", "retrieve_migrations") and destination is None:
                context.run_migrations()
                return None
            if not (action == "upgrade" and destination == target or
                    action == "downgrade" and allow and destination == parent and revision == target):
                raise ValueError("Запрещённый переход. Укажите точную цель своей секции Alembic")
            if not writable:
                return None if revision == destination else revision
            before = manifest(raw)
            context.run_migrations()
            checkpoint("after_version")
            verify(raw, (destination,))
            after = manifest(raw)
            if any(before[k] != after[k] for k in before.keys() & after.keys() - {"alembic_version"}):
                raise ValueError("Переход изменил данные существующих таблиц")
            checkpoint("before_commit")
            conn.commit()
            checkpoint("after_commit")
            return destination

    try:
        original = run(False)
        if original is not None:
            result = run(True, original)
            with closing(open_checked(False)) as db:
                verify(db, (result,))
    except (sqlite3.DatabaseError, sa.exc.SQLAlchemyError, OSError):
        raise ValueError("Ошибка обслуживания SQLite. Проверьте схему и состояние файла перед повтором") from None


def main():
    """Консоль обслуживания. Восстановление не перезаписывает исходник или рабочую БД."""
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Контроль и резервирование SQLite при остановленных писателях")
    commands = parser.add_subparsers(dest="action", required=True)
    for action, description in (("backup", "Создать новую копию"), ("restore", "Восстановить в новый файл"),
                                ("verify", "Сверить схему и напечатать контрольную ведомость")):
        sub = commands.add_parser(action, help=description)
        sub.add_argument("source", type=Path, help="Абсолютный путь к существующему файлу")
        if action != "verify":
            sub.add_argument("destination", type=Path, help="Абсолютный путь к новому файлу")
    options = parser.parse_args()
    try:
        if options.action != "verify":
            backup_database(options.source, options.destination)
        print(json.dumps(control_record(getattr(options, "destination", options.source)), sort_keys=True))
    except (OSError, sqlite3.DatabaseError, ValueError):
        parser.error("Обслуживание не завершено. Проверьте путь, структуру, целостность и права доступа")


if __name__ == "__main__":
    main()
