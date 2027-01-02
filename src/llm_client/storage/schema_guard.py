"""Сверка версии и структуры SQLite без изменения журнала или самой схемы."""
from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
import re
import sqlite3

from sqlalchemy.dialects.sqlite import dialect
from sqlalchemy.schema import CreateIndex, CreateTable

from .coord_ddl import triggers
from .coord_schema import PARENTS, metadata_for

# Контрольные суммы SQL без пробелов из неизменяемых 0001 и 0005.
_OLD_TRIGGERS = {
    "check_context_insert": "f9d46b2c14b8b5cec45269bd49d2409cad8d3b6525be31198411168f3f721fae",
    "check_context_update": "83e21c3e7abab62e9240143d79c953935c41eb34f1895740a6c649dd92672fe8",
    "keep_sessions_project_id": "1d60b62b126e731f7b746cbe1a901ad80ee58732594438d5d8c70d56a8553cc2",
    "keep_llm_requests_session_id": "ca49a2cd4c6623de7927aa8ec200b08b76faebe2d15f97454a146b973d31ecbe",
    "keep_context_blobs_project_id": "c35f51ae395dd00b71d67eb116f043553cf75b138e47658ccc9f4b5d40a9ac32",
    "keep_context_blobs_sha256": "5443d34c13383338c956a548f8298e7ca1fa03a86c7b6f280b50d665242cec2d",
    "keep_context_blobs_content": "e0f482899aea682a9963d51e7da13d980378ca6c8cc51582409942baaf35d4fc",
    "search_chunks_project_insert": "0ea40e2e511da3df0b7aa202db27ef3c3629df1277a45ac0315c7dc1ee1138cd",
    "search_chunks_project_update": "06641f619110635adf44548c50e9e3df55befb2560961d7c8fdbe5b461388839",
}


def _digest(sql):
    return sha256("".join(sql.split()).encode()).hexdigest()


def _parts(sql):
    # Порядок столбцов в миграциях и моделях различается. ALTER дописывает
    # столбцы в конец той же строки. Запятые внутри CHECK и FK сохраняем.
    body = sql.partition("(")[2].rpartition(")")[0]
    boundary = r",\s*(?:\n|(?=\w+\s+(?:CHAR|TEXT|VARCHAR|JSON|DATETIME|BOOLEAN|INTEGER|BLOB|FLOAT|BIGINT)\b))"
    # SQLAlchemy 2.0 заключает константу false в скобки, 2.1 этого не делает.
    return sorted("".join(part.split()).replace("BOOLEANDEFAULT(0)", "BOOLEANDEFAULT0")
                  for part in re.split(boundary, body))


@lru_cache(maxsize=4)
def _expected(revision):
    from .models import Base

    vector = PARENTS.get(revision, revision) == "0006"
    metadata = Base.metadata
    if revision in PARENTS:
        metadata = metadata_for(vector)
    elif vector:
        from .vector_schema import metadata
    db = dialect()
    objects = {("table", "alembic_version"): _parts(
        "CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL,\n"
        "CONSTRAINT alembic_version_pkc PRIMARY KEY (version_num))")}
    for table in metadata.tables.values():
        objects["table", table.name] = _parts(str(CreateTable(table).compile(dialect=db)))
        for idx in table.indexes:
            objects["index", idx.name] = _digest(str(CreateIndex(idx).compile(dialect=db)))
    objects.update({("trigger", name): digest for name, digest in _OLD_TRIGGERS.items()})
    if revision in PARENTS:
        objects.update({("trigger", name): _digest(sql) for name, sql in triggers().items()})
    return objects


def validate_shape(connection: sqlite3.Connection, revision: str, *, strict=True):
    expected = _expected(revision)
    found = {(kind, name): (_parts(sql) if kind == "table" else _digest(sql))
             for kind, name, sql in connection.execute(
                 "SELECT type,name,sql FROM sqlite_master WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%'")}
    if not strict and revision not in PARENTS:
        # У старых баз могли быть дополнительные поля и прикладные триггеры.
        # Не допускаем чужую линию или часть новой схемы даже в таком режиме.
        for key in set(found) - set(expected):
            if key[1] == "chunk_embeddings" or key[1].startswith(("op_", "uq_sessions_project_id_id")):
                raise ValueError("Метка не соответствует установленным расширениям SQLite")
            del found[key]
        for key, value in expected.items():
            if key[0] == "table" and key in found and set(value) <= set(found[key]):
                found[key] = value
    if expected != found:
        raise ValueError("Структура SQLite не соответствует заявленной ревизии Alembic")


def label(connection):
    """Сначала только метка; не использовать её как допуск к записи."""
    try:
        values = connection.execute("SELECT version_num FROM alembic_version LIMIT 2").fetchall()
    except sqlite3.OperationalError as exc:
        if not str(exc).startswith(("no such table:", "no such column:")):
            raise
        return None
    return values[0][0] if len(values) == 1 else None


def validate_operations(connection):
    """Обратные обязательства, для которых недостаточно направления FK.

    Сверяем один раз при открытии движка и отдельно при обслуживании. Здесь не
    восстанавливаем владельцев, исходы передачи или неизвестные старые связи.
    """
    checks = (
        """SELECT 1 FROM op_bindings b JOIN op_drafts d USING(draft_id)
           LEFT JOIN op_roots r ON r.root_id=b.operation_id
           WHERE (b.outcome='accepted') IS NOT (r.root_id IS NOT NULL)
              OR (b.outcome='accepted' AND (r.kind<>d.kind OR r.owner_id<>d.owner_id
                  OR r.project_id<>d.project_id OR r.source_session_id IS NOT d.source_session_id))""",
        """SELECT 1 FROM op_roots r LEFT JOIN op_reviews v ON r.root_id=v.review_id
           WHERE (r.kind='review') IS NOT (v.review_id IS NOT NULL)
              OR NOT EXISTS (SELECT 1 FROM op_intervals t WHERE t.root_id=r.root_id AND t.generation=1)""",
        """SELECT 1 FROM op_intervals t JOIN op_roots r USING(root_id)
           WHERE t.source_session_id IS NOT r.source_session_id OR (t.generation>1 AND NOT EXISTS (
              SELECT 1 FROM op_intervals p WHERE p.root_id=t.root_id
                AND p.generation=t.generation-1 AND p.finished_at IS NOT NULL))""",
        """SELECT 1 FROM op_ids i WHERE CASE
             WHEN i.role IN ('request','workflow','review') THEN NOT EXISTS (
               SELECT 1 FROM op_roots r WHERE r.root_id=i.id AND r.kind=i.role)
             WHEN i.role='cancelled_intent' THEN NOT EXISTS (
               SELECT 1 FROM op_bindings b WHERE b.operation_id=i.id AND b.outcome='preparation_cancelled')
             WHEN i.role='command' THEN NOT EXISTS (SELECT 1 FROM op_intervals t WHERE t.command_id=i.id)
             WHEN i.role='child_run' THEN NOT EXISTS (SELECT 1 FROM op_review_actions a WHERE a.child_run_id=i.id)
             WHEN i.role IN ('step_attempt','request_attempt') THEN NOT EXISTS (
               SELECT 1 FROM op_dispatches d WHERE d.attempt_id=i.id
                 AND (i.role='step_attempt')=(d.step_attempt_id IS NOT NULL))
             ELSE 0 END""",
        """SELECT 1 FROM op_model_slots s JOIN op_intervals t USING(root_id,generation)
           WHERE t.finished_at IS NOT NULL OR t.started_at IS NULL""",
        """SELECT 1 FROM op_retry_grants g JOIN op_intervals t USING(root_id,generation)
           WHERE t.finished_at IS NOT NULL AND g.state='armed'""",
        """SELECT 1 FROM op_dispatches d JOIN workflow_attempts a ON d.step_attempt_id=a.id
           JOIN workflow_steps s ON a.step_id=s.id JOIN workflow_runs w ON w.id=s.run_id
           LEFT JOIN llm_requests q ON q.id=d.attempt_id
           WHERE (q.id IS NOT d.request_id) OR (q.id IS NOT NULL AND q.session_id<>w.session_id)
              OR a.sent<>(d.dispatch_at IS NOT NULL)""",
    )
    for query in checks:
        if connection.execute(query + " LIMIT 1").fetchone():
            raise ValueError("Нарушены связи операций. Требуется ручная сверка без повторной отправки")
    for name, roles in (("llm_requests", ("request", "step_attempt")),
                        ("workflow_runs", ("workflow", "child_run")),
                        ("workflow_attempts", ("step_attempt",))):
        if connection.execute(
            f"SELECT 1 FROM {name} t LEFT JOIN op_ids i ON t.id=i.id "
            f"WHERE i.id IS NULL OR i.role NOT IN {('legacy', *roles)} LIMIT 1"
        ).fetchone():
            raise ValueError("В реестре занятых UUID отсутствует профильная запись")


def verify(connection: sqlite3.Connection, allowed):
    """Строгий контроль обслуживания. Никакой починки внешних ключей на лету."""
    revision = label(connection)
    if revision not in allowed:
        raise ValueError("Недопустимая исходная ревизия или несколько меток Alembic")
    if connection.execute("PRAGMA foreign_keys").fetchone() != (1,):
        raise ValueError("Проверка внешних ключей SQLite выключена")
    validate_shape(connection, revision)
    if revision in PARENTS:
        validate_operations(connection)
    if connection.execute("PRAGMA integrity_check").fetchall() != [("ok",)] or connection.execute(
            "PRAGMA foreign_key_check").fetchone():
        raise ValueError("Нарушена целостность SQLite")
    if PARENTS.get(revision, revision) == "0006":
        for blob, digest, dimension in connection.execute(
                "SELECT vector_blob, vector_hash, dimension FROM chunk_embeddings"):
            if not isinstance(blob, bytes) or len(blob) != 4 * dimension or sha256(blob).hexdigest() != digest:
                raise ValueError("Нарушена целостность сохранённого вектора")
    return revision
