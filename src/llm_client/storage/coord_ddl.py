"""Общий неизменяемый DDL двух ревизий координации. Исполняется только из Alembic."""
from .coord_schema import migration_objects

LEGACY = "SELECT id FROM llm_requests UNION SELECT id FROM workflow_runs UNION SELECT id FROM workflow_attempts"


def triggers():
    """Только проверки связей. Переходами состояния управляет ядро."""
    result = {}

    def guard(table, name, operation, invalid):
        key = f"{table}_{name}"
        result[key] = (f"CREATE TRIGGER {key} BEFORE {operation} ON {table} WHEN {invalid} "
                       "BEGIN SELECT RAISE(ABORT, 'invalid operation link'); END")

    for table, keys in {
        "op_ids": "id role created_at",
        "op_drafts": "draft_id owner_id project_id source_session_id kind",
        "op_bindings": "draft_id draft_revision operation_id outcome created_at",
        "op_roots": "root_id owner_id project_id source_session_id session_revision kind request_id run_id retry_of "
                    "intent_fingerprint plan_fingerprint limits",
        "op_intervals": "root_id generation source_session_id command_id command_fingerprint expected_revision "
                        "channel dispatcher_instance pid process_started_at queued_at queue_deadline",
        "op_reviews": "review_id input_refs criteria_hash route_hash max_corrections",
        "op_review_actions": "review_id iteration action child_run_id candidate_hash",
        "op_dispatches": "attempt_id root_id generation ordinal step_attempt_id",
        "op_retry_grants": "root_id generation unknown_attempt_id",
        "op_model_slots": "model_key slot_no root_id generation",
    }.items():
        guard(table, "identity", "UPDATE", " OR ".join(f"OLD.{key} IS NOT NEW.{key}" for key in keys.split()))
        if table != "op_model_slots":
            guard(table, "keep", "DELETE", "1")

    guard("op_bindings", "role", "INSERT", """NOT EXISTS (
        SELECT 1 FROM op_ids i JOIN op_drafts d ON d.draft_id=NEW.draft_id
        WHERE i.id=NEW.operation_id AND d.revision=NEW.draft_revision
          AND i.role=CASE NEW.outcome WHEN 'accepted' THEN d.kind ELSE 'cancelled_intent' END)""")
    guard("op_roots", "role", "INSERT", """NOT EXISTS (
        SELECT 1 FROM op_ids WHERE id=NEW.root_id AND role=NEW.kind)
        OR (NEW.kind='workflow' AND NOT EXISTS (
            SELECT 1 FROM workflow_runs w JOIN sessions s ON s.id=w.session_id
            WHERE w.id=NEW.run_id AND w.project_id=NEW.project_id AND s.project_id=w.project_id
              AND s.id IS NOT NEW.source_session_id))
        OR (NEW.retry_of IS NOT NULL AND NOT EXISTS (
            SELECT 1 FROM op_roots r WHERE r.root_id=NEW.retry_of AND r.kind='request'
              AND r.owner_id=NEW.owner_id AND r.project_id=NEW.project_id
              AND r.source_session_id=NEW.source_session_id))""")
    guard("op_intervals", "scope", "INSERT", """NOT EXISTS (
        SELECT 1 FROM op_roots r WHERE r.root_id=NEW.root_id AND r.source_session_id IS NEW.source_session_id)
        OR (NEW.command_id IS NOT NULL AND NOT EXISTS (
            SELECT 1 FROM op_ids WHERE id=NEW.command_id AND role='command'))""")
    guard("op_reviews", "role", "INSERT",
          "NOT EXISTS (SELECT 1 FROM op_roots WHERE root_id=NEW.review_id AND kind='review')")
    guard("op_review_actions", "role", "INSERT", """NOT EXISTS (
        SELECT 1 FROM op_ids i JOIN workflow_runs w ON w.id=i.id JOIN sessions s ON s.id=w.session_id
        JOIN op_roots r ON r.root_id=NEW.review_id
        WHERE i.id=NEW.child_run_id AND i.role='child_run' AND r.kind='review'
          AND w.project_id=r.project_id AND s.project_id=w.project_id AND s.id IS NOT r.source_session_id)""")
    guard("op_review_actions", "applied", "UPDATE", "OLD.applied_at IS NOT NULL AND NEW.applied_at IS NOT OLD.applied_at")
    for operation in ("INSERT", "UPDATE OF request_id"):
        guard("op_dispatches", "request_" + operation.split()[0].lower(), operation, """NOT EXISTS (
            SELECT 1 FROM op_ids i JOIN op_roots r ON r.root_id=NEW.root_id
            WHERE i.id=NEW.attempt_id AND (
               (i.role='request_attempt' AND NEW.step_attempt_id IS NULL AND r.kind='request') OR
               (i.role='step_attempt' AND EXISTS (
                  SELECT 1 FROM workflow_attempts a JOIN workflow_steps s ON s.id=a.step_id
                  JOIN workflow_runs w ON w.id=s.run_id
                  WHERE a.id=NEW.step_attempt_id AND w.project_id=r.project_id
                    AND (w.id=r.run_id OR EXISTS (
                        SELECT 1 FROM op_review_actions c WHERE c.review_id=r.root_id AND c.child_run_id=w.id))
                    AND (NEW.request_id IS NULL OR EXISTS (
                        SELECT 1 FROM llm_requests q WHERE q.id=NEW.request_id AND q.session_id=w.session_id))))))""")
    guard("op_dispatches", "once", "UPDATE", """(OLD.request_id IS NOT NULL AND NEW.request_id IS NOT OLD.request_id)
        OR (OLD.dispatch_at IS NOT NULL AND NEW.dispatch_at IS NOT OLD.dispatch_at)""")
    guard("op_retry_grants", "scope", "INSERT", """NOT EXISTS (
        SELECT 1 FROM op_dispatches d JOIN op_roots r ON r.root_id=NEW.root_id
        WHERE d.attempt_id=NEW.unknown_attempt_id AND d.outcome='unknown'
          AND (r.retry_of=d.root_id OR (r.kind<>'request' AND d.root_id=r.root_id AND d.generation<NEW.generation)))""")
    guard("op_retry_grants", "usage", "UPDATE", """OLD.state<>'armed' OR (NEW.used_by IS NOT NULL AND NOT EXISTS (
        SELECT 1 FROM op_dispatches d WHERE d.attempt_id=NEW.used_by
          AND d.root_id=NEW.root_id AND d.generation=NEW.generation))""")
    return result


def unchanged(connection):
    """Откат возможен, только если реестр точно воспроизводится из прежних таблиц."""
    _, tables = migration_objects()
    if any(connection.exec_driver_sql(f"SELECT 1 FROM {t.name} LIMIT 1").first() for t in tables[1:]):
        return False
    return connection.exec_driver_sql(f"""
        WITH occupied AS ({LEGACY})
        SELECT id FROM op_ids WHERE role<>'legacy' OR created_at IS NOT NULL OR id NOT IN (SELECT id FROM occupied)
        UNION ALL SELECT id FROM occupied WHERE id NOT IN (SELECT id FROM op_ids)
        LIMIT 1""").first() is None


def upgrade():
    from alembic import op

    connection = op.get_bind()
    checkpoint = op.get_context().opts["checkpoint"]
    index, tables = migration_objects()
    checkpoint("before_ddl")
    index.create(connection)
    for table in tables:
        table.create(connection)
        if table.name == "op_ids":
            checkpoint("after_first_table")
    for sql in triggers().values():
        connection.exec_driver_sql(sql)
    connection.exec_driver_sql(f"INSERT INTO op_ids (id,role) SELECT id,'legacy' FROM ({LEGACY})")
    if not unchanged(connection):
        raise ValueError("Неполный реестр уже занятых UUID")
    checkpoint("after_legacy")


def downgrade():
    from alembic import op

    connection = op.get_bind()
    if not op.get_context().opts.get("allow_downgrade") or not unchanged(connection):
        raise ValueError("Обратный переход запрещён: новые данные либо отсутствует отдельное разрешение")
    index, tables = migration_objects()
    for table in reversed(tables):
        table.drop(connection)
    index.drop(connection)
