"""Начальная схема проектов, диалогов и состава запросов."""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table('projects',
        sa.Column('name', sa.String(), nullable=False),
        sa.Column('root_path', sa.String(), nullable=False),
        sa.Column('root_key', sa.String(), nullable=False),
        sa.Column('snapshot_enabled', sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column('id', sa.Uuid(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('root_key')
    )

    op.create_table('context_blobs',
        sa.Column('project_id', sa.Uuid(), nullable=False),
        sa.Column('sha256', sa.String(length=64), nullable=False),
        sa.Column('size_bytes', sa.Integer(), nullable=False),
        sa.Column('content', sa.LargeBinary(), nullable=False),
        sa.Column('id', sa.Uuid(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint('size_bytes = length(content)', name='ck_blobs_size'),
        sa.ForeignKeyConstraint(['project_id'], ['projects.id']),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('project_id', 'sha256')
    )

    op.create_table('sessions',
        sa.Column('project_id', sa.Uuid(), nullable=False),
        sa.Column('title', sa.String(), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('revision', sa.Integer(), server_default='0', nullable=False),
        sa.Column('selected_files', sa.JSON().with_variant(postgresql.JSONB(), 'postgresql'), nullable=False),
        sa.Column('import_hash', sa.String(length=64), nullable=True),
        sa.Column('id', sa.Uuid(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint('revision >= 0', name='ck_sessions_revision'),
        sa.ForeignKeyConstraint(['project_id'], ['projects.id']),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('project_id', 'import_hash')
    )
    op.create_index('ix_sessions_project_updated', 'sessions', ['project_id', 'updated_at'], unique=False)

    op.create_table('llm_requests',
        sa.Column('session_id', sa.Uuid(), nullable=False),
        sa.Column('status', sa.String(), nullable=False),
        sa.Column('profile_name', sa.String(), nullable=False),
        sa.Column('provider', sa.String(), nullable=False),
        sa.Column('model_name', sa.String(), nullable=False),
        sa.Column('parameters', sa.JSON().with_variant(postgresql.JSONB(), 'postgresql'), nullable=False),
        sa.Column('plan_metadata', sa.JSON().with_variant(postgresql.JSONB(), 'postgresql'), nullable=False),
        sa.Column('started_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('finished_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('finish_reason', sa.String(), nullable=True),
        sa.Column('error_code', sa.String(), nullable=True),
        sa.Column('prompt_tokens', sa.Integer(), nullable=True),
        sa.Column('completion_tokens', sa.Integer(), nullable=True),
        sa.Column('reasoning_tokens', sa.Integer(), nullable=True),
        sa.Column('total_tokens', sa.Integer(), nullable=True),
        sa.Column('elapsed_ms', sa.Integer(), nullable=True),
        sa.Column('cost_usd_nano', sa.BigInteger(), nullable=True),
        sa.Column('id', sa.Uuid(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("status IN ('PENDING','RUNNING','COMPLETED','FAILED','CANCELLED','INTERRUPTED')", name='ck_requests_status'),
        sa.ForeignKeyConstraint(['session_id'], ['sessions.id']),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('session_id', 'id')
    )
    op.create_index('ix_requests_model_created', 'llm_requests', ['model_name', 'created_at'], unique=False)
    op.create_index('ix_requests_session_created', 'llm_requests', ['session_id', 'created_at'], unique=False)
    op.create_index('ix_requests_status_created', 'llm_requests', ['status', 'created_at'], unique=False)
    op.create_index('uq_requests_active', 'llm_requests', ['session_id'], unique=True, sqlite_where=sa.text("status IN ('PENDING', 'RUNNING')"), postgresql_where=sa.text("status IN ('PENDING', 'RUNNING')"))

    op.create_table('messages',
        sa.Column('session_id', sa.Uuid(), nullable=False),
        sa.Column('request_id', sa.Uuid(), nullable=True),
        sa.Column('sequence_number', sa.Integer(), nullable=False),
        sa.Column('role', sa.String(), nullable=False),
        sa.Column('content', sa.Text(), nullable=False),
        sa.Column('id', sa.Uuid(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("role IN ('user','assistant')", name='ck_messages_role'),
        sa.CheckConstraint('sequence_number > 0', name='ck_messages_sequence'),
        sa.ForeignKeyConstraint(['session_id', 'request_id'], ['llm_requests.session_id', 'llm_requests.id']),
        sa.ForeignKeyConstraint(['session_id'], ['sessions.id']),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('request_id', 'role'),
        sa.UniqueConstraint('session_id', 'sequence_number')
    )
    op.create_index('ix_messages_session_request', 'messages', ['session_id', 'request_id'], unique=False)

    op.create_table('request_contexts',
        sa.Column('request_id', sa.Uuid(), nullable=False),
        sa.Column('position', sa.Integer(), nullable=False),
        sa.Column('relative_path', sa.String(), nullable=False),
        sa.Column('sha256', sa.String(length=64), nullable=False),
        sa.Column('encoding', sa.String(), nullable=False),
        sa.Column('start_line', sa.Integer(), nullable=True),
        sa.Column('end_line', sa.Integer(), nullable=True),
        sa.Column('start_column', sa.Integer(), nullable=True),
        sa.Column('char_count', sa.Integer(), nullable=False),
        sa.Column('estimated_tokens', sa.Integer(), nullable=False),
        sa.Column('blob_id', sa.Uuid(), nullable=True),
        sa.Column('id', sa.Uuid(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint('(char_count = 0 AND start_line IS NULL AND end_line IS NULL AND start_column IS NULL) OR (char_count > 0 AND start_line IS NOT NULL AND end_line IS NOT NULL AND start_column IS NOT NULL AND start_line >= 1 AND end_line >= start_line AND start_column >= 1)', name='ck_context_range'),
        sa.CheckConstraint('position >= 0 AND estimated_tokens >= 0', name='ck_context_counts'),
        sa.ForeignKeyConstraint(['blob_id'], ['context_blobs.id']),
        sa.ForeignKeyConstraint(['request_id'], ['llm_requests.id']),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('request_id', 'position')
    )
    op.create_index(op.f('ix_request_contexts_blob_id'), 'request_contexts', ['blob_id'], unique=False)
    op.create_index(op.f('ix_request_contexts_sha256'), 'request_contexts', ['sha256'], unique=False)
    if op.get_bind().dialect.name == "sqlite":
        _protect_snapshots()


def _protect_snapshots() -> None:
    # Проект запроса определяется через сессию. CHECK в SQLite не допускает подзапросов.
    for event in ("INSERT", "UPDATE"):
        op.execute(f"""
            CREATE TRIGGER check_context_{event.lower()} BEFORE {event} ON request_contexts
            WHEN NEW.blob_id IS NOT NULL AND NOT EXISTS (
                SELECT 1 FROM llm_requests r
                JOIN sessions s ON s.id = r.session_id
                JOIN context_blobs b ON b.project_id = s.project_id
                WHERE r.id = NEW.request_id AND b.id = NEW.blob_id AND b.sha256 = NEW.sha256
            )
            BEGIN SELECT RAISE(ABORT, 'snapshot project or hash mismatch'); END
        """)
    # Смена владельца задним числом нарушила бы проверенные при вставке связи.
    for table, column in (("sessions", "project_id"), ("llm_requests", "session_id"),
                          ("context_blobs", "project_id"), ("context_blobs", "sha256"),
                          ("context_blobs", "content")):
        op.execute(f"""
            CREATE TRIGGER keep_{table}_{column} BEFORE UPDATE OF {column} ON {table}
            WHEN NEW.{column} IS NOT OLD.{column}
            BEGIN SELECT RAISE(ABORT, 'immutable provenance'); END
        """)


def downgrade() -> None:
    # SQLite удаляет индексы и триггеры вместе с таблицами.
    for table in ("request_contexts", "messages", "llm_requests",
                  "context_blobs", "sessions", "projects"):
        op.drop_table(table)
