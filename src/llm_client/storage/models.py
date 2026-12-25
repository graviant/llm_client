"""Отображение шести таблиц. Схему создают только миграции Alembic."""
import uuid
from datetime import datetime, timezone

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class UTCDateTime(sa.TypeDecorator):
    """SQLite хранит UTC без смещения. На границе Python время всегда с поясом."""

    impl = sa.DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        if value.utcoffset() is None:
            raise ValueError("Укажите часовой пояс")
        return value.astimezone(timezone.utc)

    def process_result_value(self, value, dialect):
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)


class Base(DeclarativeBase):
    pass


class Record:
    id: Mapped[uuid.UUID] = mapped_column(sa.Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utc_now)


json_type = sa.JSON().with_variant(JSONB(), "postgresql")


class Project(Record, Base):
    __tablename__ = "projects"

    name: Mapped[str]
    root_path: Mapped[str]
    root_key: Mapped[str] = mapped_column(unique=True)
    snapshot_enabled: Mapped[bool] = mapped_column(default=False, server_default=sa.false())


class ChatSession(Record, Base):
    __tablename__ = "sessions"
    __table_args__ = (
        sa.Index("ix_sessions_project_updated", "project_id", "updated_at"),
        sa.UniqueConstraint("project_id", "import_hash"),
        sa.CheckConstraint("revision >= 0", name="ck_sessions_revision"),
    )

    project_id: Mapped[uuid.UUID] = mapped_column(sa.ForeignKey("projects.id"))
    title: Mapped[str]
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utc_now)
    revision: Mapped[int] = mapped_column(default=0, server_default="0")
    selected_files: Mapped[list] = mapped_column(json_type, default=list)
    import_hash: Mapped[str | None] = mapped_column(sa.String(64))
    import_metadata: Mapped[dict | None] = mapped_column(json_type, deferred=True)


_active = sa.text("status IN ('PENDING', 'RUNNING')")


class LLMRequest(Record, Base):
    __tablename__ = "llm_requests"
    __table_args__ = (
        sa.UniqueConstraint("session_id", "id"),
        sa.Index("ix_requests_session_created", "session_id", "created_at"),
        sa.Index("ix_requests_model_created", "model_name", "created_at"),
        sa.Index("ix_requests_status_created", "status", "created_at"),
        sa.Index("uq_requests_active", "session_id", unique=True,
                 sqlite_where=_active, postgresql_where=_active),
        sa.CheckConstraint(
            "status IN ('PENDING','RUNNING','COMPLETED','FAILED','CANCELLED','INTERRUPTED')",
            name="ck_requests_status"),
    )

    session_id: Mapped[uuid.UUID] = mapped_column(sa.ForeignKey("sessions.id"))
    status: Mapped[str]
    profile_name: Mapped[str]
    provider: Mapped[str]
    model_name: Mapped[str]
    parameters: Mapped[dict] = mapped_column(json_type)
    plan_metadata: Mapped[dict] = mapped_column(json_type)
    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime())
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime())
    finish_reason: Mapped[str | None]
    error_code: Mapped[str | None]
    prompt_tokens: Mapped[int | None]
    completion_tokens: Mapped[int | None]
    reasoning_tokens: Mapped[int | None]
    total_tokens: Mapped[int | None]
    elapsed_ms: Mapped[int | None]
    cost_usd_nano: Mapped[int | None] = mapped_column(sa.BigInteger)


class Message(Record, Base):
    __tablename__ = "messages"
    __table_args__ = (
        sa.UniqueConstraint("session_id", "sequence_number"),
        sa.UniqueConstraint("request_id", "role"),
        sa.ForeignKeyConstraint(["session_id", "request_id"], ["llm_requests.session_id", "llm_requests.id"]),
        sa.Index("ix_messages_session_request", "session_id", "request_id"),
        sa.CheckConstraint("sequence_number > 0", name="ck_messages_sequence"),
        sa.CheckConstraint("role IN ('user','assistant')", name="ck_messages_role"),
    )

    session_id: Mapped[uuid.UUID] = mapped_column(sa.ForeignKey("sessions.id"))
    request_id: Mapped[uuid.UUID | None]
    sequence_number: Mapped[int]
    role: Mapped[str]
    content: Mapped[str] = mapped_column(sa.Text)


class ContextBlob(Record, Base):
    __tablename__ = "context_blobs"
    __table_args__ = (
        sa.UniqueConstraint("project_id", "sha256"),
        sa.CheckConstraint("size_bytes = length(content)", name="ck_blobs_size"),
    )

    project_id: Mapped[uuid.UUID] = mapped_column(sa.ForeignKey("projects.id"))
    sha256: Mapped[str] = mapped_column(sa.String(64))
    size_bytes: Mapped[int]
    content: Mapped[bytes] = mapped_column(sa.LargeBinary, deferred=True)


class RequestContext(Record, Base):
    __tablename__ = "request_contexts"
    __table_args__ = (
        sa.UniqueConstraint("request_id", "position"),
        sa.CheckConstraint("position >= 0 AND estimated_tokens >= 0", name="ck_context_counts"),
        sa.CheckConstraint(
            "(char_count = 0 AND start_line IS NULL AND end_line IS NULL AND start_column IS NULL) OR "
            "(char_count > 0 AND start_line IS NOT NULL AND end_line IS NOT NULL AND "
            "start_column IS NOT NULL AND start_line >= 1 AND end_line >= start_line AND start_column >= 1)",
            name="ck_context_range"),
    )

    request_id: Mapped[uuid.UUID] = mapped_column(sa.ForeignKey("llm_requests.id"))
    position: Mapped[int]
    relative_path: Mapped[str]
    sha256: Mapped[str] = mapped_column(sa.String(64), index=True)
    encoding: Mapped[str]
    start_line: Mapped[int | None]
    end_line: Mapped[int | None]
    start_column: Mapped[int | None]
    char_count: Mapped[int]
    estimated_tokens: Mapped[int]
    blob_id: Mapped[uuid.UUID | None] = mapped_column(sa.ForeignKey("context_blobs.id"), index=True)


class ProjectFile(Record, Base):
    __tablename__ = "project_files"
    __table_args__ = (sa.UniqueConstraint("project_id", "relative_path"),)

    project_id: Mapped[uuid.UUID] = mapped_column(sa.ForeignKey("projects.id"))
    relative_path: Mapped[str]


class FileVersion(Record, Base):
    __tablename__ = "file_versions"
    __table_args__ = (
        sa.Index("uq_file_versions_current", "file_id", unique=True,
                 sqlite_where=sa.text("is_current = 1"), postgresql_where=sa.text("is_current")),
        sa.CheckConstraint("status IN ('python','text','syntax_error')", name="ck_file_version_status"),
    )
    file_id: Mapped[uuid.UUID] = mapped_column(sa.ForeignKey("project_files.id", ondelete="CASCADE"), index=True)
    sha256: Mapped[str] = mapped_column(sa.String(64))
    encoding: Mapped[str]
    parser_version: Mapped[str]
    status: Mapped[str]
    is_current: Mapped[bool]
    ranges: Mapped[list] = mapped_column(json_type)
    blob_id: Mapped[uuid.UUID | None] = mapped_column(sa.ForeignKey("context_blobs.id"), index=True)


class CodeSymbol(Record, Base):
    __tablename__ = "code_symbols"
    __table_args__ = (sa.CheckConstraint("start_line >= 1 AND end_line >= start_line", name="ck_symbol_range"),)
    version_id: Mapped[uuid.UUID] = mapped_column(sa.ForeignKey("file_versions.id", ondelete="CASCADE"), index=True)
    name: Mapped[str]
    kind: Mapped[str]
    signature: Mapped[str] = mapped_column(sa.Text)
    decorators: Mapped[list] = mapped_column(json_type)
    start_line: Mapped[int]
    end_line: Mapped[int]


class Dependency(Record, Base):
    __tablename__ = "dependencies"
    version_id: Mapped[uuid.UUID] = mapped_column(sa.ForeignKey("file_versions.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str]
    source: Mapped[str]
    target: Mapped[str]
    line: Mapped[int]
    target_path: Mapped[str | None]
    uncertain: Mapped[bool]


class WorkflowRun(Record, Base):
    __tablename__ = "workflow_runs"
    __table_args__ = (
        sa.CheckConstraint("status IN ('READY','RUNNING','COMPLETED','FAILED','CANCELLED','UNKNOWN','LIMIT')",
                           name="ck_workflow_status"),
    )
    project_id: Mapped[uuid.UUID] = mapped_column(sa.ForeignKey("projects.id"), index=True)
    session_id: Mapped[uuid.UUID] = mapped_column(sa.ForeignKey("sessions.id"), index=True, unique=True)
    definition: Mapped[dict] = mapped_column(json_type)
    status: Mapped[str]
    owner: Mapped[uuid.UUID | None]
    cancel_requested: Mapped[bool]
    started_clock: Mapped[float] = mapped_column(sa.Float)
    error_code: Mapped[str | None]


class WorkflowStep(Record, Base):
    __tablename__ = "workflow_steps"
    __table_args__ = (
        sa.UniqueConstraint("run_id", "position"), sa.UniqueConstraint("run_id", "name"),
        sa.CheckConstraint("status IN ('READY','RUNNING','COMPLETED','FAILED','CANCELLED','UNKNOWN','LIMIT')",
                           name="ck_workflow_step_status"),
    )
    run_id: Mapped[uuid.UUID] = mapped_column(sa.ForeignKey("workflow_runs.id", ondelete="CASCADE"))
    position: Mapped[int]
    name: Mapped[str]
    status: Mapped[str]
    inputs: Mapped[list] = mapped_column(json_type)
    result_id: Mapped[uuid.UUID | None] = mapped_column(sa.ForeignKey("llm_requests.id"), index=True)


class WorkflowAttempt(Record, Base):
    __tablename__ = "workflow_attempts"
    __table_args__ = (
        sa.UniqueConstraint("step_id", "position"),
        sa.CheckConstraint("status IN ('READY','RUNNING','COMPLETED','FAILED','UNKNOWN','NOT_SENT')",
                           name="ck_workflow_attempt_status"),
    )
    step_id: Mapped[uuid.UUID] = mapped_column(sa.ForeignKey("workflow_steps.id", ondelete="CASCADE"))
    position: Mapped[int]
    status: Mapped[str]
    sent: Mapped[bool]
    upper_tokens: Mapped[int | None] = mapped_column(sa.BigInteger)
    upper_cost: Mapped[int | None] = mapped_column(sa.BigInteger)
    actual_tokens: Mapped[int | None] = mapped_column(sa.BigInteger)
    actual_cost: Mapped[int | None] = mapped_column(sa.BigInteger)
    error_code: Mapped[str | None]


class SearchChunk(Record, Base):
    __tablename__ = "search_chunks"
    __table_args__ = (
        sa.UniqueConstraint("file_version_id", "position"),
        sa.UniqueConstraint("message_id", "position"),
        sa.CheckConstraint("(file_version_id IS NULL) <> (message_id IS NULL)", name="ck_search_source"),
        sa.CheckConstraint("position >= 0 AND start_char >= 0 AND end_char > start_char", name="ck_search_chars"),
        sa.CheckConstraint(
            "(file_version_id IS NOT NULL AND start_line IS NOT NULL AND end_line IS NOT NULL AND "
            "start_column IS NOT NULL AND start_line >= 1 AND end_line >= start_line AND start_column >= 1) OR "
            "(message_id IS NOT NULL AND start_line IS NULL AND end_line IS NULL AND start_column IS NULL)",
            name="ck_search_lines"),
        sa.CheckConstraint("length(text_sha256) = 64", name="ck_search_hash"),
    )
    project_id: Mapped[uuid.UUID] = mapped_column(sa.ForeignKey("projects.id"), index=True)
    file_version_id: Mapped[uuid.UUID | None] = mapped_column(sa.ForeignKey("file_versions.id", ondelete="CASCADE"))
    message_id: Mapped[uuid.UUID | None] = mapped_column(sa.ForeignKey("messages.id", ondelete="CASCADE"))
    split_version: Mapped[str]
    position: Mapped[int]
    start_char: Mapped[int]
    end_char: Mapped[int]
    start_line: Mapped[int | None]
    end_line: Mapped[int | None]
    start_column: Mapped[int | None]
    text_sha256: Mapped[str] = mapped_column(sa.String(64))
    chunk_metadata: Mapped[dict] = mapped_column(json_type)
