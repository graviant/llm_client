"""Координаты поисковых фрагментов без хранения исходного текста."""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0005"
down_revision = "0004"


def upgrade():
    op.create_table(
        "search_chunks",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("project_id", sa.Uuid(), sa.ForeignKey("projects.id"), nullable=False),
        sa.Column("file_version_id", sa.Uuid(), sa.ForeignKey("file_versions.id", ondelete="CASCADE")),
        sa.Column("message_id", sa.Uuid(), sa.ForeignKey("messages.id", ondelete="CASCADE")),
        sa.Column("split_version", sa.String(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("start_char", sa.Integer(), nullable=False),
        sa.Column("end_char", sa.Integer(), nullable=False),
        sa.Column("start_line", sa.Integer()),
        sa.Column("end_line", sa.Integer()),
        sa.Column("start_column", sa.Integer()),
        sa.Column("text_sha256", sa.String(64), nullable=False),
        sa.Column("chunk_metadata", sa.JSON().with_variant(JSONB(), "postgresql"), nullable=False),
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
    op.create_index("ix_search_chunks_project_id", "search_chunks", ["project_id"])
    if op.get_context().dialect.name == "sqlite":
        for operation in ("INSERT", "UPDATE"):
            op.execute(f"""
                CREATE TRIGGER search_chunks_project_{operation.lower()}
                BEFORE {operation} ON search_chunks
                WHEN (NEW.file_version_id IS NOT NULL AND NOT EXISTS (
                    SELECT 1 FROM file_versions v JOIN project_files f ON f.id = v.file_id
                    WHERE v.id = NEW.file_version_id AND f.project_id = NEW.project_id
                )) OR (NEW.message_id IS NOT NULL AND NOT EXISTS (
                    SELECT 1 FROM messages m JOIN sessions s ON s.id = m.session_id
                    WHERE m.id = NEW.message_id AND s.project_id = NEW.project_id
                ))
                BEGIN SELECT RAISE(ABORT, 'search chunk project mismatch'); END
            """)


def downgrade():
    op.drop_table("search_chunks")
