"""Реестр файлов, версии, символы и зависимости."""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0003"
down_revision = "0002"

def upgrade():
    j = sa.JSON().with_variant(JSONB(), "postgresql")
    def record():
        return [sa.Column("id", sa.Uuid(), primary_key=True),
                sa.Column("created_at", sa.DateTime(timezone=True), nullable=False)]
    op.create_table("project_files", *record(),
                    sa.Column("project_id", sa.Uuid(), sa.ForeignKey("projects.id"), nullable=False),
                    sa.Column("relative_path", sa.String(), nullable=False),
                    sa.UniqueConstraint("project_id", "relative_path"))
    op.create_table("file_versions", *record(),
                    sa.Column("file_id", sa.Uuid(), sa.ForeignKey("project_files.id", ondelete="CASCADE"), nullable=False),
                    sa.Column("sha256", sa.String(64), nullable=False),
                    sa.Column("encoding", sa.String(), nullable=False),
                    sa.Column("parser_version", sa.String(), nullable=False),
                    sa.Column("status", sa.String(), nullable=False),
                    sa.Column("is_current", sa.Boolean(), nullable=False),
                    sa.Column("ranges", j, nullable=False),
                    sa.Column("blob_id", sa.Uuid(), sa.ForeignKey("context_blobs.id")),
                    sa.CheckConstraint("status IN ('python','text','syntax_error')", name="ck_file_version_status"))
    op.create_index("ix_file_versions_file_id", "file_versions", ["file_id"])
    op.create_index("ix_file_versions_blob_id", "file_versions", ["blob_id"])
    op.create_index("uq_file_versions_current", "file_versions", ["file_id"], unique=True,
                    sqlite_where=sa.text("is_current = 1"), postgresql_where=sa.text("is_current"))
    op.create_table("code_symbols", *record(),
                    sa.Column("version_id", sa.Uuid(), sa.ForeignKey("file_versions.id", ondelete="CASCADE"), nullable=False),
                    sa.Column("name", sa.String(), nullable=False),
                    sa.Column("kind", sa.String(), nullable=False),
                    sa.Column("signature", sa.Text(), nullable=False),
                    sa.Column("decorators", j, nullable=False),
                    sa.Column("start_line", sa.Integer(), nullable=False),
                    sa.Column("end_line", sa.Integer(), nullable=False),
                    sa.CheckConstraint("start_line >= 1 AND end_line >= start_line", name="ck_symbol_range"))
    op.create_index("ix_code_symbols_version_id", "code_symbols", ["version_id"])
    op.create_table("dependencies", *record(),
                    sa.Column("version_id", sa.Uuid(), sa.ForeignKey("file_versions.id", ondelete="CASCADE"), nullable=False),
                    sa.Column("kind", sa.String(), nullable=False),
                    sa.Column("source", sa.String(), nullable=False),
                    sa.Column("target", sa.String(), nullable=False),
                    sa.Column("line", sa.Integer(), nullable=False),
                    sa.Column("target_path", sa.String()),
                    sa.Column("uncertain", sa.Boolean(), nullable=False))
    op.create_index("ix_dependencies_version_id", "dependencies", ["version_id"])

def downgrade():
    for table in ("dependencies", "code_symbols", "file_versions", "project_files"):
        op.drop_table(table)
