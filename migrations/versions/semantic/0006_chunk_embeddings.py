"""Опциональные векторы фрагментов без исходного текста."""
from alembic import op
import sqlalchemy as sa

revision = "0006"
down_revision = "0005"


def upgrade():
    op.create_table(
        "chunk_embeddings",
        sa.Column("chunk_id", sa.Uuid(), sa.ForeignKey("search_chunks.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("embedding_space_id", sa.String(64), primary_key=True),
        sa.Column("embedding_model", sa.String(), nullable=False),
        sa.Column("revision", sa.String(), nullable=False),
        sa.Column("dimension", sa.Integer(), nullable=False),
        sa.Column("preprocessing_version", sa.String(), nullable=False),
        sa.Column("content_hash", sa.String(64), nullable=False),
        sa.Column("vector_blob", sa.LargeBinary(), nullable=False),
        sa.Column("vector_hash", sa.String(64), nullable=False),
        sa.CheckConstraint("dimension > 0 AND length(vector_blob) = dimension * 4"),
        sa.CheckConstraint("length(content_hash) = 64 AND length(vector_hash) = 64"),
    )


def downgrade():
    op.drop_table("chunk_embeddings")
