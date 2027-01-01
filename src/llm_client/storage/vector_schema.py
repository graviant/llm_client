"""Метаданные опционального расширения, отдельно от базовой схемы 0005."""
import sqlalchemy as sa

from .models import Base

metadata = sa.MetaData()
for table in Base.metadata.tables.values():
    table.to_metadata(metadata)

vectors = sa.Table(
    "chunk_embeddings", metadata,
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
