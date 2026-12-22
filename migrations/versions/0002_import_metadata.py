"""Происхождение данных из JSON формата 2."""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0002"
down_revision = "0001"


def upgrade():
    op.add_column("sessions", sa.Column("import_metadata", sa.JSON().with_variant(JSONB(), "postgresql")))


def downgrade():
    op.drop_column("sessions", "import_metadata")
