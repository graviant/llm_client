"""Цепочки запросов и попытки исполнения."""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0004"
down_revision = "0003"

def upgrade():
    j = sa.JSON().with_variant(JSONB(), "postgresql")
    def record():
        return [sa.Column("id", sa.Uuid(), primary_key=True),
                sa.Column("created_at", sa.DateTime(timezone=True), nullable=False)]
    op.create_table("workflow_runs", *record(),
                    sa.Column("project_id", sa.Uuid(), sa.ForeignKey("projects.id"), nullable=False),
                    sa.Column("session_id", sa.Uuid(), sa.ForeignKey("sessions.id"), nullable=False),
                    sa.Column("definition", j, nullable=False),
                    sa.Column("status", sa.String(), nullable=False),
                    sa.Column("owner", sa.Uuid()),
                    sa.Column("cancel_requested", sa.Boolean(), nullable=False),
                    sa.Column("started_clock", sa.Float(), nullable=False),
                    sa.Column("error_code", sa.String()),
                    sa.CheckConstraint("status IN ('READY','RUNNING','COMPLETED','FAILED','CANCELLED','UNKNOWN','LIMIT')",
                                       name="ck_workflow_status"))
    op.create_index("ix_workflow_runs_project_id", "workflow_runs", ["project_id"])
    op.create_index("ix_workflow_runs_session_id", "workflow_runs", ["session_id"], unique=True)
    op.create_table("workflow_steps", *record(),
                    sa.Column("run_id", sa.Uuid(), sa.ForeignKey("workflow_runs.id", ondelete="CASCADE"), nullable=False),
                    sa.Column("position", sa.Integer(), nullable=False),
                    sa.Column("name", sa.String(), nullable=False),
                    sa.Column("status", sa.String(), nullable=False),
                    sa.Column("inputs", j, nullable=False),
                    sa.Column("result_id", sa.Uuid(), sa.ForeignKey("llm_requests.id")),
                    sa.UniqueConstraint("run_id", "position"), sa.UniqueConstraint("run_id", "name"),
                    sa.CheckConstraint("status IN ('READY','RUNNING','COMPLETED','FAILED','CANCELLED','UNKNOWN','LIMIT')",
                                       name="ck_workflow_step_status"))
    op.create_index("ix_workflow_steps_result_id", "workflow_steps", ["result_id"])
    op.create_table("workflow_attempts", *record(),
                    sa.Column("step_id", sa.Uuid(), sa.ForeignKey("workflow_steps.id", ondelete="CASCADE"), nullable=False),
                    sa.Column("position", sa.Integer(), nullable=False),
                    sa.Column("status", sa.String(), nullable=False),
                    sa.Column("sent", sa.Boolean(), nullable=False),
                    sa.Column("upper_tokens", sa.BigInteger()),
                    sa.Column("upper_cost", sa.BigInteger()),
                    sa.Column("actual_tokens", sa.BigInteger()),
                    sa.Column("actual_cost", sa.BigInteger()),
                    sa.Column("error_code", sa.String()),
                    sa.UniqueConstraint("step_id", "position"),
                    sa.CheckConstraint("status IN ('READY','RUNNING','COMPLETED','FAILED','UNKNOWN','NOT_SENT')",
                                       name="ck_workflow_attempt_status"))
def downgrade():
    for table in ("workflow_attempts", "workflow_steps", "workflow_runs"):
        op.drop_table(table)
