"""Создаёт таблицу истории прогнозов"""

import sqlalchemy as sa
from alembic import op


revision = "0001_predictions"
down_revision = None


def upgrade() -> None:
    op.create_table(
        "predictions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("model_version", sa.String(32), nullable=False),
        sa.Column("p_with_treatment", sa.Float(), nullable=False),
        sa.Column("p_without_treatment", sa.Float(), nullable=False),
        sa.Column("uplift", sa.Float(), nullable=False),
    )
    op.create_index("ix_predictions_created_at_id", "predictions", ["created_at", "id"])


def downgrade() -> None:
    op.drop_index("ix_predictions_created_at_id", table_name="predictions")
    op.drop_table("predictions")
