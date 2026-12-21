"""add awaiting_approval ticket status

Revision ID: d734f7843ea9
Revises: dfe92e42636c
Create Date: 2026-12-20 22:32:23.518709

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'd734f7843ea9'
down_revision: Union[str, Sequence[str], None] = 'dfe92e42636c'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.drop_constraint(op.f("ck_tickets_valid_status"), "tickets", type_="check")
    op.create_check_constraint(
        op.f("ck_tickets_valid_status"),
        "tickets",
        "status IN ('open', 'in_progress', 'awaiting_approval', 'resolved', 'escalated', 'closed')",
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_constraint(op.f("ck_tickets_valid_status"), "tickets", type_="check")
    op.create_check_constraint(
        op.f("ck_tickets_valid_status"),
        "tickets",
        "status IN ('open', 'in_progress', 'resolved', 'escalated', 'closed')",
    )
