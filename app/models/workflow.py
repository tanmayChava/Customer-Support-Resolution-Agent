import uuid
from datetime import datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    String,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base

if TYPE_CHECKING:
    from app.models.customer import Customer
    from app.models.refund_operation import RefundOperation
    from app.models.ticket import Ticket


class WorkflowRun(Base):
    """Persisted LangGraph workflow execution record bound to a ticket and customer."""

    __tablename__ = "workflow_runs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('running', 'awaiting_approval', 'completed', "
            "'needs_clarification', 'escalated', 'failed')",
            name="valid_status",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    ticket_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("tickets.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    customer_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("customers.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    thread_id: Mapped[str] = mapped_column(
        String(128), unique=True, nullable=False, index=True
    )
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="running"
    )
    category: Mapped[str | None] = mapped_column(String(64), nullable=True)
    final_action: Mapped[str | None] = mapped_column(String(64), nullable=True)
    customer_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    verified_facts: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
        server_default=text("'{}'::jsonb"),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    ticket: Mapped["Ticket"] = relationship()
    customer: Mapped["Customer"] = relationship()
    proposals: Mapped[list["ActionProposal"]] = relationship(
        back_populates="workflow_run",
        cascade="all, delete-orphan",
    )


class ActionProposal(Base):
    """Proposed high-impact action with canonical JSON payload and SHA-256 hash."""

    __tablename__ = "action_proposals"
    __table_args__ = (
        CheckConstraint(
            "char_length(payload_hash) = 64",
            name="payload_hash_sha256_len",
        ),
        CheckConstraint(
            "status IN ('pending', 'approved', 'rejected', 'executed', 'expired', 'failed')",
            name="valid_status",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("workflow_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    action_type: Mapped[str] = mapped_column(
        String(64), nullable=False, default="refund"
    )
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    payload_hash: Mapped[str] = mapped_column(
        String(64), nullable=False, index=True
    )
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="pending"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    workflow_run: Mapped["WorkflowRun"] = relationship(back_populates="proposals")
    approvals: Mapped[list["Approval"]] = relationship(
        back_populates="proposal",
        cascade="all, delete-orphan",
    )
    refund_operations: Mapped[list["RefundOperation"]] = relationship(
        back_populates="proposal"
    )


class Approval(Base):
    """Human-in-the-loop approval record with expiry and reviewer decision audit."""

    __tablename__ = "approvals"
    __table_args__ = (
        CheckConstraint(
            "decision IN ('pending', 'approved', 'rejected')",
            name="valid_decision",
        ),
        CheckConstraint(
            "decision = 'pending' OR (reviewer_id IS NOT NULL AND decided_at IS NOT NULL)",
            name="decision_requires_reviewer_and_timestamp",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    proposal_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("action_proposals.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    reviewer_id: Mapped[str | None] = mapped_column(
        String(255), nullable=True, index=True
    )
    decision: Mapped[str] = mapped_column(
        String(32), nullable=False, default="pending"
    )
    decision_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    decided_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    proposal: Mapped["ActionProposal"] = relationship(back_populates="approvals")
