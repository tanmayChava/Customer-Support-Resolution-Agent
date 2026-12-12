import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Integer, String, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base

if TYPE_CHECKING:
    from app.models.customer import Customer
    from app.models.refund_operation import RefundOperation
    from app.models.returns import Return
    from app.models.ticket import Ticket


class Order(Base):
    """Customer order with integer minor-unit paid amount."""

    __tablename__ = "orders"
    __table_args__ = (
        CheckConstraint(
            "paid_amount_minor >= 0",
            name="paid_amount_minor_non_negative",
        ),
        CheckConstraint(
            "char_length(currency) = 3",
            name="currency_iso3",
        ),
        CheckConstraint(
            "status IN ('placed', 'delivered', 'returned', 'refunded', 'cancelled')",
            name="valid_status",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    customer_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("customers.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    order_number: Mapped[str] = mapped_column(
        String(64), unique=True, nullable=False, index=True
    )
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="placed"
    )
    currency: Mapped[str] = mapped_column(
        String(3), nullable=False, default="USD"
    )
    paid_amount_minor: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    customer: Mapped["Customer"] = relationship(back_populates="orders")
    returns: Mapped[list["Return"]] = relationship(back_populates="order")
    tickets: Mapped[list["Ticket"]] = relationship(back_populates="order")
    refund_operations: Mapped[list["RefundOperation"]] = relationship(
        back_populates="order"
    )
