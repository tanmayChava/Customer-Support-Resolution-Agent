import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class TicketCreateRequest(BaseModel):
    """Request body for creating a support ticket."""

    order_id: uuid.UUID | None = None
    subject: str = Field(min_length=1, max_length=255)
    description: str = Field(min_length=1)


class TicketResponse(BaseModel):
    """Serialized support ticket response."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    customer_id: uuid.UUID
    order_id: uuid.UUID | None
    subject: str
    description: str
    status: str
    created_at: datetime
    updated_at: datetime


class OrderResponse(BaseModel):
    """Serialized order response."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    customer_id: uuid.UUID
    order_number: str
    status: str
    currency: str
    paid_amount_minor: int
    created_at: datetime
    updated_at: datetime


class RefundEligibilityResponse(BaseModel):
    """Deterministic refund eligibility response."""

    model_config = ConfigDict(from_attributes=True)

    order_id: uuid.UUID
    eligible: bool
    currency: str
    paid_amount_minor: int
    refunded_amount_minor: int
    refundable_amount_minor: int
    reason: str


class ManualRefundRequest(BaseModel):
    """Request body for the temporary Step 1 manual refund endpoint."""

    idempotency_key: str = Field(min_length=1, max_length=128)
    amount_minor: int | None = Field(default=None, gt=0)
    ticket_id: uuid.UUID | None = None
    reason: str | None = None


class RefundOperationResponse(BaseModel):
    """Serialized refund operation response."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    order_id: uuid.UUID
    ticket_id: uuid.UUID | None
    idempotency_key: str
    amount_minor: int
    currency: str
    status: str
    reason: str | None
    created_at: datetime
    updated_at: datetime
