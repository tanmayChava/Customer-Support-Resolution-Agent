import uuid

from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Mock Shipping & Payment Services")

_processed_refunds: dict[str, dict[str, object]] = {}


class RefundRequest(BaseModel):
    """Mock payment gateway refund request payload."""

    order_id: uuid.UUID
    amount_minor: int = Field(gt=0)
    currency: str = Field(min_length=3, max_length=3)
    idempotency_key: str = Field(min_length=1, max_length=128)


@app.get("/shipping/{order_id}")
async def get_shipping_status(order_id: uuid.UUID) -> dict[str, str]:
    """Return mock shipping status for an order."""
    return {
        "order_id": str(order_id),
        "carrier": "MockExpress",
        "tracking_number": f"TRK-{str(order_id)[:8].upper()}",
        "status": "delivered",
    }


@app.post("/payments/refunds")
async def create_payment_refund(payload: RefundRequest) -> dict[str, object]:
    """Simulate an idempotent payment gateway refund."""
    if payload.idempotency_key in _processed_refunds:
        return _processed_refunds[payload.idempotency_key]

    result: dict[str, object] = {
        "refund_id": str(uuid.uuid4()),
        "order_id": str(payload.order_id),
        "amount_minor": payload.amount_minor,
        "currency": payload.currency,
        "idempotency_key": payload.idempotency_key,
        "status": "succeeded",
    }
    _processed_refunds[payload.idempotency_key] = result
    return result
