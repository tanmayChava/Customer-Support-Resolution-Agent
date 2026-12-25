import asyncio
import uuid
from dataclasses import dataclass, field
from typing import Literal

from fastapi import FastAPI, Header, HTTPException, status
from pydantic import BaseModel, Field

app = FastAPI(title="Mock Shipping & Payment Services")

FaultMode = Literal[
    "normal",
    "timeout_after_accept",
    "temporary_503",
    "shipping_timeout",
]


@dataclass
class FaultState:
    """In-memory fault injection state for tests."""

    mode: FaultMode = "normal"
    fail_count: int = 1
    remaining_failures: int = 0
    sleep_seconds: float = 5.0
    refund_attempts: dict[str, int] = field(default_factory=dict)


_processed_refunds: dict[str, dict[str, object]] = {}
_fault_state = FaultState()


class RefundRequest(BaseModel):
    """Mock payment gateway refund request payload."""

    order_id: uuid.UUID
    amount_minor: int = Field(gt=0)
    currency: str = Field(min_length=3, max_length=3)
    idempotency_key: str = Field(min_length=1, max_length=128)


class FaultConfigRequest(BaseModel):
    """Test-only admin payload for configuring mock fault injection."""

    mode: FaultMode = "normal"
    fail_count: int = Field(default=1, ge=0, le=20)
    sleep_seconds: float = Field(default=5.0, ge=0.0, le=30.0)


def reset_mock_state() -> None:
    """Reset the mock ledger and fault injection configuration (for tests)."""
    _processed_refunds.clear()
    _fault_state.mode = "normal"
    _fault_state.fail_count = 1
    _fault_state.remaining_failures = 0
    _fault_state.sleep_seconds = 5.0
    _fault_state.refund_attempts.clear()


def _resolve_fault_mode(header_mode: str | None) -> FaultMode:
    if header_mode and header_mode.strip():
        candidate = header_mode.strip().lower()
        if candidate not in (
            "normal",
            "timeout_after_accept",
            "temporary_503",
            "shipping_timeout",
        ):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unknown X-Mock-Fault-Mode: {header_mode!r}",
            )
        return candidate  # type: ignore[return-value]
    return _fault_state.mode


@app.post("/admin/faults")
async def set_fault_config(payload: FaultConfigRequest) -> dict[str, object]:
    """Test-only admin endpoint to configure fault injection mode."""
    _fault_state.mode = payload.mode
    _fault_state.fail_count = payload.fail_count
    _fault_state.remaining_failures = (
        payload.fail_count if payload.mode == "temporary_503" else 0
    )
    _fault_state.sleep_seconds = payload.sleep_seconds
    return {
        "mode": _fault_state.mode,
        "fail_count": _fault_state.fail_count,
        "remaining_failures": _fault_state.remaining_failures,
        "sleep_seconds": _fault_state.sleep_seconds,
    }


@app.get("/admin/faults")
async def get_fault_config() -> dict[str, object]:
    """Inspect current mock fault injection settings."""
    return {
        "mode": _fault_state.mode,
        "fail_count": _fault_state.fail_count,
        "remaining_failures": _fault_state.remaining_failures,
        "sleep_seconds": _fault_state.sleep_seconds,
    }


@app.post("/admin/reset")
async def admin_reset() -> dict[str, str]:
    """Test-only endpoint to clear the mock refund ledger and fault state."""
    reset_mock_state()
    return {"status": "reset"}


@app.get("/shipping/{order_id}")
async def get_shipping_status(
    order_id: uuid.UUID,
    x_mock_fault_mode: str | None = Header(default=None, alias="X-Mock-Fault-Mode"),
) -> dict[str, str]:
    """Return mock shipping status for an order, supporting shipping_timeout fault."""
    mode = _resolve_fault_mode(x_mock_fault_mode)
    if mode == "shipping_timeout":
        await asyncio.sleep(_fault_state.sleep_seconds)
    return {
        "order_id": str(order_id),
        "carrier": "MockExpress",
        "tracking_number": f"TRK-{str(order_id)[:8].upper()}",
        "status": "delivered",
    }


@app.get("/payments/refunds/by-key/{idempotency_key}")
async def get_payment_refund_by_key(idempotency_key: str) -> dict[str, object]:
    """Return the stored mock refund operation for an idempotency key, or 404."""
    record = _processed_refunds.get(idempotency_key)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No refund found for idempotency_key {idempotency_key!r}",
        )
    return record


@app.post("/payments/refunds")
async def create_payment_refund(
    payload: RefundRequest,
    x_mock_fault_mode: str | None = Header(default=None, alias="X-Mock-Fault-Mode"),
) -> dict[str, object]:
    """Simulate a strictly idempotent payment gateway refund with fault injection."""
    mode = _resolve_fault_mode(x_mock_fault_mode)
    normalized_currency = payload.currency.upper()

    # Check strict idempotency before applying transient faults if already accepted
    existing = _processed_refunds.get(payload.idempotency_key)
    if existing is not None:
        if (
            existing["order_id"] != str(payload.order_id)
            or existing["amount_minor"] != payload.amount_minor
            or str(existing["currency"]).upper() != normalized_currency
        ):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Idempotency key already used with a different refund payload",
            )
        return existing

    if mode == "temporary_503":
        if _fault_state.remaining_failures > 0:
            _fault_state.remaining_failures -= 1
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Simulated temporary payment gateway outage",
            )
        # Header-only temporary_503 without configured counter still fails once per key
        if x_mock_fault_mode is not None and _fault_state.mode != "temporary_503":
            attempts = _fault_state.refund_attempts.get(payload.idempotency_key, 0)
            if attempts < _fault_state.fail_count:
                _fault_state.refund_attempts[payload.idempotency_key] = attempts + 1
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Simulated temporary payment gateway outage",
                )

    result: dict[str, object] = {
        "refund_id": str(uuid.uuid4()),
        "order_id": str(payload.order_id),
        "amount_minor": payload.amount_minor,
        "currency": normalized_currency,
        "idempotency_key": payload.idempotency_key,
        "status": "succeeded",
    }
    _processed_refunds[payload.idempotency_key] = result

    if mode == "timeout_after_accept":
        await asyncio.sleep(_fault_state.sleep_seconds)

    return result
