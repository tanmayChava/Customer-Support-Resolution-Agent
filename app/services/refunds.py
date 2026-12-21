import uuid
from dataclasses import dataclass

import httpx
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.models.refund_operation import RefundOperation
from app.models.returns import Return
from app.models.ticket import Ticket
from app.services.exceptions import (
    ConflictError,
    ForbiddenError,
    NotFoundError,
    UpstreamServiceError,
    ValidationError,
)
from app.services.orders import get_order_for_customer


@dataclass(frozen=True)
class RefundEligibilityResult:
    """Deterministic refund eligibility calculation for an order."""

    order_id: uuid.UUID
    eligible: bool
    currency: str
    paid_amount_minor: int
    refunded_amount_minor: int
    refundable_amount_minor: int
    reason: str


async def check_refund_eligibility(
    db: AsyncSession,
    order_id: uuid.UUID,
    customer_id: uuid.UUID,
) -> RefundEligibilityResult:
    """Check ownership, return receipt + inspection, and remaining refundable balance."""
    order = await get_order_for_customer(db, order_id=order_id, customer_id=customer_id)

    refunded_stmt = select(
        func.coalesce(func.sum(RefundOperation.amount_minor), 0)
    ).where(
        RefundOperation.order_id == order.id,
        RefundOperation.status != "failed",
    )
    refunded_amount_minor = int((await db.execute(refunded_stmt)).scalar_one())
    refundable_amount_minor = max(0, order.paid_amount_minor - refunded_amount_minor)

    return_stmt = (
        select(Return)
        .where(
            Return.order_id == order.id,
            Return.customer_id == customer_id,
        )
        .order_by(Return.created_at.desc())
    )
    return_record = (await db.execute(return_stmt)).scalars().first()

    if return_record is None:
        return RefundEligibilityResult(
            order_id=order.id,
            eligible=False,
            currency=order.currency,
            paid_amount_minor=order.paid_amount_minor,
            refunded_amount_minor=refunded_amount_minor,
            refundable_amount_minor=refundable_amount_minor,
            reason="No return record found for this order",
        )

    if return_record.status != "received" or return_record.received_at is None:
        return RefundEligibilityResult(
            order_id=order.id,
            eligible=False,
            currency=order.currency,
            paid_amount_minor=order.paid_amount_minor,
            refunded_amount_minor=refunded_amount_minor,
            refundable_amount_minor=refundable_amount_minor,
            reason="Return has not been received yet",
        )

    if not return_record.inspection_passed:
        return RefundEligibilityResult(
            order_id=order.id,
            eligible=False,
            currency=order.currency,
            paid_amount_minor=order.paid_amount_minor,
            refunded_amount_minor=refunded_amount_minor,
            refundable_amount_minor=refundable_amount_minor,
            reason="Return inspection has not passed",
        )

    if refundable_amount_minor <= 0:
        return RefundEligibilityResult(
            order_id=order.id,
            eligible=False,
            currency=order.currency,
            paid_amount_minor=order.paid_amount_minor,
            refunded_amount_minor=refunded_amount_minor,
            refundable_amount_minor=0,
            reason="Order has already been fully refunded",
        )

    return RefundEligibilityResult(
        order_id=order.id,
        eligible=True,
        currency=order.currency,
        paid_amount_minor=order.paid_amount_minor,
        refunded_amount_minor=refunded_amount_minor,
        refundable_amount_minor=refundable_amount_minor,
        reason="Order is eligible for refund",
    )


async def _call_mock_payment_refund(
    order_id: uuid.UUID,
    amount_minor: int,
    currency: str,
    idempotency_key: str,
    http_client: httpx.AsyncClient | None = None,
) -> None:
    """Send refund request to the mock payment service."""
    payload = {
        "order_id": str(order_id),
        "amount_minor": amount_minor,
        "currency": currency,
        "idempotency_key": idempotency_key,
    }
    if http_client is not None:
        response = await http_client.post("/payments/refunds", json=payload)
    else:
        settings = get_settings()
        async with httpx.AsyncClient(
            base_url=settings.MOCK_SERVICES_URL,
            timeout=10.0,
        ) as client:
            response = await client.post("/payments/refunds", json=payload)

    response.raise_for_status()


async def execute_manual_refund(
    db: AsyncSession,
    order_id: uuid.UUID,
    customer_id: uuid.UUID,
    idempotency_key: str,
    amount_minor: int | None = None,
    ticket_id: uuid.UUID | None = None,
    proposal_id: uuid.UUID | None = None,
    reason: str | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> RefundOperation:
    """Execute an idempotent refund against the mock payment service."""
    order = await get_order_for_customer(
        db, order_id=order_id, customer_id=customer_id, for_update=True
    )

    existing_stmt = select(RefundOperation).where(
        RefundOperation.idempotency_key == idempotency_key
    )
    existing = (await db.execute(existing_stmt)).scalar_one_or_none()
    if existing is not None:
        if existing.order_id != order_id:
            raise ConflictError(
                "Idempotency key is already associated with a different order"
            )
        if amount_minor is not None and existing.amount_minor != amount_minor:
            raise ConflictError(
                "Idempotency key is already associated with a different refund amount"
            )
        return existing

    eligibility = await check_refund_eligibility(
        db, order_id=order_id, customer_id=customer_id
    )
    if not eligibility.eligible:
        raise ConflictError(eligibility.reason)

    refund_amount = (
        amount_minor
        if amount_minor is not None
        else eligibility.refundable_amount_minor
    )
    if refund_amount <= 0:
        raise ValidationError("Refund amount must be positive")
    if refund_amount > eligibility.refundable_amount_minor:
        raise ValidationError(
            "Refund amount exceeds remaining refundable balance"
        )

    if ticket_id is not None:
        ticket_result = await db.execute(
            select(Ticket).where(Ticket.id == ticket_id)
        )
        ticket = ticket_result.scalar_one_or_none()
        if ticket is None:
            raise NotFoundError(f"Ticket {ticket_id} not found")
        if ticket.customer_id != customer_id:
            raise ForbiddenError("You do not have access to this ticket")
        if ticket.order_id is not None and ticket.order_id != order_id:
            raise ConflictError("Ticket is associated with a different order")

    refund_op = RefundOperation(
        order_id=order_id,
        ticket_id=ticket_id,
        proposal_id=proposal_id,
        idempotency_key=idempotency_key,
        amount_minor=refund_amount,
        currency=order.currency,
        status="pending",
        reason=reason,
    )
    db.add(refund_op)
    try:
        await db.commit()
        await db.refresh(refund_op)
    except IntegrityError as exc:
        await db.rollback()
        existing_after_race = (await db.execute(existing_stmt)).scalar_one_or_none()
        if existing_after_race is not None and existing_after_race.order_id == order_id:
            if (
                amount_minor is not None
                and existing_after_race.amount_minor != amount_minor
            ):
                raise ConflictError(
                    "Idempotency key is already associated with a different refund amount"
                )
            return existing_after_race
        raise ConflictError("Duplicate idempotency key") from exc

    try:
        await _call_mock_payment_refund(
            order_id=order_id,
            amount_minor=refund_amount,
            currency=order.currency,
            idempotency_key=idempotency_key,
            http_client=http_client,
        )
    except httpx.HTTPError as exc:
        refund_op.status = "failed"
        await db.commit()
        raise UpstreamServiceError(
            f"Payment service refund request failed: {exc}"
        ) from exc

    refund_op.status = "succeeded"
    if refund_amount == eligibility.refundable_amount_minor:
        order.status = "refunded"
    await db.commit()
    await db.refresh(refund_op)
    return refund_op
