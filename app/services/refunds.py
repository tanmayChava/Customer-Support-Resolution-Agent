import uuid
from dataclasses import dataclass
from typing import Any

import httpx
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.models.order import Order
from app.models.refund_operation import RefundOperation
from app.models.returns import Return
from app.models.ticket import Ticket
from app.models.workflow import ActionProposal
from app.services.audit import record_audit_event
from app.services.exceptions import (
    ConflictError,
    ForbiddenError,
    NotFoundError,
    UpstreamServiceError,
    ValidationError,
)
from app.services.orders import get_order_for_customer

ACTIVE_BALANCE_STATUSES = (
    "pending",
    "reserved",
    "submitted",
    "processing",
    "succeeded",
    "pending_reconciliation",
)
PROVIDER_STATUSES = frozenset({"submitted", "processing", "succeeded", "failed"})
DEFAULT_PAYMENT_TIMEOUT_SECONDS = 2.0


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


@dataclass(frozen=True)
class _Phase1Reservation:
    """Plain-value snapshot carried across Phase 2 with no open DB transaction."""

    operation_id: uuid.UUID
    order_id: uuid.UUID
    amount_minor: int
    currency: str
    idempotency_key: str
    run_id: uuid.UUID | None
    proposal_id: uuid.UUID
    should_dispatch: bool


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
        RefundOperation.status.in_(ACTIVE_BALANCE_STATUSES),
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


async def _post_mock_payment_refund(
    *,
    order_id: uuid.UUID,
    amount_minor: int,
    currency: str,
    idempotency_key: str,
    http_client: httpx.AsyncClient | None = None,
    timeout_seconds: float = DEFAULT_PAYMENT_TIMEOUT_SECONDS,
) -> httpx.Response:
    """Send POST /payments/refunds with an explicit short timeout."""
    payload = {
        "order_id": str(order_id),
        "amount_minor": amount_minor,
        "currency": currency,
        "idempotency_key": idempotency_key,
    }
    timeout = httpx.Timeout(timeout_seconds)
    if http_client is not None:
        return await http_client.post(
            "/payments/refunds", json=payload, timeout=timeout
        )

    settings = get_settings()
    async with httpx.AsyncClient(
        base_url=settings.MOCK_SERVICES_URL,
        timeout=timeout,
    ) as client:
        return await client.post("/payments/refunds", json=payload)


async def _get_mock_payment_refund_by_key(
    *,
    idempotency_key: str,
    http_client: httpx.AsyncClient | None = None,
    timeout_seconds: float = DEFAULT_PAYMENT_TIMEOUT_SECONDS,
) -> httpx.Response:
    """Query GET /payments/refunds/by-key/{idempotency_key} with an explicit timeout."""
    timeout = httpx.Timeout(timeout_seconds)
    path = f"/payments/refunds/by-key/{idempotency_key}"
    if http_client is not None:
        return await http_client.get(path, timeout=timeout)

    settings = get_settings()
    async with httpx.AsyncClient(
        base_url=settings.MOCK_SERVICES_URL,
        timeout=timeout,
    ) as client:
        return await client.get(path, timeout=timeout)


def _classify_provider_response(
    response: httpx.Response,
) -> tuple[str, str | None, str | None]:
    """Map an HTTP response from POST /payments/refunds to (status, provider_id, error)."""
    if 200 <= response.status_code < 300:
        try:
            body: dict[str, Any] = response.json()
        except ValueError:
            return (
                "pending_reconciliation",
                None,
                "Payment provider returned non-JSON 2xx response",
            )
        provider_status = str(body.get("status") or "").strip().lower()
        provider_refund_id = (
            str(body["refund_id"]) if body.get("refund_id") is not None else None
        )
        if provider_status in PROVIDER_STATUSES:
            return (provider_status, provider_refund_id, None)
        return (
            "pending_reconciliation",
            provider_refund_id,
            f"Unrecognized provider refund status: {provider_status!r}",
        )

    if response.status_code == 409:
        return (
            "pending_reconciliation",
            None,
            "HTTP 409 Conflict: idempotency key payload mismatch at provider",
        )

    if 400 <= response.status_code < 500:
        return (
            "failed",
            None,
            f"Payment provider rejected refund with HTTP {response.status_code}",
        )

    return (
        "pending_reconciliation",
        None,
        f"Ambiguous HTTP {response.status_code} response from payment provider",
    )


async def _update_order_refunded_if_complete(
    db: AsyncSession, order_id: uuid.UUID
) -> None:
    """Mark order status as 'refunded' when succeeded refunds cover paid_amount_minor."""
    order = (
        await db.execute(
            select(Order).where(Order.id == order_id).with_for_update()
        )
    ).scalar_one_or_none()
    if order is None:
        return

    succeeded_total = int(
        (
            await db.execute(
                select(func.coalesce(func.sum(RefundOperation.amount_minor), 0)).where(
                    RefundOperation.order_id == order_id,
                    RefundOperation.status == "succeeded",
                )
            )
        ).scalar_one()
    )
    if succeeded_total >= order.paid_amount_minor:
        order.status = "refunded"


async def execute_approved_refund(
    db: AsyncSession,
    *,
    proposal_id: uuid.UUID,
    approval_id: uuid.UUID,
    http_client: httpx.AsyncClient | None = None,
    timeout_seconds: float = DEFAULT_PAYMENT_TIMEOUT_SECONDS,
    actor: str = "system",
) -> RefundOperation:
    """Execute an approved refund using the 3-phase safe execution pattern.

    Phase 1: Short transaction locking Order FOR UPDATE, re-verifying approval and
             active refundable balance, reserving refund_operations with
             idempotency_key = f"refund:{proposal_id}", and committing BEFORE HTTP.
    Phase 2: Call POST /payments/refunds outside any DB transaction with a short timeout.
    Phase 3: Short transaction recording verified provider status or pending_reconciliation.
    """
    idempotency_key = f"refund:{proposal_id}"

    # ---- Phase 1: Short DB transaction (committed BEFORE any HTTP call) ----
    proposal_row = (
        await db.execute(
            select(ActionProposal).where(ActionProposal.id == proposal_id)
        )
    ).scalar_one_or_none()
    if proposal_row is None:
        await db.rollback()
        raise NotFoundError(f"Proposal {proposal_id} not found")

    raw_order_id = (proposal_row.payload or {}).get("order_id")
    if not raw_order_id:
        await db.rollback()
        raise ValidationError("Proposal payload is missing order_id")
    try:
        target_order_id = uuid.UUID(str(raw_order_id))
    except ValueError as exc:
        await db.rollback()
        raise ValidationError(
            f"Invalid order_id in proposal payload: {raw_order_id!r}"
        ) from exc

    # Lock order row to serialize concurrent refund reservations for this order
    locked_order = (
        await db.execute(
            select(Order).where(Order.id == target_order_id).with_for_update()
        )
    ).scalar_one_or_none()
    if locked_order is None:
        await db.rollback()
        raise NotFoundError(f"Order {target_order_id} not found")

    existing = (
        await db.execute(
            select(RefundOperation).where(
                RefundOperation.idempotency_key == idempotency_key
            )
        )
    ).scalar_one_or_none()

    if existing is not None:
        if existing.order_id != target_order_id:
            await db.rollback()
            raise ConflictError(
                "Idempotency key is already associated with a different order"
            )
        raw_amount = (proposal_row.payload or {}).get("amount_minor")
        if raw_amount is not None and existing.amount_minor != raw_amount:
            await db.rollback()
            raise ConflictError(
                "Idempotency key is already associated with a different refund amount"
            )
        reservation = _Phase1Reservation(
            operation_id=existing.id,
            order_id=existing.order_id,
            amount_minor=existing.amount_minor,
            currency=existing.currency,
            idempotency_key=existing.idempotency_key,
            run_id=proposal_row.run_id,
            proposal_id=proposal_id,
            should_dispatch=(existing.status == "reserved"),
        )
        await db.commit()
    else:
        from app.services.approvals import verify_approval_for_execution

        try:
            verified = await verify_approval_for_execution(
                db, proposal_id=proposal_id, approval_id=approval_id
            )
        except Exception:
            await db.rollback()
            raise

        refund_amount = (
            verified.proposal.payload.get("amount_minor")
            if verified.proposal.payload.get("amount_minor") is not None
            else verified.eligibility.refundable_amount_minor
        )
        raw_ticket_id = verified.proposal.payload.get("ticket_id")
        ticket_id = uuid.UUID(str(raw_ticket_id)) if raw_ticket_id else verified.workflow_run.ticket_id

        refund_op = RefundOperation(
            id=uuid.uuid4(),
            order_id=verified.eligibility.order_id,
            ticket_id=ticket_id,
            proposal_id=proposal_id,
            idempotency_key=idempotency_key,
            amount_minor=refund_amount,
            currency=verified.eligibility.currency,
            status="reserved",
            reason=verified.proposal.payload.get("reason"),
        )
        db.add(refund_op)
        await db.flush()

        await record_audit_event(
            db,
            actor=actor,
            event_type="refund_reserved",
            run_id=verified.workflow_run.id,
            payload={
                "operation_id": str(refund_op.id),
                "proposal_id": str(proposal_id),
                "approval_id": str(approval_id),
                "order_id": str(refund_op.order_id),
                "amount_minor": refund_op.amount_minor,
                "currency": refund_op.currency,
                "idempotency_key": refund_op.idempotency_key,
            },
            commit=False,
        )

        reservation = _Phase1Reservation(
            operation_id=refund_op.id,
            order_id=refund_op.order_id,
            amount_minor=refund_op.amount_minor,
            currency=refund_op.currency,
            idempotency_key=refund_op.idempotency_key,
            run_id=verified.workflow_run.id,
            proposal_id=proposal_id,
            should_dispatch=True,
        )

        try:
            # Release all DB locks and close transaction BEFORE Phase 2 HTTP call
            await db.commit()
        except IntegrityError:
            await db.rollback()
            existing_after_race = (
                await db.execute(
                    select(RefundOperation).where(
                        RefundOperation.idempotency_key == idempotency_key
                    )
                )
            ).scalar_one_or_none()
            await db.commit()
            if existing_after_race is None:
                raise
            return existing_after_race

    if not reservation.should_dispatch:
        final_existing = (
            await db.execute(
                select(RefundOperation).where(
                    RefundOperation.id == reservation.operation_id
                )
            )
        ).scalar_one()
        return final_existing

    # ---- Phase 2: External HTTP call with NO open DB transaction ----
    if db.in_transaction():
        raise RuntimeError(
            "Database transaction must not be held open during payment HTTP call"
        )

    try:
        response = await _post_mock_payment_refund(
            order_id=reservation.order_id,
            amount_minor=reservation.amount_minor,
            currency=reservation.currency,
            idempotency_key=reservation.idempotency_key,
            http_client=http_client,
            timeout_seconds=timeout_seconds,
        )
        next_status, provider_refund_id, error_message = _classify_provider_response(
            response
        )
    except (httpx.TimeoutException, httpx.TransportError) as exc:
        next_status = "pending_reconciliation"
        provider_refund_id = None
        error_message = f"Ambiguous transport/timeout error: {exc}"

    # ---- Phase 3: Short DB transaction recording verified provider status ----
    op_row = (
        await db.execute(
            select(RefundOperation)
            .where(RefundOperation.id == reservation.operation_id)
            .with_for_update()
        )
    ).scalar_one()

    op_row.status = next_status
    if provider_refund_id is not None:
        op_row.provider_refund_id = provider_refund_id
    op_row.last_error = error_message

    if next_status == "succeeded":
        await _update_order_refunded_if_complete(db, reservation.order_id)

    await record_audit_event(
        db,
        actor=actor,
        event_type=f"refund_{next_status}",
        run_id=reservation.run_id,
        payload={
            "operation_id": str(reservation.operation_id),
            "proposal_id": str(reservation.proposal_id),
            "order_id": str(reservation.order_id),
            "idempotency_key": reservation.idempotency_key,
            "status": next_status,
            "provider_refund_id": provider_refund_id,
            "error": error_message,
        },
        commit=False,
    )

    await db.commit()
    await db.refresh(op_row)
    return op_row


async def reconcile_refund_operation(
    db: AsyncSession,
    operation_id: uuid.UUID,
    *,
    http_client: httpx.AsyncClient | None = None,
    timeout_seconds: float = DEFAULT_PAYMENT_TIMEOUT_SECONDS,
    actor: str = "reconciler",
) -> RefundOperation:
    """Reconcile a refund operation by querying GET /payments/refunds/by-key/{key} first.

    Never issues a duplicate POST /payments/refunds call.
    """
    # Short read transaction -> snapshot plain values -> close before HTTP call
    op = (
        await db.execute(
            select(RefundOperation).where(RefundOperation.id == operation_id)
        )
    ).scalar_one_or_none()
    if op is None:
        await db.rollback()
        raise NotFoundError(f"RefundOperation {operation_id} not found")

    run_id: uuid.UUID | None = None
    if op.proposal_id is not None:
        run_id = (
            await db.execute(
                select(ActionProposal.run_id).where(
                    ActionProposal.id == op.proposal_id
                )
            )
        ).scalar_one_or_none()

    op_id = op.id
    order_id = op.order_id
    amount_minor = op.amount_minor
    currency = op.currency.upper()
    idempotency_key = op.idempotency_key
    current_status = op.status
    await db.commit()

    if current_status == "succeeded":
        return op

    if db.in_transaction():
        raise RuntimeError(
            "Database transaction must not be held open during reconciliation HTTP call"
        )

    event_type: str
    new_status = current_status
    provider_refund_id: str | None = None
    error_message: str | None = None

    try:
        response = await _get_mock_payment_refund_by_key(
            idempotency_key=idempotency_key,
            http_client=http_client,
            timeout_seconds=timeout_seconds,
        )
    except (httpx.TimeoutException, httpx.TransportError) as exc:
        new_status = "pending_reconciliation"
        error_message = f"Reconciliation GET failed: {exc}"
        event_type = "refund_reconciliation_error"
    else:
        if response.status_code == 200:
            body: dict[str, Any] = response.json()
            provider_status = str(body.get("status") or "").strip().lower()
            provider_refund_id = (
                str(body["refund_id"]) if body.get("refund_id") is not None else None
            )
            mismatch = (
                str(body.get("order_id")) != str(order_id)
                or body.get("amount_minor") != amount_minor
                or str(body.get("currency") or "").upper() != currency
            )
            if mismatch:
                new_status = "pending_reconciliation"
                error_message = "Provider refund payload does not match local operation"
                event_type = "refund_reconciliation_mismatch"
            elif provider_status in PROVIDER_STATUSES:
                new_status = provider_status
                error_message = None
                event_type = "refund_reconciled"
            else:
                new_status = "pending_reconciliation"
                error_message = (
                    f"Unrecognized provider status during reconciliation: {provider_status!r}"
                )
                event_type = "refund_reconciliation_error"
        elif response.status_code == 404:
            new_status = "pending_reconciliation"
            error_message = (
                f"Provider returned 404 for idempotency_key {idempotency_key!r}"
            )
            event_type = "refund_reconciliation_not_found"
        else:
            new_status = "pending_reconciliation"
            error_message = (
                f"Reconciliation GET returned HTTP {response.status_code}"
            )
            event_type = "refund_reconciliation_error"

    op_row = (
        await db.execute(
            select(RefundOperation)
            .where(RefundOperation.id == op_id)
            .with_for_update()
        )
    ).scalar_one()

    op_row.status = new_status
    if provider_refund_id is not None:
        op_row.provider_refund_id = provider_refund_id
    op_row.last_error = error_message

    if new_status == "succeeded":
        await _update_order_refunded_if_complete(db, order_id)

    await record_audit_event(
        db,
        actor=actor,
        event_type=event_type,
        run_id=run_id,
        payload={
            "operation_id": str(op_id),
            "order_id": str(order_id),
            "idempotency_key": idempotency_key,
            "previous_status": current_status,
            "status": new_status,
            "provider_refund_id": provider_refund_id,
            "error": error_message,
        },
        commit=False,
    )

    await db.commit()
    await db.refresh(op_row)
    return op_row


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
            await db.rollback()
            raise ConflictError(
                "Idempotency key is already associated with a different order"
            )
        if amount_minor is not None and existing.amount_minor != amount_minor:
            await db.rollback()
            raise ConflictError(
                "Idempotency key is already associated with a different refund amount"
            )
        await db.commit()
        return existing

    eligibility = await check_refund_eligibility(
        db, order_id=order_id, customer_id=customer_id
    )
    if not eligibility.eligible:
        await db.rollback()
        raise ConflictError(eligibility.reason)

    refund_amount = (
        amount_minor
        if amount_minor is not None
        else eligibility.refundable_amount_minor
    )
    if refund_amount <= 0:
        await db.rollback()
        raise ValidationError("Refund amount must be positive")
    if refund_amount > eligibility.refundable_amount_minor:
        await db.rollback()
        raise ValidationError(
            "Refund amount exceeds remaining refundable balance"
        )

    if ticket_id is not None:
        ticket_result = await db.execute(
            select(Ticket).where(Ticket.id == ticket_id)
        )
        ticket = ticket_result.scalar_one_or_none()
        if ticket is None:
            await db.rollback()
            raise NotFoundError(f"Ticket {ticket_id} not found")
        if ticket.customer_id != customer_id:
            await db.rollback()
            raise ForbiddenError("You do not have access to this ticket")
        if ticket.order_id is not None and ticket.order_id != order_id:
            await db.rollback()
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

    op_id = refund_op.id
    order_currency = order.currency
    if db.in_transaction():
        await db.commit()

    try:
        response = await _post_mock_payment_refund(
            order_id=order_id,
            amount_minor=refund_amount,
            currency=order_currency,
            idempotency_key=idempotency_key,
            http_client=http_client,
        )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        op_row = (
            await db.execute(
                select(RefundOperation).where(RefundOperation.id == op_id)
            )
        ).scalar_one()
        op_row.status = "failed"
        op_row.last_error = str(exc)
        await db.commit()
        raise UpstreamServiceError(
            f"Payment service refund request failed: {exc}"
        ) from exc

    op_row = (
        await db.execute(
            select(RefundOperation).where(RefundOperation.id == op_id)
        )
    ).scalar_one()
    op_row.status = "succeeded"
    await _update_order_refunded_if_complete(db, order_id)
    await db.commit()
    await db.refresh(op_row)
    return op_row
