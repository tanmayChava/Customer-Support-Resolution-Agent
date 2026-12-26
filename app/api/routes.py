import uuid
from collections.abc import AsyncGenerator

import httpx
from fastapi import APIRouter, Depends, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.dependencies import get_authenticated_customer_id
from app.db.session import get_db
from app.models.order import Order
from app.services import (
    check_refund_eligibility,
    create_ticket,
    execute_manual_refund,
    get_order_for_customer,
)
from app.api.schemas import (
    ManualRefundRequest,
    OrderResponse,
    RefundEligibilityResponse,
    RefundOperationResponse,
    TicketCreateRequest,
    TicketResponse,
)

router = APIRouter()


async def get_payment_client() -> AsyncGenerator[httpx.AsyncClient | None, None]:
    """Dependency hook for injecting an httpx.AsyncClient in tests."""
    yield None


@router.post(
    "/tickets",
    response_model=TicketResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_ticket_route(
    payload: TicketCreateRequest,
    customer_id: uuid.UUID = Depends(get_authenticated_customer_id),
    db: AsyncSession = Depends(get_db),
) -> TicketResponse:
    """Create a support ticket for the authenticated customer."""
    ticket = await create_ticket(
        db=db,
        customer_id=customer_id,
        order_id=payload.order_id,
        subject=payload.subject,
        description=payload.description,
    )
    return TicketResponse.model_validate(ticket)


@router.get("/orders", response_model=list[OrderResponse])
async def list_orders_route(
    customer_id: uuid.UUID = Depends(get_authenticated_customer_id),
    db: AsyncSession = Depends(get_db),
) -> list[OrderResponse]:
    """List orders owned by the authenticated customer."""
    orders = (
        await db.execute(
            select(Order)
            .where(Order.customer_id == customer_id)
            .order_by(Order.order_number.asc())
        )
    ).scalars().all()
    return [OrderResponse.model_validate(o) for o in orders]


@router.get("/orders/{order_id}", response_model=OrderResponse)
async def get_order_route(
    order_id: uuid.UUID,
    customer_id: uuid.UUID = Depends(get_authenticated_customer_id),
    db: AsyncSession = Depends(get_db),
) -> OrderResponse:
    """Get an order owned by the authenticated customer."""
    order = await get_order_for_customer(
        db=db,
        order_id=order_id,
        customer_id=customer_id,
    )
    return OrderResponse.model_validate(order)


@router.get(
    "/orders/{order_id}/refund-eligibility",
    response_model=RefundEligibilityResponse,
)
async def get_refund_eligibility_route(
    order_id: uuid.UUID,
    customer_id: uuid.UUID = Depends(get_authenticated_customer_id),
    db: AsyncSession = Depends(get_db),
) -> RefundEligibilityResponse:
    """Check deterministic refund eligibility for an owned order."""
    eligibility = await check_refund_eligibility(
        db=db,
        order_id=order_id,
        customer_id=customer_id,
    )
    return RefundEligibilityResponse.model_validate(eligibility)


@router.post(
    "/orders/{order_id}/manual-refund",
    response_model=RefundOperationResponse,
)
async def manual_refund_route(
    order_id: uuid.UUID,
    payload: ManualRefundRequest,
    customer_id: uuid.UUID = Depends(get_authenticated_customer_id),
    db: AsyncSession = Depends(get_db),
    payment_client: httpx.AsyncClient | None = Depends(get_payment_client),
) -> RefundOperationResponse:
    """Temporary Step 1 route to execute an idempotent manual refund."""
    refund_op = await execute_manual_refund(
        db=db,
        order_id=order_id,
        customer_id=customer_id,
        idempotency_key=payload.idempotency_key,
        amount_minor=payload.amount_minor,
        ticket_id=payload.ticket_id,
        reason=payload.reason,
        http_client=payment_client,
    )
    return RefundOperationResponse.model_validate(refund_op)
