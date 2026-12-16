import uuid
from typing import Any

import httpx
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.models.refund_operation import RefundOperation
from app.models.returns import Return
from app.models.ticket import Ticket
from app.services.exceptions import ForbiddenError, NotFoundError, ServiceError
from app.services.orders import get_order_for_customer
from app.services.refunds import check_refund_eligibility


class _OrderIdInput(BaseModel):
    """LLM-visible input schema for order-scoped read-only tools."""

    order_id: str = Field(..., description="The UUID of the customer order.")


class _TicketIdInput(BaseModel):
    """LLM-visible input schema for ticket lookup."""

    ticket_id: str = Field(..., description="The UUID of the support ticket.")


class _ToolRuntimeError(Exception):
    """Internal error raised when tool runtime context or input is invalid."""

    def __init__(self, error_code: str, message: str, retryable: bool = False) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.retryable = retryable


def _success(data: dict[str, Any]) -> dict[str, Any]:
    return {"success": True, "data": data}


def _error(
    error_code: str, message: str, *, retryable: bool = False
) -> dict[str, Any]:
    return {
        "success": False,
        "error_code": error_code,
        "retryable": retryable,
        "message": message,
    }


def _parse_uuid(raw_id: str, field_name: str) -> uuid.UUID:
    try:
        return uuid.UUID(str(raw_id).strip())
    except ValueError as exc:
        raise _ToolRuntimeError(
            f"INVALID_{field_name.upper()}",
            f"Invalid UUID for {field_name}: {raw_id}",
        ) from exc


def _get_runtime_context(config: RunnableConfig) -> tuple[AsyncSession, uuid.UUID]:
    """Extract DB session and authenticated_customer_id from RunnableConfig."""
    configurable = config.get("configurable") or {}
    db = configurable.get("db")
    raw_customer_id = configurable.get("authenticated_customer_id")

    if not isinstance(db, AsyncSession):
        raise _ToolRuntimeError(
            "MISSING_DB_SESSION",
            "Database session is missing from RunnableConfig['configurable']",
        )
    if raw_customer_id is None:
        raise _ToolRuntimeError(
            "UNAUTHENTICATED",
            "authenticated_customer_id is missing from RunnableConfig['configurable']",
        )

    customer_id = (
        raw_customer_id
        if isinstance(raw_customer_id, uuid.UUID)
        else _parse_uuid(str(raw_customer_id), "authenticated_customer_id")
    )
    return db, customer_id


def _map_service_error(exc: ServiceError) -> dict[str, Any]:
    # Never leak cross-customer order existence to the LLM tool layer.
    if isinstance(exc, (NotFoundError, ForbiddenError)):
        return _error("ORDER_NOT_FOUND", "Order not found")
    return _error("SERVICE_ERROR", exc.message)


@tool("get_order", args_schema=_OrderIdInput)
async def get_order(order_id: str, config: RunnableConfig) -> dict[str, Any]:
    """Fetch order details for an order belonging to the authenticated customer."""
    try:
        db, customer_id = _get_runtime_context(config)
        order_uuid = _parse_uuid(order_id, "order_id")
        order = await get_order_for_customer(
            db, order_id=order_uuid, customer_id=customer_id
        )
    except _ToolRuntimeError as exc:
        return _error(exc.error_code, exc.message, retryable=exc.retryable)
    except ServiceError as exc:
        return _map_service_error(exc)

    return _success(
        {
            "order_id": str(order.id),
            "order_number": order.order_number,
            "status": order.status,
            "currency": order.currency,
            "paid_amount_minor": order.paid_amount_minor,
            "created_at": order.created_at.isoformat(),
            "updated_at": order.updated_at.isoformat(),
        }
    )


@tool("get_return_status", args_schema=_OrderIdInput)
async def get_return_status(
    order_id: str, config: RunnableConfig
) -> dict[str, Any]:
    """Check return and inspection status for an order belonging to the authenticated customer."""
    try:
        db, customer_id = _get_runtime_context(config)
        order_uuid = _parse_uuid(order_id, "order_id")
        await get_order_for_customer(
            db, order_id=order_uuid, customer_id=customer_id
        )
        stmt = (
            select(Return)
            .where(
                Return.order_id == order_uuid,
                Return.customer_id == customer_id,
            )
            .order_by(Return.created_at.desc())
        )
        returns = list((await db.execute(stmt)).scalars().all())
    except _ToolRuntimeError as exc:
        return _error(exc.error_code, exc.message, retryable=exc.retryable)
    except ServiceError as exc:
        return _map_service_error(exc)

    serialized = [
        {
            "return_id": str(ret.id),
            "status": ret.status,
            "inspection_passed": ret.inspection_passed,
            "reason": ret.reason,
            "received_at": ret.received_at.isoformat() if ret.received_at else None,
            "created_at": ret.created_at.isoformat(),
        }
        for ret in returns
    ]
    return _success(
        {
            "order_id": str(order_uuid),
            "has_return": len(serialized) > 0,
            "latest_return": serialized[0] if serialized else None,
            "returns": serialized,
        }
    )


@tool("get_payment_status", args_schema=_OrderIdInput)
async def get_payment_status(
    order_id: str, config: RunnableConfig
) -> dict[str, Any]:
    """Fetch paid amount, refund history, and deterministic refund eligibility for an order."""
    try:
        db, customer_id = _get_runtime_context(config)
        order_uuid = _parse_uuid(order_id, "order_id")
        eligibility = await check_refund_eligibility(
            db, order_id=order_uuid, customer_id=customer_id
        )
        ops_stmt = (
            select(RefundOperation)
            .where(RefundOperation.order_id == order_uuid)
            .order_by(RefundOperation.created_at.desc())
        )
        refund_ops = list((await db.execute(ops_stmt)).scalars().all())
    except _ToolRuntimeError as exc:
        return _error(exc.error_code, exc.message, retryable=exc.retryable)
    except ServiceError as exc:
        return _map_service_error(exc)

    return _success(
        {
            "order_id": str(eligibility.order_id),
            "currency": eligibility.currency,
            "paid_amount_minor": eligibility.paid_amount_minor,
            "refunded_amount_minor": eligibility.refunded_amount_minor,
            "refundable_amount_minor": eligibility.refundable_amount_minor,
            "eligible_for_refund": eligibility.eligible,
            "eligibility_reason": eligibility.reason,
            "refund_operations": [
                {
                    "refund_operation_id": str(op.id),
                    "amount_minor": op.amount_minor,
                    "currency": op.currency,
                    "status": op.status,
                    "reason": op.reason,
                    "created_at": op.created_at.isoformat(),
                }
                for op in refund_ops
            ],
        }
    )


@tool("get_shipping_status", args_schema=_OrderIdInput)
async def get_shipping_status(
    order_id: str, config: RunnableConfig
) -> dict[str, Any]:
    """Fetch live shipping and tracking status for an owned order from the shipping service."""
    try:
        db, customer_id = _get_runtime_context(config)
        order_uuid = _parse_uuid(order_id, "order_id")
        await get_order_for_customer(
            db, order_id=order_uuid, customer_id=customer_id
        )
    except _ToolRuntimeError as exc:
        return _error(exc.error_code, exc.message, retryable=exc.retryable)
    except ServiceError as exc:
        return _map_service_error(exc)

    configurable = config.get("configurable") or {}
    http_client = configurable.get("http_client")
    try:
        if isinstance(http_client, httpx.AsyncClient):
            response = await http_client.get(f"/shipping/{order_uuid}")
        else:
            settings = get_settings()
            async with httpx.AsyncClient(
                base_url=settings.MOCK_SERVICES_URL, timeout=5.0
            ) as client:
                response = await client.get(f"/shipping/{order_uuid}")
        response.raise_for_status()
        shipping_data = response.json()
    except httpx.HTTPStatusError as exc:
        retryable = exc.response.status_code >= 500
        return _error(
            "SHIPPING_HTTP_ERROR",
            f"Shipping service returned status {exc.response.status_code}",
            retryable=retryable,
        )
    except httpx.RequestError as exc:
        return _error(
            "SHIPPING_UNAVAILABLE",
            f"Shipping service request failed: {exc}",
            retryable=True,
        )

    return _success(shipping_data)


@tool("get_ticket", args_schema=_TicketIdInput)
async def get_ticket(ticket_id: str, config: RunnableConfig) -> dict[str, Any]:
    """Fetch a support ticket belonging to the authenticated customer."""
    try:
        db, customer_id = _get_runtime_context(config)
        ticket_uuid = _parse_uuid(ticket_id, "ticket_id")
        result = await db.execute(select(Ticket).where(Ticket.id == ticket_uuid))
        ticket = result.scalar_one_or_none()
        if ticket is None:
            return _error("NOT_FOUND", f"Ticket {ticket_uuid} not found")
        if ticket.customer_id != customer_id:
            return _error("FORBIDDEN", "You do not have access to this ticket")
    except _ToolRuntimeError as exc:
        return _error(exc.error_code, exc.message, retryable=exc.retryable)

    return _success(
        {
            "ticket_id": str(ticket.id),
            "order_id": str(ticket.order_id) if ticket.order_id else None,
            "subject": ticket.subject,
            "description": ticket.description,
            "status": ticket.status,
            "created_at": ticket.created_at.isoformat(),
            "updated_at": ticket.updated_at.isoformat(),
        }
    )


SUPPORT_TOOLS = [
    get_order,
    get_return_status,
    get_payment_status,
    get_shipping_status,
    get_ticket,
]
