import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.order import Order
from app.services.exceptions import ForbiddenError, NotFoundError


async def get_order_for_customer(
    db: AsyncSession,
    order_id: uuid.UUID,
    customer_id: uuid.UUID,
    for_update: bool = False,
) -> Order:
    """Fetch an order by ID and enforce customer ownership."""
    stmt = select(Order).where(Order.id == order_id)
    if for_update:
        stmt = stmt.with_for_update()
    result = await db.execute(stmt)
    order = result.scalar_one_or_none()
    if order is None:
        raise NotFoundError(f"Order {order_id} not found")
    if order.customer_id != customer_id:
        raise ForbiddenError("You do not have access to this order")
    return order
