import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.order import Order
from app.services.exceptions import ForbiddenError, NotFoundError


async def get_order_for_customer(
    db: AsyncSession,
    order_id: uuid.UUID,
    customer_id: uuid.UUID,
) -> Order:
    """Fetch an order by ID and enforce customer ownership."""
    result = await db.execute(select(Order).where(Order.id == order_id))
    order = result.scalar_one_or_none()
    if order is None:
        raise NotFoundError(f"Order {order_id} not found")
    if order.customer_id != customer_id:
        raise ForbiddenError("You do not have access to this order")
    return order
