import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from app.models.ticket import Ticket
from app.services.orders import get_order_for_customer


async def create_ticket(
    db: AsyncSession,
    customer_id: uuid.UUID,
    subject: str,
    description: str,
    order_id: uuid.UUID | None = None,
) -> Ticket:
    """Create a support ticket, verifying order ownership if order_id is provided."""
    if order_id is not None:
        await get_order_for_customer(db, order_id=order_id, customer_id=customer_id)

    ticket = Ticket(
        customer_id=customer_id,
        order_id=order_id,
        subject=subject,
        description=description,
        status="open",
    )
    db.add(ticket)
    await db.commit()
    await db.refresh(ticket)
    return ticket
