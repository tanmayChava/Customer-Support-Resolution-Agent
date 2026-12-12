import uuid

from fastapi import Depends, Header, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db
from app.models.customer import Customer


async def get_authenticated_customer_id(
    x_customer_subject: str | None = Header(
        default=None, alias="X-Customer-Subject"
    ),
    db: AsyncSession = Depends(get_db),
) -> uuid.UUID:
    """Resolve X-Customer-Subject header to an existing customer UUID."""
    if not x_customer_subject or not x_customer_subject.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-Customer-Subject header",
        )

    subject = x_customer_subject.strip()
    try:
        customer_uuid = uuid.UUID(subject)
        stmt = select(Customer.id).where(Customer.id == customer_uuid)
    except ValueError:
        stmt = select(Customer.id).where(Customer.email == subject)

    result = await db.execute(stmt)
    customer_id = result.scalar_one_or_none()
    if customer_id is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid X-Customer-Subject",
        )
    return customer_id
