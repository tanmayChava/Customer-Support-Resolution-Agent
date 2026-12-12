import asyncio
import sys
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sqlalchemy.dialects.postgresql import insert as pg_insert

# Ensure project root is importable when invoked as `python scripts/seed_data.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.db.session import async_session_maker, engine
from app.models import Customer, Order, RefundOperation, Return

ALICE_ID = uuid.UUID("11111111-1111-1111-1111-111111111111")
BOB_ID = uuid.UUID("22222222-2222-2222-2222-222222222222")

ORDER_ELIGIBLE_RETURN_ID = uuid.UUID("aaaaaaaa-0001-0001-0001-000000000001")
ORDER_UNRETURNED_ID = uuid.UUID("aaaaaaaa-0001-0001-0001-000000000002")
ORDER_ALREADY_REFUNDED_ID = uuid.UUID("aaaaaaaa-0001-0001-0001-000000000003")
ORDER_BOB_ID = uuid.UUID("bbbbbbbb-0002-0002-0002-000000000001")

RETURN_ELIGIBLE_ID = uuid.UUID("cccccccc-0001-0001-0001-000000000001")
RETURN_REFUNDED_ID = uuid.UUID("cccccccc-0001-0001-0001-000000000003")
RETURN_BOB_ID = uuid.UUID("cccccccc-0002-0002-0002-000000000001")

REFUND_ALREADY_DONE_ID = uuid.UUID("dddddddd-0001-0001-0001-000000000003")


async def seed() -> None:
    """Idempotently seed customers, orders, returns, and refund operations."""
    now = datetime.now(UTC)

    customers = [
        {
            "id": ALICE_ID,
            "email": "alice@example.com",
            "full_name": "Alice Johnson",
        },
        {
            "id": BOB_ID,
            "email": "bob@example.com",
            "full_name": "Bob Smith",
        },
    ]

    orders = [
        {
            "id": ORDER_ELIGIBLE_RETURN_ID,
            "customer_id": ALICE_ID,
            "order_number": "ORD-1001",
            "status": "returned",
            "currency": "USD",
            "paid_amount_minor": 4999,
        },
        {
            "id": ORDER_UNRETURNED_ID,
            "customer_id": ALICE_ID,
            "order_number": "ORD-1002",
            "status": "delivered",
            "currency": "USD",
            "paid_amount_minor": 2500,
        },
        {
            "id": ORDER_ALREADY_REFUNDED_ID,
            "customer_id": ALICE_ID,
            "order_number": "ORD-1003",
            "status": "refunded",
            "currency": "USD",
            "paid_amount_minor": 7500,
        },
        {
            "id": ORDER_BOB_ID,
            "customer_id": BOB_ID,
            "order_number": "ORD-2001",
            "status": "returned",
            "currency": "USD",
            "paid_amount_minor": 12000,
        },
    ]

    returns = [
        {
            "id": RETURN_ELIGIBLE_ID,
            "order_id": ORDER_ELIGIBLE_RETURN_ID,
            "customer_id": ALICE_ID,
            "status": "received",
            "reason": "Wrong size",
            "inspection_passed": True,
            "received_at": now - timedelta(days=1),
        },
        {
            "id": RETURN_REFUNDED_ID,
            "order_id": ORDER_ALREADY_REFUNDED_ID,
            "customer_id": ALICE_ID,
            "status": "received",
            "reason": "Item arrived damaged",
            "inspection_passed": True,
            "received_at": now - timedelta(days=5),
        },
        {
            "id": RETURN_BOB_ID,
            "order_id": ORDER_BOB_ID,
            "customer_id": BOB_ID,
            "status": "received",
            "reason": "Changed mind",
            "inspection_passed": True,
            "received_at": now - timedelta(days=2),
        },
    ]

    refunds = [
        {
            "id": REFUND_ALREADY_DONE_ID,
            "order_id": ORDER_ALREADY_REFUNDED_ID,
            "ticket_id": None,
            "idempotency_key": "seed-refund-ord-1003",
            "amount_minor": 7500,
            "currency": "USD",
            "status": "succeeded",
            "reason": "Initial refund for damaged item",
        },
    ]

    async with async_session_maker() as session:
        async with session.begin():
            await session.execute(
                pg_insert(Customer).values(customers).on_conflict_do_nothing(
                    index_elements=["id"]
                )
            )
            await session.execute(
                pg_insert(Order).values(orders).on_conflict_do_nothing(
                    index_elements=["id"]
                )
            )
            await session.execute(
                pg_insert(Return).values(returns).on_conflict_do_nothing(
                    index_elements=["id"]
                )
            )
            await session.execute(
                pg_insert(RefundOperation).values(refunds).on_conflict_do_nothing(
                    index_elements=["id"]
                )
            )

    await engine.dispose()
    print("Seed completed successfully.")


if __name__ == "__main__":
    asyncio.run(seed())
