import uuid
from collections.abc import AsyncGenerator

import httpx
import pytest
import pytest_asyncio
from sqlalchemy import delete, select, update

from app.api.routes import get_payment_client
from app.db.session import async_session_maker, engine
from app.main import app
from app.models import Order, RefundOperation, Ticket, WorkflowRun
from mock_services.main import app as mock_app
from scripts.seed_data import (
    ALICE_ID,
    BOB_ID,
    ORDER_ALREADY_REFUNDED_ID,
    ORDER_BOB_ID,
    ORDER_ELIGIBLE_RETURN_ID,
    ORDER_UNRETURNED_ID,
    seed,
)


@pytest_asyncio.fixture(scope="session", autouse=True)
async def setup_database() -> AsyncGenerator[None, None]:
    """Ensure seed data is present and dispose engine after test session."""
    await seed()
    yield
    await engine.dispose()


@pytest_asyncio.fixture
async def client() -> AsyncGenerator[httpx.AsyncClient, None]:
    """Provide an AsyncClient wired to the FastAPI app and in-process mock payment app."""
    mock_transport = httpx.ASGITransport(app=mock_app)
    async with httpx.AsyncClient(
        transport=mock_transport, base_url="http://mock-services"
    ) as payment_client:

        async def _override_payment_client() -> AsyncGenerator[httpx.AsyncClient, None]:
            yield payment_client

        app.dependency_overrides[get_payment_client] = _override_payment_client
        app_transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=app_transport, base_url="http://testserver"
        ) as api_client:
            yield api_client
        app.dependency_overrides.clear()


@pytest_asyncio.fixture
async def clean_eligible_order() -> AsyncGenerator[None, None]:
    """Reset ORD-1001 before and after refund tests so the suite is repeatable."""

    async def _reset() -> None:
        async with async_session_maker() as session:
            async with session.begin():
                await session.execute(
                    delete(RefundOperation).where(
                        RefundOperation.order_id == ORDER_ELIGIBLE_RETURN_ID
                    )
                )
                ticket_subq = select(Ticket.id).where(
                    Ticket.order_id == ORDER_ELIGIBLE_RETURN_ID
                )
                await session.execute(
                    delete(WorkflowRun).where(
                        WorkflowRun.ticket_id.in_(ticket_subq)
                    )
                )
                await session.execute(
                    delete(Ticket).where(
                        Ticket.order_id == ORDER_ELIGIBLE_RETURN_ID
                    )
                )
                await session.execute(
                    update(Order)
                    .where(Order.id == ORDER_ELIGIBLE_RETURN_ID)
                    .values(status="returned")
                )

    await _reset()
    yield
    await _reset()


async def test_auth_missing_and_invalid_subject(client: httpx.AsyncClient) -> None:
    """Missing or unknown X-Customer-Subject must return 401."""
    missing = await client.get(f"/orders/{ORDER_ELIGIBLE_RETURN_ID}")
    assert missing.status_code == 401

    invalid = await client.get(
        f"/orders/{ORDER_ELIGIBLE_RETURN_ID}",
        headers={"X-Customer-Subject": "unknown@example.com"},
    )
    assert invalid.status_code == 401


async def test_eligible_return_order_and_idempotent_refund(
    client: httpx.AsyncClient,
    clean_eligible_order: None,
) -> None:
    """Alice can view ORD-1001, verify eligibility, and execute an idempotent refund."""
    headers = {"X-Customer-Subject": str(ALICE_ID)}

    order_resp = await client.get(
        f"/orders/{ORDER_ELIGIBLE_RETURN_ID}", headers=headers
    )
    assert order_resp.status_code == 200
    assert order_resp.json()["order_number"] == "ORD-1001"
    assert order_resp.json()["paid_amount_minor"] == 4999

    elig_resp = await client.get(
        f"/orders/{ORDER_ELIGIBLE_RETURN_ID}/refund-eligibility",
        headers=headers,
    )
    assert elig_resp.status_code == 200
    elig_data = elig_resp.json()
    assert elig_data["eligible"] is True
    assert elig_data["refundable_amount_minor"] == 4999

    idem_key = f"test-refund-{uuid.uuid4()}"
    refund_resp = await client.post(
        f"/orders/{ORDER_ELIGIBLE_RETURN_ID}/manual-refund",
        headers=headers,
        json={"idempotency_key": idem_key, "reason": "Wrong size"},
    )
    assert refund_resp.status_code == 200
    refund_data = refund_resp.json()
    assert refund_data["status"] == "succeeded"
    assert refund_data["amount_minor"] == 4999
    assert refund_data["idempotency_key"] == idem_key

    # Idempotent replay with same key returns same RefundOperation
    replay_resp = await client.post(
        f"/orders/{ORDER_ELIGIBLE_RETURN_ID}/manual-refund",
        headers=headers,
        json={"idempotency_key": idem_key, "reason": "Wrong size"},
    )
    assert replay_resp.status_code == 200
    assert replay_resp.json()["id"] == refund_data["id"]

    # After full refund, order is no longer eligible
    post_elig = await client.get(
        f"/orders/{ORDER_ELIGIBLE_RETURN_ID}/refund-eligibility",
        headers=headers,
    )
    assert post_elig.status_code == 200
    assert post_elig.json()["eligible"] is False
    assert post_elig.json()["refundable_amount_minor"] == 0


async def test_unreturned_order_is_ineligible(client: httpx.AsyncClient) -> None:
    """ORD-1002 has no return record and cannot be refunded."""
    headers = {"X-Customer-Subject": str(ALICE_ID)}

    elig_resp = await client.get(
        f"/orders/{ORDER_UNRETURNED_ID}/refund-eligibility",
        headers=headers,
    )
    assert elig_resp.status_code == 200
    assert elig_resp.json()["eligible"] is False

    refund_resp = await client.post(
        f"/orders/{ORDER_UNRETURNED_ID}/manual-refund",
        headers=headers,
        json={"idempotency_key": f"unreturned-{uuid.uuid4()}"},
    )
    assert refund_resp.status_code == 409


async def test_already_refunded_order_is_ineligible(
    client: httpx.AsyncClient,
) -> None:
    """ORD-1003 is already fully refunded and has 0 refundable balance."""
    headers = {"X-Customer-Subject": str(ALICE_ID)}

    elig_resp = await client.get(
        f"/orders/{ORDER_ALREADY_REFUNDED_ID}/refund-eligibility",
        headers=headers,
    )
    assert elig_resp.status_code == 200
    elig_data = elig_resp.json()
    assert elig_data["eligible"] is False
    assert elig_data["refunded_amount_minor"] == 7500
    assert elig_data["refundable_amount_minor"] == 0

    refund_resp = await client.post(
        f"/orders/{ORDER_ALREADY_REFUNDED_ID}/manual-refund",
        headers=headers,
        json={"idempotency_key": f"already-refunded-{uuid.uuid4()}"},
    )
    assert refund_resp.status_code == 409


async def test_cross_customer_access_forbidden(
    client: httpx.AsyncClient,
) -> None:
    """Alice cannot view, check eligibility, open a ticket, or refund Bob's order."""
    alice_headers = {"X-Customer-Subject": str(ALICE_ID)}
    bob_headers = {"X-Customer-Subject": str(BOB_ID)}

    view_resp = await client.get(f"/orders/{ORDER_BOB_ID}", headers=alice_headers)
    assert view_resp.status_code == 403

    elig_resp = await client.get(
        f"/orders/{ORDER_BOB_ID}/refund-eligibility", headers=alice_headers
    )
    assert elig_resp.status_code == 403

    refund_resp = await client.post(
        f"/orders/{ORDER_BOB_ID}/manual-refund",
        headers=alice_headers,
        json={"idempotency_key": f"cross-customer-{uuid.uuid4()}"},
    )
    assert refund_resp.status_code == 403

    ticket_resp = await client.post(
        "/tickets",
        headers=alice_headers,
        json={
            "order_id": str(ORDER_BOB_ID),
            "subject": "Cross-customer attempt",
            "description": "Should fail",
        },
    )
    assert ticket_resp.status_code == 403

    # Bob can view his own order
    bob_view = await client.get(f"/orders/{ORDER_BOB_ID}", headers=bob_headers)
    assert bob_view.status_code == 200
    assert bob_view.json()["order_number"] == "ORD-2001"


async def test_create_ticket_and_mock_shipping(
    client: httpx.AsyncClient,
    clean_eligible_order: None,
) -> None:
    """Alice can create a support ticket and mock_services shipping endpoint responds."""
    headers = {"X-Customer-Subject": str(ALICE_ID)}
    ticket_resp = await client.post(
        "/tickets",
        headers=headers,
        json={
            "order_id": str(ORDER_ELIGIBLE_RETURN_ID),
            "subject": "Return refund inquiry",
            "description": "My return was received, requesting refund.",
        },
    )
    assert ticket_resp.status_code == 201
    data = ticket_resp.json()
    assert data["customer_id"] == str(ALICE_ID)
    assert data["order_id"] == str(ORDER_ELIGIBLE_RETURN_ID)
    assert data["status"] == "open"

    mock_transport = httpx.ASGITransport(app=mock_app)
    async with httpx.AsyncClient(
        transport=mock_transport, base_url="http://mock-services"
    ) as mock_client:
        ship_resp = await mock_client.get(f"/shipping/{ORDER_ELIGIBLE_RETURN_ID}")
        assert ship_resp.status_code == 200
        assert ship_resp.json()["status"] == "delivered"
