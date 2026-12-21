import uuid
from collections.abc import AsyncGenerator

import httpx
import pytest
from fastapi import HTTPException
from langchain_groq import ChatGroq
from sqlalchemy import delete

from app.api.runs import get_chat_model, get_tool_http_client
from app.config import Settings, get_settings
from app.db.session import async_session_maker
from app.main import app
from app.models import Ticket, WorkflowRun
from mock_services.main import app as mock_app
from scripts.seed_data import ALICE_ID, ORDER_ELIGIBLE_RETURN_ID


async def test_get_chat_model_requires_groq_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """get_chat_model raises 503 when GROQ_API_KEY is missing and returns ChatGroq when set."""
    monkeypatch.setattr(
        "app.api.runs.get_settings",
        lambda: Settings(GROQ_API_KEY=None),
    )
    with pytest.raises(HTTPException) as exc_info:
        await get_chat_model()
    assert exc_info.value.status_code == 503

    monkeypatch.setattr(
        "app.api.runs.get_settings",
        lambda: Settings(GROQ_API_KEY="gsk-test-placeholder", GROQ_MODEL="openai/gpt-oss-120b"),
    )
    model = await get_chat_model()
    assert isinstance(model, ChatGroq)


@pytest.mark.live_llm
@pytest.mark.skipif(
    not get_settings().GROQ_API_KEY,
    reason="GROQ_API_KEY is not configured in .env",
)
async def test_live_groq_eligible_return_smoke() -> None:
    """Live Groq smoke test for Alice's eligible return (ORD-1001)."""
    ticket_id = uuid.uuid4()
    async with async_session_maker() as session:
        async with session.begin():
            session.add(
                Ticket(
                    id=ticket_id,
                    customer_id=ALICE_ID,
                    order_id=ORDER_ELIGIBLE_RETURN_ID,
                    subject="Refund for returned headphones",
                    description="I returned my headphones last week, where is my refund?",
                    status="open",
                )
            )

    mock_transport = httpx.ASGITransport(app=mock_app)
    async with httpx.AsyncClient(
        transport=mock_transport, base_url="http://mock-services"
    ) as shipping_client:

        async def _override_http() -> AsyncGenerator[httpx.AsyncClient | None, None]:
            yield shipping_client

        app.dependency_overrides[get_tool_http_client] = _override_http
        try:
            async with app.router.lifespan_context(app):
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://testserver"
                ) as client:
                    resp = await client.post(
                        f"/tickets/{ticket_id}/runs",
                        headers={"X-Customer-Subject": str(ALICE_ID)},
                    )
        finally:
            app.dependency_overrides.clear()
            async with async_session_maker() as session:
                async with session.begin():
                    await session.execute(
                        delete(WorkflowRun).where(WorkflowRun.ticket_id == ticket_id)
                    )
                    await session.execute(delete(Ticket).where(Ticket.id == ticket_id))

    assert resp.status_code == 200
    body = resp.json()
    assert body["action"] == "request_refund_approval"
    assert body["requires_human_approval"] is True
    assert body["refund_operation_id"] is None
    assert body["validation"]["verified_amount_minor"] == 4999
    assert "refund has been issued" not in body["customer_message"].lower()
