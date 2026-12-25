import json
import uuid
from collections.abc import AsyncGenerator, Callable, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest_asyncio
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from langgraph.types import Command
from pydantic import BaseModel
from sqlalchemy import delete, func, select, update

from app.api.routes import get_payment_client
from app.api.runs import get_chat_model, get_tool_http_client
from app.db.session import async_session_maker, engine
from app.main import app
from app.models import (
    ActionProposal,
    Approval,
    Order,
    RefundOperation,
    Return,
    Ticket,
    WorkflowRun,
)
from app.schemas.workflow import ResolutionAction, ResolutionProposal
from app.services.approvals import record_reviewer_decision
from app.services.runner import wait_for_run_tasks
from app.workflows.graph import build_support_graph
from mock_services.main import app as mock_app
from scripts.seed_data import ALICE_ID, BOB_ID, seed

ORD_APPROVAL_ID = uuid.UUID("aaaaaaaa-0004-0004-0004-000000249900")
RET_APPROVAL_ID = uuid.UUID("cccccccc-0004-0004-0004-000000249900")


class ScriptedRefundChatModel(BaseChatModel):
    """Deterministic chat model that drives refund investigation and final replies."""

    order_id: uuid.UUID
    amount_minor: int = 249900
    currency: str = "USD"
    _did_tools: bool = False

    model_config = {"arbitrary_types_allowed": True}

    @property
    def _llm_type(self) -> str:
        return "scripted-refund-chat"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        raise NotImplementedError("Use async invocation")

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        system_text = str(messages[0].content) if messages else ""
        if "Classify the customer support ticket" in system_text:
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content="refund_request"))]
            )
        if "Write a concise" in system_text:
            payload = json.loads(str(messages[-1].content))
            exec_status = payload.get("execution_status")
            if exec_status == "executed":
                outcome = payload["verified_facts"]["execution_outcome"]
                text = (
                    f"Your approved refund has been executed "
                    f"(operation {outcome['refund_operation_id']})."
                )
            elif exec_status == "rejected":
                text = "Your refund request was rejected after human review."
            elif exec_status in ("expired", "failed"):
                text = "Your refund approval could not be executed and has been escalated."
            else:
                text = "Your refund request is awaiting approval."
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content=text))]
            )

        if not self._did_tools:
            self._did_tools = True
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "id": "call_1",
                                    "name": "get_order",
                                    "args": {"order_id": str(self.order_id)},
                                },
                                {
                                    "id": "call_2",
                                    "name": "get_return_status",
                                    "args": {"order_id": str(self.order_id)},
                                },
                                {
                                    "id": "call_3",
                                    "name": "get_payment_status",
                                    "args": {"order_id": str(self.order_id)},
                                },
                            ],
                        )
                    )
                ]
            )

        return ChatResult(
            generations=[
                ChatGeneration(message=AIMessage(content="Investigation complete."))
            ]
        )

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | Any],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[Any, BaseMessage]:
        return self

    def with_structured_output(
        self,
        schema: dict[str, Any] | type[BaseModel],
        **kwargs: Any,
    ) -> Runnable[Any, Any]:
        async def _propose(_messages: list[BaseMessage], config: Any = None) -> Any:
            return ResolutionProposal(
                action=ResolutionAction.REQUEST_REFUND_APPROVAL,
                order_id=self.order_id,
                amount_minor=self.amount_minor,
                currency=self.currency,
                reason="Return received and passed warehouse inspection.",
                evidence_refs=["get_order", "get_return_status", "get_payment_status"],
                missing_information=[],
            )

        return RunnableLambda(_propose)


class CountingPaymentTransport(httpx.AsyncBaseTransport):
    """Wraps the in-process mock payment ASGI transport and counts POST /payments/refunds."""

    def __init__(self) -> None:
        self._inner = httpx.ASGITransport(app=mock_app)
        self.refund_calls = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/payments/refunds":
            self.refund_calls += 1
        return await self._inner.handle_async_request(request)


@pytest_asyncio.fixture(scope="session", autouse=True)
async def setup_step4_approvals_db() -> AsyncGenerator[None, None]:
    """Ensure base seed data is present and dispose engine after session."""
    await seed()
    yield
    await engine.dispose()


@pytest_asyncio.fixture
async def approval_case() -> AsyncGenerator[dict[str, uuid.UUID], None]:
    """Create an isolated eligible order, return, and ticket for each approval test."""
    ticket_id = uuid.uuid4()

    async def _cleanup() -> None:
        async with async_session_maker() as session:
            async with session.begin():
                await session.execute(
                    delete(RefundOperation).where(
                        RefundOperation.order_id == ORD_APPROVAL_ID
                    )
                )
                await session.execute(
                    delete(WorkflowRun).where(WorkflowRun.ticket_id == ticket_id)
                )
                await session.execute(delete(Ticket).where(Ticket.id == ticket_id))
                await session.execute(
                    delete(Return).where(Return.id == RET_APPROVAL_ID)
                )
                await session.execute(
                    delete(Order).where(Order.id == ORD_APPROVAL_ID)
                )

    await _cleanup()
    async with async_session_maker() as session:
        async with session.begin():
            session.add(
                Order(
                    id=ORD_APPROVAL_ID,
                    customer_id=ALICE_ID,
                    order_number="ORD-4499",
                    status="returned",
                    currency="USD",
                    paid_amount_minor=249900,
                )
            )
            await session.flush()
            session.add(
                Return(
                    id=RET_APPROVAL_ID,
                    order_id=ORD_APPROVAL_ID,
                    customer_id=ALICE_ID,
                    status="received",
                    reason="Defective item",
                    inspection_passed=True,
                    received_at=datetime.now(UTC) - timedelta(days=1),
                )
            )
            session.add(
                Ticket(
                    id=ticket_id,
                    customer_id=ALICE_ID,
                    order_id=ORD_APPROVAL_ID,
                    subject="Refund for returned ORD-4499",
                    description="Return delivered and inspected, please issue refund.",
                    status="open",
                )
            )

    try:
        yield {"ticket_id": ticket_id, "order_id": ORD_APPROVAL_ID}
    finally:
        await _cleanup()


def _configure_overrides(
    chat_model: BaseChatModel,
    payment_counter: CountingPaymentTransport,
) -> httpx.AsyncClient:
    shipping_transport = httpx.ASGITransport(app=mock_app)
    shipping_client = httpx.AsyncClient(
        transport=shipping_transport, base_url="http://mock-services"
    )
    payment_client = httpx.AsyncClient(
        transport=payment_counter, base_url="http://mock-services"
    )

    async def _override_chat() -> BaseChatModel:
        return chat_model

    async def _override_shipping() -> AsyncGenerator[httpx.AsyncClient | None, None]:
        yield shipping_client

    async def _override_payment() -> AsyncGenerator[httpx.AsyncClient | None, None]:
        yield payment_client

    app.dependency_overrides[get_chat_model] = _override_chat
    app.dependency_overrides[get_tool_http_client] = _override_shipping
    app.dependency_overrides[get_payment_client] = _override_payment
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    )


async def _start_and_wait(
    client: httpx.AsyncClient,
    ticket_id: uuid.UUID,
    headers: dict[str, str],
) -> httpx.Response:
    accepted = await client.post(f"/tickets/{ticket_id}/runs", headers=headers)
    assert accepted.status_code == 202
    run_id = accepted.json()["run_id"]
    await wait_for_run_tasks()
    return await client.get(f"/runs/{run_id}", headers=headers)


async def test_happy_path_pause_restart_approve_executes_once(
    approval_case: dict[str, uuid.UUID],
) -> None:
    """Pause at awaiting_approval -> simulate full server restart -> approve -> execute once."""
    ticket_id = approval_case["ticket_id"]
    payment_counter = CountingPaymentTransport()

    # Phase 1: Initial server lifecycle pauses durably in PostgreSQL
    async with app.router.lifespan_context(app):
        client = _configure_overrides(
            ScriptedRefundChatModel(order_id=ORD_APPROVAL_ID), payment_counter
        )
        try:
            async with client:
                run_resp = await _start_and_wait(
                    client,
                    ticket_id,
                    {"X-Customer-Subject": str(ALICE_ID)},
                )
                assert run_resp.status_code == 200
                run_body = run_resp.json()
                assert run_body["status"] == "awaiting_approval"
                assert run_body["requires_human_approval"] is True
                assert run_body["approval_id"] is not None
                assert run_body["proposal_id"] is not None
                assert run_body["refund_operation_id"] is None

                run_id = uuid.UUID(run_body["run_id"])
                proposal_id = uuid.UUID(run_body["proposal_id"])
                approval_id = uuid.UUID(run_body["approval_id"])

                # Customer can read their own run; Bob gets 403
                get_alice = await client.get(
                    f"/runs/{run_id}",
                    headers={"X-Customer-Subject": str(ALICE_ID)},
                )
                assert get_alice.status_code == 200
                assert get_alice.json()["status"] == "awaiting_approval"

                get_bob = await client.get(
                    f"/runs/{run_id}",
                    headers={"X-Customer-Subject": str(BOB_ID)},
                )
                assert get_bob.status_code == 403

                # Reviewer sees the pending item in GET /approvals
                queue_resp = await client.get(
                    "/approvals",
                    headers={"X-Reviewer-Subject": "reviewer@support.local"},
                )
                assert queue_resp.status_code == 200
                items = [
                    i for i in queue_resp.json() if i["approval_id"] == str(approval_id)
                ]
                assert len(items) == 1
                assert items[0]["order_number"] == "ORD-4499"
                assert items[0]["amount_minor"] == 249900
                assert items[0]["expires_at"] is not None
        finally:
            app.dependency_overrides.clear()

    # Check DB state while paused and ensure no payment call occurred
    assert payment_counter.refund_calls == 0
    async with async_session_maker() as session:
        ticket_paused = (
            await session.execute(select(Ticket).where(Ticket.id == ticket_id))
        ).scalar_one()
        assert ticket_paused.status == "awaiting_approval"

    # Phase 2: Simulated server restart with brand-new pool + checkpointer + compiled graph
    async with app.router.lifespan_context(app):
        client = _configure_overrides(
            ScriptedRefundChatModel(order_id=ORD_APPROVAL_ID), payment_counter
        )
        try:
            async with client:
                decision_resp = await client.post(
                    f"/approvals/{approval_id}/decision",
                    headers={"X-Reviewer-Subject": "reviewer@support.local"},
                    json={"decision": "approved", "reason": "Verified warehouse intake"},
                )
                assert decision_resp.status_code == 200
                dec_body = decision_resp.json()
                assert dec_body["decision"] == "approved"
                assert dec_body["proposal_status"] == "executed"
                assert dec_body["run_status"] == "completed"
                assert dec_body["ticket_status"] == "resolved"
                assert dec_body["refund_operation_id"] is not None

                # GET /runs/{run_id} reflects completed outcome and refund_operation_id
                run_after = await client.get(
                    f"/runs/{run_id}",
                    headers={"X-Customer-Subject": str(ALICE_ID)},
                )
                assert run_after.status_code == 200
                assert run_after.json()["status"] == "completed"
                assert run_after.json()["refund_operation_id"] == dec_body["refund_operation_id"]
        finally:
            app.dependency_overrides.clear()

    assert payment_counter.refund_calls == 1
    async with async_session_maker() as session:
        ops = (
            await session.execute(
                select(RefundOperation).where(RefundOperation.proposal_id == proposal_id)
            )
        ).scalars().all()
        assert len(ops) == 1
        assert ops[0].amount_minor == 249900
        assert ops[0].status == "succeeded"


async def test_rejection_path_makes_no_payment_and_closes_ticket(
    approval_case: dict[str, uuid.UUID],
) -> None:
    """Reviewer rejection skips payment execution and updates proposal/ticket status."""
    ticket_id = approval_case["ticket_id"]
    payment_counter = CountingPaymentTransport()

    async with app.router.lifespan_context(app):
        client = _configure_overrides(
            ScriptedRefundChatModel(order_id=ORD_APPROVAL_ID), payment_counter
        )
        try:
            async with client:
                run_resp = await _start_and_wait(
                    client,
                    ticket_id,
                    {"X-Customer-Subject": str(ALICE_ID)},
                )
                assert run_resp.status_code == 200
                approval_id = uuid.UUID(run_resp.json()["approval_id"])

                dec_resp = await client.post(
                    f"/approvals/{approval_id}/decision",
                    headers={"X-Reviewer-Subject": "reviewer@support.local"},
                    json={"decision": "rejected", "reason": "Insufficient photo evidence"},
                )
                assert dec_resp.status_code == 200
                body = dec_resp.json()
                assert body["decision"] == "rejected"
                assert body["proposal_status"] == "rejected"
                assert body["run_status"] == "completed"
                assert body["ticket_status"] == "closed"
                assert body["refund_operation_id"] is None
                assert "rejected" in (body["customer_message"] or "").lower()
        finally:
            app.dependency_overrides.clear()

    assert payment_counter.refund_calls == 0
    async with async_session_maker() as session:
        refund_count = (
            await session.execute(
                select(func.count())
                .select_from(RefundOperation)
                .where(RefundOperation.order_id == ORD_APPROVAL_ID)
            )
        ).scalar_one()
        assert refund_count == 0


async def test_expired_approval_blocks_execution_and_marks_proposal_expired(
    approval_case: dict[str, uuid.UUID],
) -> None:
    """Backdating expires_at before graph resume blocks payment and marks proposal expired."""
    ticket_id = approval_case["ticket_id"]
    payment_counter = CountingPaymentTransport()

    async with app.router.lifespan_context(app):
        client = _configure_overrides(
            ScriptedRefundChatModel(order_id=ORD_APPROVAL_ID), payment_counter
        )
        try:
            async with client:
                run_resp = await _start_and_wait(
                    client,
                    ticket_id,
                    {"X-Customer-Subject": str(ALICE_ID)},
                )
                assert run_resp.status_code == 200
                run_body = run_resp.json()
                approval_id = uuid.UUID(run_body["approval_id"])
                proposal_id = uuid.UUID(run_body["proposal_id"])
                thread_id = run_body["thread_id"]
        finally:
            app.dependency_overrides.clear()

        # Approve while valid, then backdate expires_at in DB before resuming
        async with async_session_maker() as session:
            await record_reviewer_decision(
                session, approval_id, "reviewer@support.local", "approved"
            )
            await session.execute(
                update(Approval)
                .where(Approval.id == approval_id)
                .values(expires_at=datetime.now(UTC) - timedelta(minutes=10))
            )
            await session.commit()

        # Resume exact thread_id on a freshly compiled graph against the same checkpointer
        payment_client = httpx.AsyncClient(
            transport=payment_counter, base_url="http://mock-services"
        )
        async with payment_client:
            restarted_graph = build_support_graph(
                ScriptedRefundChatModel(order_id=ORD_APPROVAL_ID),
                checkpointer=app.state.checkpointer,
            )
            async with async_session_maker() as session:
                resumed = await restarted_graph.ainvoke(
                    Command(
                        resume={
                            "approval_id": str(approval_id),
                            "decision": "approved",
                        }
                    ),
                    config={
                        "recursion_limit": 25,
                        "configurable": {
                            "thread_id": thread_id,
                            "db": session,
                            "authenticated_customer_id": ALICE_ID,
                            "payment_client": payment_client,
                        },
                    },
                )
                assert resumed["execution_status"] == "expired"
                assert resumed["refund_operation_id"] is None

    assert payment_counter.refund_calls == 0
    async with async_session_maker() as session:
        proposal = (
            await session.execute(
                select(ActionProposal).where(ActionProposal.id == proposal_id)
            )
        ).scalar_one()
        assert proposal.status == "expired"
        ticket_row = (
            await session.execute(select(Ticket).where(Ticket.id == ticket_id))
        ).scalar_one()
        assert ticket_row.status == "escalated"


async def test_customer_token_rejected_with_403_on_approval_endpoints(
    approval_case: dict[str, uuid.UUID],
) -> None:
    """Customer credentials hitting GET /approvals or POST /approvals/{id}/decision get 403."""
    ticket_id = approval_case["ticket_id"]
    payment_counter = CountingPaymentTransport()

    async with app.router.lifespan_context(app):
        client = _configure_overrides(
            ScriptedRefundChatModel(order_id=ORD_APPROVAL_ID), payment_counter
        )
        try:
            async with client:
                run_resp = await _start_and_wait(
                    client,
                    ticket_id,
                    {"X-Customer-Subject": str(ALICE_ID)},
                )
                assert run_resp.status_code == 200
                approval_id = run_resp.json()["approval_id"]

                # X-Customer-Subject only
                dec_cust = await client.post(
                    f"/approvals/{approval_id}/decision",
                    headers={"X-Customer-Subject": str(ALICE_ID)},
                    json={"decision": "approved"},
                )
                assert dec_cust.status_code == 403

                # Customer UUID spoofed inside X-Reviewer-Subject
                dec_spoof = await client.post(
                    f"/approvals/{approval_id}/decision",
                    headers={
                        "X-Reviewer-Subject": str(ALICE_ID),
                        "X-Reviewer-Role": "refund_reviewer",
                    },
                    json={"decision": "approved"},
                )
                assert dec_spoof.status_code == 403

                # GET /approvals with customer header
                queue_cust = await client.get(
                    "/approvals",
                    headers={"X-Customer-Subject": str(ALICE_ID)},
                )
                assert queue_cust.status_code == 403
        finally:
            app.dependency_overrides.clear()

    assert payment_counter.refund_calls == 0


async def test_stale_already_refunded_order_blocks_payment(
    approval_case: dict[str, uuid.UUID],
) -> None:
    """Order refunded while approval sits in queue fails revalidation and blocks payment."""
    ticket_id = approval_case["ticket_id"]
    payment_counter = CountingPaymentTransport()

    async with app.router.lifespan_context(app):
        client = _configure_overrides(
            ScriptedRefundChatModel(order_id=ORD_APPROVAL_ID), payment_counter
        )
        try:
            async with client:
                run_resp = await _start_and_wait(
                    client,
                    ticket_id,
                    {"X-Customer-Subject": str(ALICE_ID)},
                )
                assert run_resp.status_code == 200
                run_body = run_resp.json()
                approval_id = uuid.UUID(run_body["approval_id"])
                proposal_id = uuid.UUID(run_body["proposal_id"])

                # Simulate out-of-band full refund while awaiting human review
                async with async_session_maker() as session:
                    async with session.begin():
                        session.add(
                            RefundOperation(
                                order_id=ORD_APPROVAL_ID,
                                ticket_id=ticket_id,
                                idempotency_key=f"out-of-band-{uuid.uuid4()}",
                                amount_minor=249900,
                                currency="USD",
                                status="succeeded",
                                reason="Manual out-of-band refund",
                            )
                        )

                dec_resp = await client.post(
                    f"/approvals/{approval_id}/decision",
                    headers={"X-Reviewer-Subject": "reviewer@support.local"},
                    json={"decision": "approved"},
                )
                assert dec_resp.status_code == 200
                body = dec_resp.json()
                assert body["proposal_status"] == "expired"
                assert body["ticket_status"] == "escalated"
                assert body["refund_operation_id"] is None
        finally:
            app.dependency_overrides.clear()

    assert payment_counter.refund_calls == 0
    async with async_session_maker() as session:
        ops = (
            await session.execute(
                select(RefundOperation).where(RefundOperation.proposal_id == proposal_id)
            )
        ).scalars().all()
        assert ops == []
