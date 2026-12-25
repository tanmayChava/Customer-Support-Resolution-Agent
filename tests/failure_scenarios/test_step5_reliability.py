import asyncio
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
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel
from sqlalchemy import delete, func, select, update

from app.api.routes import get_payment_client
from app.api.runs import (
    get_chat_model,
    get_tool_http_client,
    get_workflow_checkpointer,
)
from app.db.session import async_session_maker, engine
from app.main import app
from app.models import (
    AuditEvent,
    Order,
    RefundOperation,
    Return,
    Ticket,
    WorkflowRun,
)
from app.schemas.workflow import ResolutionAction, ResolutionProposal
from app.services.approvals import (
    create_proposal_and_approval,
    record_reviewer_decision,
)
from app.services.exceptions import ConflictError
from app.services.refunds import execute_approved_refund
from app.services.runner import reconcile_unfinished_operations, wait_for_run_tasks
from app.workflows.graph import build_support_graph
from mock_services.main import app as mock_app, reset_mock_state
from scripts.seed_data import ALICE_ID, seed

ORD_REL_ID = uuid.UUID("aaaaaaaa-0006-0006-0006-000000006600")
RET_REL_ID = uuid.UUID("cccccccc-0006-0006-0006-000000006600")


class ReliabilityChatModel(BaseChatModel):
    """Configurable deterministic chat model for Step 5 reliability tests."""

    order_id: uuid.UUID | None = None
    category: str = "refund_request"
    tool_calls_first: list[dict[str, Any]] = []
    amount_minor: int = 5000
    action: ResolutionAction = ResolutionAction.REQUEST_REFUND_APPROVAL
    clarify_until_reply: bool = False
    _did_tools: bool = False

    model_config = {"arbitrary_types_allowed": True}

    @property
    def _llm_type(self) -> str:
        return "reliability-chat"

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
                generations=[ChatGeneration(message=AIMessage(content=self.category))]
            )
        if "Write a concise" in system_text:
            payload = json.loads(str(messages[-1].content))
            exec_status = payload.get("execution_status")
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content=f"Outcome status: {exec_status or payload.get('final_action')}."
                        )
                    )
                ]
            )

        if self.tool_calls_first and not self._did_tools:
            self._did_tools = True
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(content="", tool_calls=self.tool_calls_first)
                    )
                ]
            )

        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content="Done."))]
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
        async def _propose(messages: list[BaseMessage], config: Any = None) -> Any:
            joined = " ".join(str(m.content) for m in messages)
            if self.clarify_until_reply and "Customer clarification:" not in joined:
                return ResolutionProposal(
                    action=ResolutionAction.ASK_CLARIFICATION,
                    order_id=None,
                    reason="Missing order_id from customer.",
                    missing_information=["order_id"],
                )
            return ResolutionProposal(
                action=self.action,
                order_id=self.order_id,
                amount_minor=(
                    self.amount_minor
                    if self.action == ResolutionAction.REQUEST_REFUND_APPROVAL
                    else None
                ),
                currency=(
                    "USD"
                    if self.action == ResolutionAction.REQUEST_REFUND_APPROVAL
                    else None
                ),
                reason="Verified during investigation.",
                evidence_refs=["get_order", "get_return_status", "get_payment_status"],
            )

        return RunnableLambda(_propose)


class TimeoutCountingPaymentTransport(httpx.AsyncBaseTransport):
    """Wraps mock_app, enforces httpx read timeouts via asyncio.wait_for, and counts POSTs."""

    def __init__(self) -> None:
        self._inner = httpx.ASGITransport(app=mock_app)
        self.post_calls = 0
        self.get_calls = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/payments/refunds":
            self.post_calls += 1
        elif request.method == "GET" and request.url.path.startswith(
            "/payments/refunds/by-key/"
        ):
            self.get_calls += 1

        timeout_ext = request.extensions.get("timeout") or {}
        read_timeout = timeout_ext.get("read")
        if read_timeout is not None:
            try:
                return await asyncio.wait_for(
                    self._inner.handle_async_request(request), timeout=read_timeout
                )
            except asyncio.TimeoutError as exc:
                raise httpx.ReadTimeout(
                    f"Timed out after {read_timeout}s", request=request
                ) from exc
        return await self._inner.handle_async_request(request)


@pytest_asyncio.fixture(scope="session", autouse=True)
async def setup_reliability_db() -> AsyncGenerator[None, None]:
    await seed()
    yield
    await engine.dispose()


@pytest_asyncio.fixture
async def reliability_case() -> AsyncGenerator[dict[str, uuid.UUID], None]:
    reset_mock_state()
    ticket_id = uuid.uuid4()

    async def _cleanup() -> None:
        reset_mock_state()
        async with async_session_maker() as session:
            async with session.begin():
                run_subq = select(WorkflowRun.id).where(
                    WorkflowRun.ticket_id == ticket_id
                )
                await session.execute(
                    delete(AuditEvent).where(AuditEvent.run_id.in_(run_subq))
                )
                await session.execute(
                    delete(RefundOperation).where(
                        RefundOperation.order_id == ORD_REL_ID
                    )
                )
                await session.execute(
                    delete(WorkflowRun).where(WorkflowRun.ticket_id == ticket_id)
                )
                await session.execute(delete(Ticket).where(Ticket.id == ticket_id))
                await session.execute(delete(Return).where(Return.id == RET_REL_ID))
                await session.execute(delete(Order).where(Order.id == ORD_REL_ID))

    await _cleanup()
    async with async_session_maker() as session:
        async with session.begin():
            session.add(
                Order(
                    id=ORD_REL_ID,
                    customer_id=ALICE_ID,
                    order_number="ORD-6600",
                    status="returned",
                    currency="USD",
                    paid_amount_minor=5000,
                )
            )
            await session.flush()
            session.add(
                Return(
                    id=RET_REL_ID,
                    order_id=ORD_REL_ID,
                    customer_id=ALICE_ID,
                    status="received",
                    reason="Defective",
                    inspection_passed=True,
                    received_at=datetime.now(UTC) - timedelta(days=1),
                )
            )
            session.add(
                Ticket(
                    id=ticket_id,
                    customer_id=ALICE_ID,
                    order_id=ORD_REL_ID,
                    subject="Reliability failure scenario test",
                    description="Testing ORD-6600.",
                    status="open",
                )
            )

    try:
        yield {"ticket_id": ticket_id, "order_id": ORD_REL_ID}
    finally:
        await _cleanup()


async def test_1_timeout_after_accept_and_restart_reconciliation(
    reliability_case: dict[str, uuid.UUID],
) -> None:
    """timeout_after_accept -> pending_reconciliation -> restart reconciler -> succeeded with 1 refund."""
    ticket_id = reliability_case["ticket_id"]
    run_id = uuid.uuid4()
    payment_transport = TimeoutCountingPaymentTransport()

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=mock_app), base_url="http://mock-services"
    ) as admin:
        await admin.post(
            "/admin/faults",
            json={"mode": "timeout_after_accept", "sleep_seconds": 0.4},
        )

    async with async_session_maker() as session:
        await session.execute(
            update(Ticket)
            .where(Ticket.id == ticket_id)
            .values(status="awaiting_approval")
        )
        session.add(
            WorkflowRun(
                id=run_id,
                ticket_id=ticket_id,
                customer_id=ALICE_ID,
                thread_id=f"rel-timeout-{run_id}",
                status="awaiting_approval",
                category="refund_request",
                final_action="request_refund_approval",
            )
        )
        await session.commit()
        proposal, approval = await create_proposal_and_approval(
            session,
            run_id=run_id,
            payload={
                "action": "request_refund_approval",
                "order_id": str(ORD_REL_ID),
                "customer_id": str(ALICE_ID),
                "ticket_id": str(ticket_id),
                "amount_minor": 5000,
                "currency": "USD",
                "reason": "Defective item",
            },
        )
        await record_reviewer_decision(
            session, approval.id, "reviewer@support.local", "approved"
        )

        async with httpx.AsyncClient(
            transport=payment_transport, base_url="http://mock-services"
        ) as payment_client:
            op = await execute_approved_refund(
                session,
                proposal_id=proposal.id,
                approval_id=approval.id,
                http_client=payment_client,
                timeout_seconds=0.05,
            )

    assert op.status == "pending_reconciliation"
    assert payment_transport.post_calls == 1

    # Simulate server restart reconciliation
    async with httpx.AsyncClient(
        transport=payment_transport, base_url="http://mock-services"
    ) as payment_client:
        await reconcile_unfinished_operations(
            http_client=payment_client, timeout_seconds=2.0
        )

    assert payment_transport.post_calls == 1  # No duplicate POST!
    assert payment_transport.get_calls == 1

    async with async_session_maker() as session:
        refreshed_op = (
            await session.execute(
                select(RefundOperation).where(RefundOperation.id == op.id)
            )
        ).scalar_one()
        assert refreshed_op.status == "succeeded"
        assert refreshed_op.provider_refund_id is not None

        order_row = (
            await session.execute(select(Order).where(Order.id == ORD_REL_ID))
        ).scalar_one()
        assert order_row.status == "refunded"

        ticket_row = (
            await session.execute(select(Ticket).where(Ticket.id == ticket_id))
        ).scalar_one()
        assert ticket_row.status == "resolved"


async def test_2_concurrency_race_prevents_over_refunding(
    reliability_case: dict[str, uuid.UUID],
) -> None:
    """Two concurrent execute_approved_refund calls on same order serialize via FOR UPDATE."""
    ticket_id = reliability_case["ticket_id"]
    run1_id, run2_id = uuid.uuid4(), uuid.uuid4()
    payment_transport = TimeoutCountingPaymentTransport()

    async with async_session_maker() as session:
        session.add_all(
            [
                WorkflowRun(
                    id=run1_id,
                    ticket_id=ticket_id,
                    customer_id=ALICE_ID,
                    thread_id=f"race-1-{run1_id}",
                    status="awaiting_approval",
                ),
                WorkflowRun(
                    id=run2_id,
                    ticket_id=ticket_id,
                    customer_id=ALICE_ID,
                    thread_id=f"race-2-{run2_id}",
                    status="awaiting_approval",
                ),
            ]
        )
        await session.commit()

        p1, a1 = await create_proposal_and_approval(
            session,
            run_id=run1_id,
            payload={
                "action": "request_refund_approval",
                "order_id": str(ORD_REL_ID),
                "customer_id": str(ALICE_ID),
                "ticket_id": str(ticket_id),
                "amount_minor": 5000,
                "currency": "USD",
            },
        )
        p2, a2 = await create_proposal_and_approval(
            session,
            run_id=run2_id,
            payload={
                "action": "request_refund_approval",
                "order_id": str(ORD_REL_ID),
                "customer_id": str(ALICE_ID),
                "ticket_id": str(ticket_id),
                "amount_minor": 5000,
                "currency": "USD",
            },
        )
        await record_reviewer_decision(session, a1.id, "reviewer@support.local", "approved")
        await record_reviewer_decision(session, a2.id, "reviewer@support.local", "approved")

    async def _run_one(proposal_id: uuid.UUID, approval_id: uuid.UUID) -> Any:
        async with async_session_maker() as s:
            async with httpx.AsyncClient(
                transport=payment_transport, base_url="http://mock-services"
            ) as c:
                return await execute_approved_refund(
                    s,
                    proposal_id=proposal_id,
                    approval_id=approval_id,
                    http_client=c,
                    timeout_seconds=2.0,
                )

    results = await asyncio.gather(
        _run_one(p1.id, a1.id),
        _run_one(p2.id, a2.id),
        return_exceptions=True,
    )

    successes = [r for r in results if isinstance(r, RefundOperation)]
    conflicts = [r for r in results if isinstance(r, ConflictError)]
    assert len(successes) == 1
    assert len(conflicts) == 1
    assert successes[0].status == "succeeded"
    assert payment_transport.post_calls == 1

    async with async_session_maker() as session:
        total_refunded = (
            await session.execute(
                select(func.coalesce(func.sum(RefundOperation.amount_minor), 0)).where(
                    RefundOperation.order_id == ORD_REL_ID,
                    RefundOperation.status != "failed",
                )
            )
        ).scalar_one()
        assert total_refunded == 5000


async def test_3_idempotency_payload_tamper_returns_409() -> None:
    """Sending same idempotency_key with a different amount_minor returns 409 Conflict."""
    reset_mock_state()
    key = f"tamper-{uuid.uuid4()}"
    order_id = str(uuid.uuid4())
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=mock_app), base_url="http://mock-services"
    ) as client:
        ok = await client.post(
            "/payments/refunds",
            json={
                "order_id": order_id,
                "amount_minor": 5000,
                "currency": "USD",
                "idempotency_key": key,
            },
        )
        assert ok.status_code == 200

        tampered = await client.post(
            "/payments/refunds",
            json={
                "order_id": order_id,
                "amount_minor": 9999,
                "currency": "USD",
                "idempotency_key": key,
            },
        )
        assert tampered.status_code == 409


async def test_4_refund_succeeds_ticket_update_fails_once_retries_only_ticket(
    reliability_case: dict[str, uuid.UUID],
) -> None:
    """Forcing update_ticket to fail once retries only update_ticket; payment POST stays 1."""
    ticket_id = reliability_case["ticket_id"]
    payment_transport = TimeoutCountingPaymentTransport()
    update_attempts = 0

    async def _fail_once_hook(*, ticket_id: uuid.UUID, status: str) -> None:
        nonlocal update_attempts
        update_attempts += 1
        if update_attempts == 1:
            raise RuntimeError("Simulated transient ticket DB error")

    checkpointer = MemorySaver()
    graph = build_support_graph(
        ReliabilityChatModel(
            order_id=ORD_REL_ID,
            tool_calls_first=[
                {
                    "id": "c1",
                    "name": "get_order",
                    "args": {"order_id": str(ORD_REL_ID)},
                },
                {
                    "id": "c2",
                    "name": "get_return_status",
                    "args": {"order_id": str(ORD_REL_ID)},
                },
                {
                    "id": "c3",
                    "name": "get_payment_status",
                    "args": {"order_id": str(ORD_REL_ID)},
                },
            ],
        ),
        checkpointer=checkpointer,
    )

    run_id = uuid.uuid4()
    thread_id = f"split-retry-{run_id}"
    async with async_session_maker() as session:
        await session.execute(
            update(Ticket)
            .where(Ticket.id == ticket_id)
            .values(status="awaiting_approval")
        )
        session.add(
            WorkflowRun(
                id=run_id,
                ticket_id=ticket_id,
                customer_id=ALICE_ID,
                thread_id=thread_id,
                status="running",
            )
        )
        await session.commit()

        paused = await graph.ainvoke(
            {
                "run_id": str(run_id),
                "ticket_id": str(ticket_id),
                "ticket_subject": "Refund test",
                "ticket_description": "Please refund ORD-6600.",
                "order_id": str(ORD_REL_ID),
                "category": None,
                "messages": [],
                "investigation_steps": 0,
                "verified_facts": {},
                "policy_citations": [],
                "proposal": None,
                "validation_outcome": None,
                "final_action": None,
                "proposal_id": None,
                "approval_id": None,
                "approval_decision": None,
                "clarification_rounds": 0,
                "clarification_message": None,
                "execution_status": None,
                "execution_error": None,
                "refund_operation_id": None,
                "pending_ticket_status": None,
                "pending_run_status": None,
                "pending_final_action": None,
                "customer_reply": None,
            },
            config={
                "configurable": {
                    "thread_id": thread_id,
                    "db": session,
                    "authenticated_customer_id": ALICE_ID,
                }
            },
        )
        approval_id = uuid.UUID(paused["approval_id"])
        await record_reviewer_decision(
            session, approval_id, "reviewer@support.local", "approved"
        )

        from langgraph.types import Command

        async with httpx.AsyncClient(
            transport=payment_transport, base_url="http://mock-services"
        ) as payment_client:
            resumed = await graph.ainvoke(
                Command(
                    resume={"approval_id": str(approval_id), "decision": "approved"}
                ),
                config={
                    "configurable": {
                        "thread_id": thread_id,
                        "db": session,
                        "authenticated_customer_id": ALICE_ID,
                        "payment_client": payment_client,
                        "ticket_update_hook": _fail_once_hook,
                    }
                },
            )

        assert resumed["execution_status"] == "succeeded"
        assert update_attempts == 2
        assert payment_transport.post_calls == 1

        ticket_row = (
            await session.execute(select(Ticket).where(Ticket.id == ticket_id))
        ).scalar_one()
        assert ticket_row.status == "resolved"

        event_types = list(
            (
                await session.execute(
                    select(AuditEvent.event_type).where(AuditEvent.run_id == run_id)
                )
            )
            .scalars()
            .all()
        )
        for required_event in (
            "ticket_classified",
            "proposal_created",
            "approval_decided",
            "refund_reserved",
            "refund_succeeded",
            "provider_response",
            "ticket_updated",
        ):
            assert required_event in event_types


async def test_5_transient_shipping_503_twice_then_200_succeeds(
    reliability_case: dict[str, uuid.UUID],
) -> None:
    """Shipping API returning 503 twice then 200 succeeds via bounded exponential backoff."""
    ticket_id = reliability_case["ticket_id"]
    shipping_attempts = 0

    def _flaky_shipping(request: httpx.Request) -> httpx.Response:
        nonlocal shipping_attempts
        shipping_attempts += 1
        if shipping_attempts <= 2:
            return httpx.Response(503, json={"detail": "Temporary outage"})
        return httpx.Response(
            200,
            json={
                "order_id": str(ORD_REL_ID),
                "carrier": "MockExpress",
                "tracking_number": "TRK-RETRY-OK",
                "status": "delivered",
            },
        )

    flaky_client = httpx.AsyncClient(
        transport=httpx.MockTransport(_flaky_shipping),
        base_url="http://mock-services",
    )
    checkpointer = MemorySaver()
    model = ReliabilityChatModel(
        order_id=ORD_REL_ID,
        category="order_status",
        action=ResolutionAction.ANSWER_ONLY,
        tool_calls_first=[
            {
                "id": "ship_1",
                "name": "get_shipping_status",
                "args": {"order_id": str(ORD_REL_ID)},
            }
        ],
    )

    async def _override_chat() -> BaseChatModel:
        return model

    async def _override_shipping() -> AsyncGenerator[httpx.AsyncClient | None, None]:
        yield flaky_client

    def _override_checkpointer() -> MemorySaver:
        return checkpointer

    app.dependency_overrides[get_chat_model] = _override_chat
    app.dependency_overrides[get_tool_http_client] = _override_shipping
    app.dependency_overrides[get_workflow_checkpointer] = _override_checkpointer
    try:
        async with flaky_client:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://testserver"
            ) as client:
                accepted = await client.post(
                    f"/tickets/{ticket_id}/runs",
                    headers={"X-Customer-Subject": str(ALICE_ID)},
                )
                assert accepted.status_code == 202
                run_id = accepted.json()["run_id"]
                await wait_for_run_tasks()

                run_resp = await client.get(
                    f"/runs/{run_id}",
                    headers={"X-Customer-Subject": str(ALICE_ID)},
                )
                assert run_resp.status_code == 200
                body = run_resp.json()
                assert body["status"] == "completed"
                assert body["verified_facts"]["get_shipping_status"]["success"] is True
                assert (
                    body["verified_facts"]["get_shipping_status"]["data"]["tracking_number"]
                    == "TRK-RETRY-OK"
                )
                assert shipping_attempts == 3

                events_resp = await client.get(
                    f"/runs/{run_id}/events",
                    headers={"X-Customer-Subject": str(ALICE_ID)},
                )
                assert events_resp.status_code == 200
                event_types = [e["event_type"] for e in events_resp.json()]
                assert "ticket_classified" in event_types
                assert "tool_retried" in event_types
    finally:
        app.dependency_overrides.clear()


async def test_clarification_pause_and_resume_via_messages_endpoint(
    reliability_case: dict[str, uuid.UUID],
) -> None:
    """POST /runs/{run_id}/messages resumes a clarification-paused workflow run."""
    ticket_id = reliability_case["ticket_id"]
    checkpointer = MemorySaver()
    model = ReliabilityChatModel(
        order_id=ORD_REL_ID,
        category="order_status",
        action=ResolutionAction.ANSWER_ONLY,
        clarify_until_reply=True,
    )

    async def _override_chat() -> BaseChatModel:
        return model

    def _override_checkpointer() -> MemorySaver:
        return checkpointer

    app.dependency_overrides[get_chat_model] = _override_chat
    app.dependency_overrides[get_workflow_checkpointer] = _override_checkpointer
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            accepted = await client.post(
                f"/tickets/{ticket_id}/runs",
                headers={"X-Customer-Subject": str(ALICE_ID)},
            )
            assert accepted.status_code == 202
            run_id = accepted.json()["run_id"]
            await wait_for_run_tasks()

            paused = await client.get(
                f"/runs/{run_id}",
                headers={"X-Customer-Subject": str(ALICE_ID)},
            )
            assert paused.status_code == 200
            assert paused.json()["status"] == "needs_clarification"

            resumed = await client.post(
                f"/runs/{run_id}/messages",
                headers={"X-Customer-Subject": str(ALICE_ID)},
                json={
                    "message": f"My order ID is {ORD_REL_ID}.",
                    "order_id": str(ORD_REL_ID),
                },
            )
            assert resumed.status_code == 202
            await wait_for_run_tasks()

            done = await client.get(
                f"/runs/{run_id}",
                headers={"X-Customer-Subject": str(ALICE_ID)},
            )
            assert done.status_code == 200
            assert done.json()["status"] == "completed"
    finally:
        app.dependency_overrides.clear()
