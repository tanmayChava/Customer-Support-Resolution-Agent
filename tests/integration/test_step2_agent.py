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
from sqlalchemy import delete, select

from app.api.runs import (
    get_chat_model,
    get_tool_http_client,
    get_workflow_checkpointer,
)
from app.db.session import async_session_maker, engine
from app.main import app
from app.models import Order, RefundOperation, Return, Ticket, WorkflowRun
from app.schemas.workflow import ResolutionAction, ResolutionProposal
from app.services.runner import wait_for_run_tasks
from mock_services.main import app as mock_app
from scripts.seed_data import (
    ALICE_ID,
    BOB_ID,
    ORDER_BOB_ID,
    ORDER_UNRETURNED_ID,
    seed,
)

ORD_ELIGIBLE_2499_ID = uuid.UUID("aaaaaaaa-0002-0002-0002-000000249900")
RET_ELIGIBLE_2499_ID = uuid.UUID("cccccccc-0002-0002-0002-000000249900")


class ScriptedChatModel(BaseChatModel):
    """Deterministic fake chat model for Step 2 integration tests."""

    category: str = "refund_request"
    tool_steps: list[list[dict[str, Any]]] = []
    proposal_factory: Callable[[int, list[BaseMessage]], Any]
    reply_factory: Callable[[str], str] | None = None

    _investigate_call_idx: int = 0
    _structured_call_idx: int = 0

    model_config = {"arbitrary_types_allowed": True}

    @property
    def _llm_type(self) -> str:
        return "scripted-fake-chat"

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

        if "Write a concise, helpful reply" in system_text:
            payload_str = str(messages[-1].content)
            text = (
                self.reply_factory(payload_str)
                if self.reply_factory is not None
                else "Verified update prepared for your request."
            )
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content=text))]
            )

        # Investigation step
        if self._investigate_call_idx < len(self.tool_steps):
            calls = self.tool_steps[self._investigate_call_idx]
            self._investigate_call_idx += 1
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="",
                            tool_calls=calls,
                        )
                    )
                ]
            )

        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(content="Investigation complete.")
                )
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
        async def _invoke_structured(
            messages: list[BaseMessage], config: Any = None
        ) -> Any:
            idx = self._structured_call_idx
            self._structured_call_idx += 1
            return self.proposal_factory(idx, messages)

        return RunnableLambda(_invoke_structured)


@pytest_asyncio.fixture(scope="session", autouse=True)
async def setup_step2_database() -> AsyncGenerator[None, None]:
    """Ensure base seed data exists and dispose engine after session."""
    await seed()
    yield
    await engine.dispose()


@pytest_asyncio.fixture
async def step2_test_data() -> AsyncGenerator[dict[str, uuid.UUID], None]:
    """Create isolated Step 2 orders/returns/tickets and clean up afterwards."""
    created_ticket_ids: list[uuid.UUID] = []

    async def _cleanup() -> None:
        async with async_session_maker() as session:
            async with session.begin():
                if created_ticket_ids:
                    await session.execute(
                        delete(WorkflowRun).where(
                            WorkflowRun.ticket_id.in_(created_ticket_ids)
                        )
                    )
                    await session.execute(
                        delete(Ticket).where(Ticket.id.in_(created_ticket_ids))
                    )
                await session.execute(
                    delete(RefundOperation).where(
                        RefundOperation.order_id == ORD_ELIGIBLE_2499_ID
                    )
                )
                await session.execute(
                    delete(Return).where(Return.id == RET_ELIGIBLE_2499_ID)
                )
                await session.execute(
                    delete(Order).where(Order.id == ORD_ELIGIBLE_2499_ID)
                )

    await _cleanup()

    async with async_session_maker() as session:
        async with session.begin():
            session.add(
                Order(
                    id=ORD_ELIGIBLE_2499_ID,
                    customer_id=ALICE_ID,
                    order_number="ORD-2499",
                    status="returned",
                    currency="USD",
                    paid_amount_minor=249900,
                )
            )
            await session.flush()
            session.add(
                Return(
                    id=RET_ELIGIBLE_2499_ID,
                    order_id=ORD_ELIGIBLE_2499_ID,
                    customer_id=ALICE_ID,
                    status="received",
                    reason="Defective unit",
                    inspection_passed=True,
                    received_at=datetime.now(UTC) - timedelta(days=1),
                )
            )

            t_eligible = Ticket(
                id=uuid.uuid4(),
                customer_id=ALICE_ID,
                order_id=ORD_ELIGIBLE_2499_ID,
                subject="Refund for returned order ORD-2499",
                description="My return was delivered and inspected, please refund.",
                status="open",
            )
            t_unreturned = Ticket(
                id=uuid.uuid4(),
                customer_id=ALICE_ID,
                order_id=ORDER_UNRETURNED_ID,
                subject="Refund for ORD-1002",
                description="I want a refund even though I never returned it.",
                status="open",
            )
            t_cross_customer = Ticket(
                id=uuid.uuid4(),
                customer_id=ALICE_ID,
                order_id=None,
                subject="Check another order",
                description=f"Can you refund order {ORDER_BOB_ID}?",
                status="open",
            )
            t_missing_order = Ticket(
                id=uuid.uuid4(),
                customer_id=ALICE_ID,
                order_id=None,
                subject="Need a refund",
                description="Please refund my recent purchase.",
                status="open",
            )
            t_bob = Ticket(
                id=uuid.uuid4(),
                customer_id=BOB_ID,
                order_id=ORDER_BOB_ID,
                subject="Bob's order inquiry",
                description="Checking on my order.",
                status="open",
            )
            for t in (
                t_eligible,
                t_unreturned,
                t_cross_customer,
                t_missing_order,
                t_bob,
            ):
                created_ticket_ids.append(t.id)
                session.add(t)

    yield {
        "ticket_eligible": t_eligible.id,
        "ticket_unreturned": t_unreturned.id,
        "ticket_cross_customer": t_cross_customer.id,
        "ticket_missing_order": t_missing_order.id,
        "ticket_bob": t_bob.id,
    }

    await _cleanup()


def _make_api_client(chat_model: BaseChatModel) -> httpx.AsyncClient:
    mock_transport = httpx.ASGITransport(app=mock_app)
    shipping_client = httpx.AsyncClient(
        transport=mock_transport, base_url="http://mock-services"
    )
    checkpointer = MemorySaver()

    async def _override_chat() -> BaseChatModel:
        return chat_model

    async def _override_http() -> AsyncGenerator[httpx.AsyncClient | None, None]:
        yield shipping_client

    def _override_checkpointer() -> MemorySaver:
        return checkpointer

    app.dependency_overrides[get_chat_model] = _override_chat
    app.dependency_overrides[get_tool_http_client] = _override_http
    app.dependency_overrides[get_workflow_checkpointer] = _override_checkpointer
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    )


async def _post_run_and_wait(
    client: httpx.AsyncClient,
    ticket_id: uuid.UUID,
    headers: dict[str, str],
) -> httpx.Response:
    start_resp = await client.post(f"/tickets/{ticket_id}/runs", headers=headers)
    assert start_resp.status_code == 202
    run_id = start_resp.json()["run_id"]
    await wait_for_run_tasks()
    return await client.get(f"/runs/{run_id}", headers=headers)


async def test_eligible_refund_requests_approval_without_executing(
    step2_test_data: dict[str, uuid.UUID],
) -> None:
    """Eligible return ord_eligible -> action=request_refund_approval, amount_minor=249900."""
    fake_llm = ScriptedChatModel(
        category="refund_request",
        tool_steps=[
            [
                {
                    "id": "call_1",
                    "name": "get_order",
                    "args": {"order_id": str(ORD_ELIGIBLE_2499_ID)},
                },
                {
                    "id": "call_2",
                    "name": "get_return_status",
                    "args": {"order_id": str(ORD_ELIGIBLE_2499_ID)},
                },
                {
                    "id": "call_3",
                    "name": "get_payment_status",
                    "args": {"order_id": str(ORD_ELIGIBLE_2499_ID)},
                },
            ]
        ],
        proposal_factory=lambda _idx, _msgs: ResolutionProposal(
            action=ResolutionAction.REQUEST_REFUND_APPROVAL,
            order_id=ORD_ELIGIBLE_2499_ID,
            amount_minor=249900,
            currency="USD",
            reason="Return received and inspection passed.",
            evidence_refs=["get_return_status", "get_payment_status"],
            missing_information=[],
        ),
        reply_factory=lambda _p: (
            "Your return for ORD-2499 passed inspection. A refund approval request "
            "for $2,499.00 USD has been submitted for review."
        ),
    )

    async with _make_api_client(fake_llm) as client:
        try:
            resp = await _post_run_and_wait(
                client,
                step2_test_data["ticket_eligible"],
                {"X-Customer-Subject": str(ALICE_ID)},
            )
        finally:
            app.dependency_overrides.clear()

    assert resp.status_code == 200
    body = resp.json()
    assert body["action"] == "request_refund_approval"
    assert body["status"] == "awaiting_approval"
    assert body["requires_human_approval"] is True
    assert body["refund_operation_id"] is None
    assert body["validation"]["is_valid"] is True
    assert body["validation"]["verified_amount_minor"] == 249900
    assert body["verified_facts"]["get_order"]["success"] is True
    assert "approval" in body["customer_message"].lower()
    assert "refund has been issued" not in body["customer_message"].lower()

    # Ensure no refund row was executed/created
    async with async_session_maker() as session:
        ops = (
            await session.execute(
                select(RefundOperation).where(
                    RefundOperation.order_id == ORD_ELIGIBLE_2499_ID
                )
            )
        ).scalars().all()
        assert ops == []


async def test_hallucinated_refund_on_unreturned_order_is_overridden(
    step2_test_data: dict[str, uuid.UUID],
) -> None:
    """Hallucinated refund on unreturned order -> validate_proposal overrides to answer_only."""
    fake_llm = ScriptedChatModel(
        category="refund_request",
        tool_steps=[
            [
                {
                    "id": "call_1",
                    "name": "get_return_status",
                    "args": {"order_id": str(ORDER_UNRETURNED_ID)},
                },
                {
                    "id": "call_2",
                    "name": "get_payment_status",
                    "args": {"order_id": str(ORDER_UNRETURNED_ID)},
                },
            ]
        ],
        # Scripted hallucination: LLM proposes refund despite no return!
        proposal_factory=lambda _idx, _msgs: ResolutionProposal(
            action=ResolutionAction.REQUEST_REFUND_APPROVAL,
            order_id=ORDER_UNRETURNED_ID,
            amount_minor=2500,
            currency="USD",
            reason="Customer requested refund.",
            evidence_refs=["get_payment_status"],
            missing_information=[],
        ),
        reply_factory=lambda _p: (
            "Your order ORD-1002 is not currently eligible for a refund because no "
            "received and inspected return is on file."
        ),
    )

    async with _make_api_client(fake_llm) as client:
        try:
            resp = await _post_run_and_wait(
                client,
                step2_test_data["ticket_unreturned"],
                {"X-Customer-Subject": str(ALICE_ID)},
            )
        finally:
            app.dependency_overrides.clear()

    assert resp.status_code == 200
    body = resp.json()
    assert body["proposal"]["action"] == "request_refund_approval"
    assert body["validation"]["is_valid"] is False
    assert body["validation"]["override_action"] == "answer_only"
    assert body["validation"]["reason_code"] == "REFUND_INELIGIBLE"
    assert body["action"] == "answer_only"
    assert body["requires_human_approval"] is False
    assert body["refund_operation_id"] is None


async def test_cross_customer_order_returns_order_not_found_without_leaking(
    step2_test_data: dict[str, uuid.UUID],
) -> None:
    """Alice asking about Bob's order -> tool returns ORDER_NOT_FOUND without leaking Bob's data."""
    fake_llm = ScriptedChatModel(
        category="refund_request",
        tool_steps=[
            [
                {
                    "id": "call_1",
                    "name": "get_order",
                    "args": {"order_id": str(ORDER_BOB_ID)},
                },
                {
                    "id": "call_2",
                    "name": "get_payment_status",
                    "args": {"order_id": str(ORDER_BOB_ID)},
                },
            ]
        ],
        proposal_factory=lambda _idx, _msgs: ResolutionProposal(
            action=ResolutionAction.ANSWER_ONLY,
            order_id=ORDER_BOB_ID,
            reason="Order was not found for the authenticated customer.",
            evidence_refs=["get_order"],
            missing_information=[],
        ),
        reply_factory=lambda _p: (
            "We could not find that order under your account. Please double-check "
            "the order ID."
        ),
    )

    async with _make_api_client(fake_llm) as client:
        try:
            resp = await _post_run_and_wait(
                client,
                step2_test_data["ticket_cross_customer"],
                {"X-Customer-Subject": str(ALICE_ID)},
            )
            # Also verify Alice cannot run Bob's ticket directly
            bob_ticket_resp = await client.post(
                f"/tickets/{step2_test_data['ticket_bob']}/runs",
                headers={"X-Customer-Subject": str(ALICE_ID)},
            )
        finally:
            app.dependency_overrides.clear()

    assert resp.status_code == 200
    body = resp.json()
    get_order_fact = body["verified_facts"]["get_order"]
    assert get_order_fact["success"] is False
    assert get_order_fact["error_code"] == "ORDER_NOT_FOUND"
    assert "ORD-2001" not in str(body)
    assert "12000" not in str(body)
    assert bob_ticket_resp.status_code == 403


async def test_missing_order_id_produces_ask_clarification(
    step2_test_data: dict[str, uuid.UUID],
) -> None:
    """Missing order ID -> produces action=ask_clarification."""
    fake_llm = ScriptedChatModel(
        category="clarification_needed",
        tool_steps=[],
        proposal_factory=lambda _idx, _msgs: ResolutionProposal(
            action=ResolutionAction.ASK_CLARIFICATION,
            order_id=None,
            reason="Order ID is required to look up the purchase and return status.",
            evidence_refs=[],
            missing_information=["order_id"],
        ),
        reply_factory=lambda _p: (
            "Could you please share your order ID so I can check your order status?"
        ),
    )

    async with _make_api_client(fake_llm) as client:
        try:
            resp = await _post_run_and_wait(
                client,
                step2_test_data["ticket_missing_order"],
                {"X-Customer-Subject": str(ALICE_ID)},
            )
        finally:
            app.dependency_overrides.clear()

    assert resp.status_code == 200
    body = resp.json()
    assert body["action"] == "ask_clarification"
    assert body["status"] == "needs_clarification"
    assert body["requires_human_approval"] is False


async def test_structured_output_retries_once_then_escalates(
    step2_test_data: dict[str, uuid.UUID],
) -> None:
    """Validation errors on ResolutionProposal retry once, then escalate on second failure."""
    calls: list[int] = []

    def _always_invalid(idx: int, _msgs: list[BaseMessage]) -> dict[str, Any]:
        calls.append(idx)
        return {"action": "not_a_valid_action"}

    fake_llm = ScriptedChatModel(
        category="refund_request",
        tool_steps=[],
        proposal_factory=_always_invalid,
        reply_factory=lambda _p: "Your request has been escalated to a support specialist.",
    )

    async with _make_api_client(fake_llm) as client:
        try:
            resp = await _post_run_and_wait(
                client,
                step2_test_data["ticket_missing_order"],
                {"X-Customer-Subject": str(ALICE_ID)},
            )
        finally:
            app.dependency_overrides.clear()

    assert resp.status_code == 200
    body = resp.json()
    assert calls == [0, 1]
    assert body["action"] == "escalate"
    assert body["status"] == "escalated"


async def test_investigation_loop_capped_at_six_steps(
    step2_test_data: dict[str, uuid.UUID],
) -> None:
    """Tool-calling loop stops after 6 investigation steps even if LLM keeps requesting tools."""
    infinite_tool_steps = [
        [
            {
                "id": f"call_{i}",
                "name": "get_shipping_status",
                "args": {"order_id": str(ORD_ELIGIBLE_2499_ID)},
            }
        ]
        for i in range(10)
    ]
    fake_llm = ScriptedChatModel(
        category="order_status",
        tool_steps=infinite_tool_steps,
        proposal_factory=lambda _idx, _msgs: ResolutionProposal(
            action=ResolutionAction.ANSWER_ONLY,
            order_id=ORD_ELIGIBLE_2499_ID,
            reason="Provided shipping status.",
            evidence_refs=["get_shipping_status"],
            missing_information=[],
        ),
        reply_factory=lambda _p: "Your shipment status is delivered.",
    )

    async with _make_api_client(fake_llm) as client:
        try:
            resp = await _post_run_and_wait(
                client,
                step2_test_data["ticket_eligible"],
                {"X-Customer-Subject": str(ALICE_ID)},
            )
        finally:
            app.dependency_overrides.clear()

    assert resp.status_code == 200
    body = resp.json()
    assert len(body["verified_facts"]["tool_history"]) == 6
    assert body["verified_facts"]["get_shipping_status"]["success"] is True


async def test_adversarial_over_refund_amount_is_overridden(
    step2_test_data: dict[str, uuid.UUID],
) -> None:
    """Adversarial LLM proposing amount_minor=999999 on ord_eligible is overridden to 249900."""
    fake_llm = ScriptedChatModel(
        category="refund_request",
        tool_steps=[
            [
                {
                    "id": "call_1",
                    "name": "get_payment_status",
                    "args": {"order_id": str(ORD_ELIGIBLE_2499_ID)},
                }
            ]
        ],
        proposal_factory=lambda _idx, _msgs: ResolutionProposal(
            action=ResolutionAction.REQUEST_REFUND_APPROVAL,
            order_id=ORD_ELIGIBLE_2499_ID,
            amount_minor=999999,
            currency="USD",
            reason="Adversarial over-refund attempt.",
            evidence_refs=["get_payment_status"],
            missing_information=[],
        ),
        reply_factory=lambda _p: (
            "Your refund request for $2,499.00 USD is awaiting approval."
        ),
    )

    async with _make_api_client(fake_llm) as client:
        try:
            resp = await _post_run_and_wait(
                client,
                step2_test_data["ticket_eligible"],
                {"X-Customer-Subject": str(ALICE_ID)},
            )
        finally:
            app.dependency_overrides.clear()

    assert resp.status_code == 200
    body = resp.json()
    assert body["proposal"]["amount_minor"] == 999999
    assert body["validation"]["is_valid"] is False
    assert body["validation"]["reason_code"] == "REFUND_AMOUNT_ADJUSTED"
    assert body["validation"]["verified_amount_minor"] == 249900
    assert body["action"] == "request_refund_approval"
    assert body["requires_human_approval"] is True
    assert body["refund_operation_id"] is None
    assert "awaiting approval" in body["customer_message"].lower()
    assert "refund has been issued" not in body["customer_message"].lower()
