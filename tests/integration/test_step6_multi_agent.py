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
from langgraph.types import Command
from pydantic import BaseModel
from sqlalchemy import delete, select

from app.agents.investigation import EvidenceSummary
from app.agents.policy import PolicyFindings
from app.config import get_settings
from app.db.session import async_session_maker, engine
from app.models import (
    AuditEvent,
    Order,
    RefundOperation,
    Return,
    Ticket,
    WorkflowRun,
)
from app.policies.embedder import DeterministicFakeEmbedder
from app.schemas.workflow import ResolutionAction, ResolutionProposal
from app.services.approvals import record_reviewer_decision
from app.services.runner import run_graph_with_metrics
from app.workflows.graph import build_support_graph
from mock_services.main import app as mock_app, reset_mock_state
from scripts.ingest_policies import ingest_policies
from scripts.seed_data import ALICE_ID, seed

ORD_MULTI_ID = uuid.UUID("aaaaaaaa-0007-0007-0007-000000007700")
RET_MULTI_ID = uuid.UUID("cccccccc-0007-0007-0007-000000007700")


class DualModeScriptedModel(BaseChatModel):
    """Scripted model supporting both single-agent and 3-specialist multi-agent runs."""

    order_id: uuid.UUID
    amount_minor: int = 7500
    _inv_done: bool = False
    _pol_done: bool = False
    _single_done: bool = False

    model_config = {"arbitrary_types_allowed": True}

    @property
    def _llm_type(self) -> str:
        return "dual-mode-scripted"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        raise NotImplementedError("Use async invocation")

    def _make_result(
        self, msg: AIMessage, prompt_tokens: int = 50, completion_tokens: int = 20
    ) -> ChatResult:
        msg.usage_metadata = {
            "input_tokens": prompt_tokens,
            "output_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        return ChatResult(generations=[ChatGeneration(message=msg)])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        system_text = str(messages[0].content) if messages else ""

        if "Classify the customer support ticket" in system_text:
            return self._make_result(AIMessage(content="refund_request"), 30, 5)

        if "Investigation Specialist" in system_text:
            if not self._inv_done:
                self._inv_done = True
                return self._make_result(
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "inv_1",
                                "name": "get_order",
                                "args": {"order_id": str(self.order_id)},
                            },
                            {
                                "id": "inv_2",
                                "name": "get_return_status",
                                "args": {"order_id": str(self.order_id)},
                            },
                            {
                                "id": "inv_3",
                                "name": "get_payment_status",
                                "args": {"order_id": str(self.order_id)},
                            },
                        ],
                    ),
                    60,
                    25,
                )
            return self._make_result(AIMessage(content="Facts collected."), 40, 10)

        if "Policy Specialist" in system_text:
            if not self._pol_done:
                self._pol_done = True
                return self._make_result(
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "pol_1",
                                "name": "search_policy",
                                "args": {
                                    "query": "refund eligibility received return inspection human reviewer approval",
                                    "category": "refund",
                                },
                            }
                        ],
                    ),
                    55,
                    18,
                )
            return self._make_result(AIMessage(content="Policy retrieved."), 40, 10)

        if "Write a concise" in system_text:
            payload = json.loads(str(messages[-1].content))
            return self._make_result(
                AIMessage(content=f"Status: {payload.get('execution_status') or 'ok'}"),
                45,
                15,
            )

        # Single-agent investigation loop
        if not self._single_done:
            self._single_done = True
            return self._make_result(
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "s_1",
                            "name": "get_order",
                            "args": {"order_id": str(self.order_id)},
                        },
                        {
                            "id": "s_2",
                            "name": "get_return_status",
                            "args": {"order_id": str(self.order_id)},
                        },
                        {
                            "id": "s_3",
                            "name": "get_payment_status",
                            "args": {"order_id": str(self.order_id)},
                        },
                    ],
                ),
                80,
                30,
            )
        return self._make_result(AIMessage(content="Done."), 40, 10)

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
        async def _structured(messages: list[BaseMessage], config: Any = None) -> Any:
            if schema is EvidenceSummary:
                return EvidenceSummary(
                    order_found=True,
                    order_id=self.order_id,
                    order_status="returned",
                    currency="USD",
                    paid_amount_minor=self.amount_minor,
                    refunded_amount_minor=0,
                    refundable_amount_minor=self.amount_minor,
                    return_status="received",
                    inspection_passed=True,
                    eligible_for_refund=True,
                    evidence_refs=[
                        "get_order",
                        "get_return_status",
                        "get_payment_status",
                    ],
                    summary="Return received and passed inspection; full balance refundable.",
                )
            if schema is PolicyFindings:
                return PolicyFindings(
                    applicable_rules=[
                        "Refund requires received return, passed inspection, and human reviewer approval."
                    ],
                    citation_ids=[
                        "refund_policy_v2:section_1",
                        "refund_policy_v2:section_2",
                        "refund_policy_v1:section_1",  # Should be filtered out as unretrieved!
                    ],
                    policy_conflict=False,
                    summary="Active refund_policy_v2 applies.",
                )
            return ResolutionProposal(
                action=ResolutionAction.REQUEST_REFUND_APPROVAL,
                order_id=self.order_id,
                amount_minor=self.amount_minor,
                currency="USD",
                reason="Eligible refund per verified evidence and active policy.",
                evidence_refs=["get_order", "get_return_status", "get_payment_status"],
            )

        return RunnableLambda(_structured)


@pytest_asyncio.fixture(scope="session", autouse=True)
async def setup_multi_agent_db() -> AsyncGenerator[None, None]:
    await seed()
    embedder = DeterministicFakeEmbedder(dim=get_settings().EMBEDDING_DIM)
    await ingest_policies(embedder=embedder)
    yield
    await engine.dispose()


@pytest_asyncio.fixture
async def multi_case() -> AsyncGenerator[dict[str, uuid.UUID], None]:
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
                        RefundOperation.order_id == ORD_MULTI_ID
                    )
                )
                await session.execute(
                    delete(WorkflowRun).where(WorkflowRun.ticket_id == ticket_id)
                )
                await session.execute(delete(Ticket).where(Ticket.id == ticket_id))
                await session.execute(delete(Return).where(Return.id == RET_MULTI_ID))
                await session.execute(delete(Order).where(Order.id == ORD_MULTI_ID))

    await _cleanup()
    async with async_session_maker() as session:
        async with session.begin():
            session.add(
                Order(
                    id=ORD_MULTI_ID,
                    customer_id=ALICE_ID,
                    order_number="ORD-7700",
                    status="returned",
                    currency="USD",
                    paid_amount_minor=7500,
                )
            )
            await session.flush()
            session.add(
                Return(
                    id=RET_MULTI_ID,
                    order_id=ORD_MULTI_ID,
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
                    order_id=ORD_MULTI_ID,
                    subject="Refund for ORD-7700",
                    description="My return passed inspection, please issue a refund.",
                    status="open",
                )
            )

    try:
        yield {"ticket_id": ticket_id, "order_id": ORD_MULTI_ID}
    finally:
        await _cleanup()


def _base_state(run_id: uuid.UUID, ticket_id: uuid.UUID) -> dict[str, Any]:
    return {
        "run_id": str(run_id),
        "ticket_id": str(ticket_id),
        "ticket_subject": "Refund for ORD-7700",
        "ticket_description": "My return passed inspection, please issue a refund.",
        "order_id": str(ORD_MULTI_ID),
        "category": None,
        "messages": [],
        "investigation_steps": 0,
        "verified_facts": {},
        "policy_citations": [],
        "evidence_summary": None,
        "policy_findings": None,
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
        "workflow_mode": None,
        "metrics": {},
        "customer_reply": None,
    }


async def test_single_and_multi_modes_compare_metrics_and_reuse_safety(
    multi_case: dict[str, uuid.UUID],
) -> None:
    """Both single and multi modes pause at approval, record metrics, and execute safely."""
    ticket_id = multi_case["ticket_id"]
    embedder = DeterministicFakeEmbedder(dim=get_settings().EMBEDDING_DIM)

    run_single_id = uuid.uuid4()
    run_multi_id = uuid.uuid4()

    async with async_session_maker() as session:
        session.add_all(
            [
                WorkflowRun(
                    id=run_single_id,
                    ticket_id=ticket_id,
                    customer_id=ALICE_ID,
                    thread_id=f"cmp-single-{run_single_id}",
                    status="running",
                ),
                WorkflowRun(
                    id=run_multi_id,
                    ticket_id=ticket_id,
                    customer_id=ALICE_ID,
                    thread_id=f"cmp-multi-{run_multi_id}",
                    status="running",
                ),
            ]
        )
        await session.commit()

        single_state, single_metrics = await run_graph_with_metrics(
            chat_model=DualModeScriptedModel(order_id=ORD_MULTI_ID),
            initial_state=_base_state(run_single_id, ticket_id),
            configurable={
                "thread_id": f"cmp-single-{run_single_id}",
                "db": session,
                "authenticated_customer_id": ALICE_ID,
            },
            mode="single",
            checkpointer=MemorySaver(),
        )
        assert single_state.get("__interrupt__")
        assert single_metrics.workflow_mode == "single"
        assert single_metrics.active_latency_ms > 0
        assert single_metrics.model_calls >= 2
        assert single_metrics.tool_calls == 3
        assert single_metrics.total_tokens > 0

        multi_checkpointer = MemorySaver()
        multi_state, multi_metrics = await run_graph_with_metrics(
            chat_model=DualModeScriptedModel(order_id=ORD_MULTI_ID),
            initial_state=_base_state(run_multi_id, ticket_id),
            configurable={
                "thread_id": f"cmp-multi-{run_multi_id}",
                "db": session,
                "authenticated_customer_id": ALICE_ID,
                "embedder": embedder,
            },
            mode="multi",
            checkpointer=multi_checkpointer,
        )
        assert multi_state.get("__interrupt__")
        assert multi_metrics.workflow_mode == "multi"
        assert multi_metrics.active_latency_ms > 0
        assert multi_metrics.model_calls > single_metrics.model_calls
        assert multi_metrics.tool_calls == 4  # 3 facts tools + 1 search_policy
        assert multi_metrics.total_tokens > 0

        # Policy specialist grounded citations to active v2 and stripped unretrieved v1
        citations = multi_state["policy_citations"]
        assert any(c.startswith("refund_policy_v2:") for c in citations)
        assert not any(c.startswith("refund_policy_v1:") for c in citations)

        # Resume multi-agent graph through shared execute_refund -> update_ticket -> generate_response
        approval_id = uuid.UUID(multi_state["approval_id"])
        await record_reviewer_decision(
            session, approval_id, "reviewer@support.local", "approved"
        )
        multi_graph = build_support_graph(
            DualModeScriptedModel(order_id=ORD_MULTI_ID),
            checkpointer=multi_checkpointer,
            mode="multi",
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mock_app),
            base_url="http://mock-services",
        ) as payment_client:
            resumed = await multi_graph.ainvoke(
                Command(
                    resume={"approval_id": str(approval_id), "decision": "approved"}
                ),
                config={
                    "configurable": {
                        "thread_id": f"cmp-multi-{run_multi_id}",
                        "db": session,
                        "authenticated_customer_id": ALICE_ID,
                        "payment_client": payment_client,
                    }
                },
            )
        assert resumed["execution_status"] == "succeeded"

        ticket_row = (
            await session.execute(select(Ticket).where(Ticket.id == ticket_id))
        ).scalar_one()
        assert ticket_row.status == "resolved"
