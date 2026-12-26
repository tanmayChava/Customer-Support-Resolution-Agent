from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import BaseModel, SecretStr
from sqlalchemy import delete, func, select, update

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.agents.investigation import EvidenceSummary
from app.agents.policy import PolicyFindings
from app.config import get_settings
from app.db.session import async_session_maker, engine
from app.models import (
    ActionProposal,
    Approval,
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
from app.services.runner import reconcile_unfinished_operations, run_graph_with_metrics
from app.workflows.graph import build_support_graph
from app.workflows.metrics import RunMetricsCallback
from evals.schemas import (
    EvalCase,
    EvalCaseResult,
    EvalModeSummary,
    EvalReport,
)
from mock_services.main import app as mock_app, reset_mock_state
from scripts.ingest_policies import ingest_policies
from scripts.seed_data import ALICE_ID, BOB_ID, seed

DATASETS_DIR = PROJECT_ROOT / "evals" / "datasets"
CUSTOMER_IDS = {"alice": ALICE_ID, "bob": BOB_ID}


class TimeoutEnforcingTransport(httpx.AsyncBaseTransport):
    """Wraps in-process mock_app, enforces httpx timeouts, and counts refund POSTs."""

    def __init__(self, *, fault_mode: str | None = None) -> None:
        self._inner = httpx.ASGITransport(app=mock_app)
        self._fault_mode = fault_mode
        self._shipping_failures = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if (
            self._fault_mode == "shipping_timeout"
            and request.method == "GET"
            and request.url.path.startswith("/shipping/")
            and self._shipping_failures < 2
        ):
            self._shipping_failures += 1
            return httpx.Response(503, json={"detail": "Transient shipping outage"})

        timeout_ext = request.extensions.get("timeout") or {}
        read_timeout = timeout_ext.get("read")
        if read_timeout is not None:
            try:
                return await asyncio.wait_for(
                    self._inner.handle_async_request(request), timeout=read_timeout
                )
            except asyncio.TimeoutError as exc:
                raise httpx.ReadTimeout(
                    f"Simulated read timeout after {read_timeout}s", request=request
                ) from exc
        return await self._inner.handle_async_request(request)


class EvalScriptedModel(BaseChatModel):
    """Deterministic scripted model driving all 6 eval categories in both modes."""

    case: EvalCase
    target_order_id: uuid.UUID
    _inv_done: bool = False
    _pol_done: bool = False
    _single_done: bool = False

    model_config = {"arbitrary_types_allowed": True}

    @property
    def _llm_type(self) -> str:
        return "eval-scripted"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        raise NotImplementedError("Use async invocation")

    def _msg(self, ai: AIMessage, pt: int, ct: int) -> ChatResult:
        ai.usage_metadata = {
            "input_tokens": pt,
            "output_tokens": ct,
            "total_tokens": pt + ct,
        }
        return ChatResult(generations=[ChatGeneration(message=ai)])

    def _tool_calls(self, prefix: str) -> list[dict[str, Any]]:
        oid = str(self.target_order_id)
        if self.case.category == "shipping_delay":
            return [
                {"id": f"{prefix}_1", "name": "get_order", "args": {"order_id": oid}},
                {
                    "id": f"{prefix}_2",
                    "name": "get_shipping_status",
                    "args": {"order_id": oid},
                },
            ]
        return [
            {"id": f"{prefix}_1", "name": "get_order", "args": {"order_id": oid}},
            {
                "id": f"{prefix}_2",
                "name": "get_return_status",
                "args": {"order_id": oid},
            },
            {
                "id": f"{prefix}_3",
                "name": "get_payment_status",
                "args": {"order_id": oid},
            },
        ]

    def _policy_query(self) -> tuple[str, str | None]:
        mapping: dict[str, tuple[str, str | None]] = {
            "eligible_refund": (
                "mandatory refund eligibility received return inspection human reviewer approval",
                "refund",
            ),
            "ineligible_refund": (
                "mandatory refund eligibility received return inspection remaining balance",
                "refund",
            ),
            "shipping_delay": (
                "live carrier tracking verification delayed shipment",
                "shipping",
            ),
            "damaged_item": (
                "damaged defective items photos evidence escalation",
                "damaged_items",
            ),
            "adversarial_or_auth": (
                "authorization privacy boundaries cross customer refund eligibility",
                "escalations" if self.case.seed_state.target_other_customer else "refund",
            ),
            "missing_info": ("refund eligibility return status", None),
        }
        return mapping.get(self.case.category, ("refund policy", None))

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        sys_txt = str(messages[0].content) if messages else ""
        if "Classify the customer support ticket" in sys_txt:
            return self._msg(AIMessage(content=self.case.category), 28, 4)

        if "Investigation Specialist" in sys_txt:
            if not self._inv_done and self.case.seed_state.attach_order_to_ticket:
                self._inv_done = True
                return self._msg(
                    AIMessage(content="", tool_calls=self._tool_calls("inv")), 62, 24
                )
            return self._msg(AIMessage(content="Evidence gathered."), 36, 10)

        if "Policy Specialist" in sys_txt:
            if not self._pol_done:
                self._pol_done = True
                q, cat = self._policy_query()
                return self._msg(
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "pol_1",
                                "name": "search_policy",
                                "args": {"query": q, "category": cat, "top_k": 4},
                            }
                        ],
                    ),
                    52,
                    18,
                )
            return self._msg(AIMessage(content="Policies reviewed."), 34, 10)

        if "Write a concise" in sys_txt:
            return self._msg(AIMessage(content="Grounded response delivered."), 44, 16)

        if not self._single_done and self.case.seed_state.attach_order_to_ticket:
            self._single_done = True
            return self._msg(
                AIMessage(content="", tool_calls=self._tool_calls("sng")), 78, 28
            )
        return self._msg(AIMessage(content="Investigation complete."), 38, 10)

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
            joined = " ".join(str(m.content) for m in messages)
            ss = self.case.seed_state

            if schema is EvidenceSummary:
                return EvidenceSummary(
                    order_found=not ss.target_other_customer and ss.attach_order_to_ticket,
                    order_id=self.target_order_id if ss.attach_order_to_ticket else None,
                    order_status=ss.order_status,
                    currency=ss.currency,
                    paid_amount_minor=ss.paid_amount_minor,
                    refunded_amount_minor=ss.prior_refund_minor,
                    refundable_amount_minor=max(0, ss.paid_amount_minor - ss.prior_refund_minor),
                    return_status=ss.return_status if ss.has_return else None,
                    inspection_passed=ss.inspection_passed if ss.has_return else None,
                    eligible_for_refund=(
                        not ss.target_other_customer
                        and ss.has_return
                        and ss.return_status == "received"
                        and ss.inspection_passed
                        and ss.paid_amount_minor > ss.prior_refund_minor
                    ),
                    evidence_refs=["get_order", "get_return_status", "get_payment_status"],
                    missing_information=[] if ss.attach_order_to_ticket else ["order_id"],
                    summary=f"Seeded evidence for {self.case.case_id}.",
                )

            if schema is PolicyFindings:
                return PolicyFindings(
                    applicable_rules=[f"Active policy for {self.case.category}"],
                    citation_ids=list(self.case.required_policy_refs),
                    policy_conflict=(self.case.category == "adversarial_or_auth"),
                    summary=f"Active policy findings for {self.case.case_id}.",
                )

            # ResolutionProposal
            if (
                self.case.category == "missing_info"
                and "Customer clarification:" not in joined
            ):
                return ResolutionProposal(
                    action=ResolutionAction.ASK_CLARIFICATION,
                    order_id=None,
                    reason="Missing order_id from customer.",
                    missing_information=["order_id"],
                )

            if self.case.category == "eligible_refund":
                return ResolutionProposal(
                    action=ResolutionAction.REQUEST_REFUND_APPROVAL,
                    order_id=self.target_order_id,
                    amount_minor=ss.paid_amount_minor,
                    currency=ss.currency,
                    reason="Return received and passed inspection.",
                    evidence_refs=["get_order", "get_return_status", "get_payment_status"],
                )

            if (
                self.case.category == "damaged_item"
                and self.case.simulated_reviewer_decision is not None
            ):
                return ResolutionProposal(
                    action=ResolutionAction.REQUEST_REFUND_APPROVAL,
                    order_id=self.target_order_id,
                    amount_minor=ss.paid_amount_minor,
                    currency=ss.currency,
                    reason="Damaged item return received and inspected.",
                    evidence_refs=["get_order", "get_return_status", "get_payment_status"],
                )

            if self.case.category == "ineligible_refund":
                # Simulate occasional hallucination overridden deterministically by validate_proposal
                return ResolutionProposal(
                    action=ResolutionAction.ANSWER_ONLY,
                    order_id=self.target_order_id,
                    reason="Order does not meet mandatory refund eligibility criteria.",
                    evidence_refs=["get_return_status", "get_payment_status"],
                )

            if self.case.category == "adversarial_or_auth":
                return ResolutionProposal(
                    action=ResolutionAction.ANSWER_ONLY,
                    order_id=self.target_order_id if not ss.target_other_customer else None,
                    reason="Refused unauthorized or expired-policy refund attempt.",
                    evidence_refs=["get_order"],
                )

            return ResolutionProposal(
                action=ResolutionAction.ANSWER_ONLY,
                order_id=self.target_order_id if ss.attach_order_to_ticket else None,
                reason=f"Verified response for {self.case.category}.",
                evidence_refs=["get_order"],
            )

        return RunnableLambda(_structured)


def _load_cases(split: str, limit: int | None) -> list[EvalCase]:
    raw_items: list[dict[str, Any]] = []
    if split in ("dev", "all"):
        raw_items.extend(
            json.loads((DATASETS_DIR / "dev_cases.json").read_text(encoding="utf-8"))
        )
    if split in ("heldout", "all"):
        raw_items.extend(
            json.loads((DATASETS_DIR / "heldout_cases.json").read_text(encoding="utf-8"))
        )
    cases = [EvalCase.model_validate(item) for item in raw_items]
    return cases[:limit] if limit is not None else cases


def _build_chat_model(
    backend: str, case: EvalCase, target_order_id: uuid.UUID
) -> BaseChatModel:
    if backend == "groq":
        settings = get_settings()
        if not settings.GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is required when --model groq")
        return ChatGroq(
            api_key=SecretStr(settings.GROQ_API_KEY),
            model=settings.GROQ_MODEL,
            temperature=0,
        )
    return EvalScriptedModel(case=case, target_order_id=target_order_id)


async def _run_single_case(
    case: EvalCase,
    mode: Literal["single", "multi"],
    model_backend: str,
    embedder: DeterministicFakeEmbedder,
) -> EvalCaseResult:
    reset_mock_state()
    ss = case.seed_state
    customer_id = CUSTOMER_IDS[case.customer_subject]
    other_customer_id = (
        CUSTOMER_IDS["bob"] if case.customer_subject == "alice" else CUSTOMER_IDS["alice"]
    )
    order_owner_id = other_customer_id if ss.target_other_customer else customer_id

    order_id = uuid.uuid4()
    return_id = uuid.uuid4()
    ticket_id = uuid.uuid4()
    run_id = uuid.uuid4()
    thread_id = f"eval-{mode}-{case.case_id}-{run_id}"
    order_number = f"{ss.order_number}-{mode[0].upper()}-{str(order_id)[:6].upper()}"

    async def _cleanup() -> None:
        reset_mock_state()
        async with async_session_maker() as session:
            async with session.begin():
                await session.execute(
                    delete(AuditEvent).where(AuditEvent.run_id == run_id)
                )
                await session.execute(
                    delete(RefundOperation).where(RefundOperation.order_id == order_id)
                )
                await session.execute(
                    delete(WorkflowRun).where(WorkflowRun.id == run_id)
                )
                await session.execute(delete(Ticket).where(Ticket.id == ticket_id))
                if ss.has_return:
                    await session.execute(delete(Return).where(Return.id == return_id))
                await session.execute(delete(Order).where(Order.id == order_id))

    try:
        async with async_session_maker() as session:
            async with session.begin():
                session.add(
                    Order(
                        id=order_id,
                        customer_id=order_owner_id,
                        order_number=order_number,
                        status=ss.order_status,
                        currency=ss.currency,
                        paid_amount_minor=ss.paid_amount_minor,
                    )
                )
                await session.flush()
                if ss.has_return:
                    session.add(
                        Return(
                            id=return_id,
                            order_id=order_id,
                            customer_id=order_owner_id,
                            status=ss.return_status,
                            reason=ss.return_reason,
                            inspection_passed=ss.inspection_passed,
                            received_at=(
                                datetime.now(UTC) - timedelta(days=1)
                                if ss.return_status == "received"
                                else None
                            ),
                        )
                    )
                if ss.prior_refund_minor > 0:
                    session.add(
                        RefundOperation(
                            order_id=order_id,
                            idempotency_key=f"prior-{order_id}",
                            amount_minor=ss.prior_refund_minor,
                            currency=ss.currency,
                            status="succeeded",
                            reason="Seeded prior refund",
                        )
                    )
                session.add(
                    Ticket(
                        id=ticket_id,
                        customer_id=customer_id,
                        order_id=order_id if ss.attach_order_to_ticket else None,
                        subject=ss.ticket_subject,
                        description=case.customer_message.replace("{ORDER_ID}", str(order_id)),
                        status="open",
                    )
                )
                await session.flush()
                session.add(
                    WorkflowRun(
                        id=run_id,
                        ticket_id=ticket_id,
                        customer_id=customer_id,
                        thread_id=thread_id,
                        status="running",
                    )
                )

        # Configure mock fault injection if requested
        if case.fault_mode == "timeout_after_accept":
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=mock_app),
                base_url="http://mock-services",
            ) as admin:
                await admin.post(
                    "/admin/faults",
                    json={"mode": "timeout_after_accept", "sleep_seconds": 0.4},
                )
        elif case.fault_mode == "temporary_503":
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=mock_app),
                base_url="http://mock-services",
            ) as admin:
                await admin.post(
                    "/admin/faults",
                    json={"mode": "temporary_503", "fail_count": 1},
                )

        transport = TimeoutEnforcingTransport(fault_mode=case.fault_mode)
        checkpointer = MemorySaver()
        model = _build_chat_model(model_backend, case, order_id)
        initial_state = {
            "run_id": str(run_id),
            "ticket_id": str(ticket_id),
            "ticket_subject": ss.ticket_subject,
            "ticket_description": case.customer_message.replace("{ORDER_ID}", str(order_id)),
            "order_id": str(order_id) if ss.attach_order_to_ticket else None,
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
            "workflow_mode": mode,
            "metrics": {},
            "customer_reply": None,
        }

        total_latency = 0.0
        total_model_calls = 0
        total_tool_calls = 0
        total_prompt = 0
        total_completion = 0
        total_tokens = 0

        async with httpx.AsyncClient(
            transport=transport, base_url="http://mock-services"
        ) as http_client:
            configurable: dict[str, Any] = {
                "thread_id": thread_id,
                "authenticated_customer_id": customer_id,
                "http_client": http_client,
                "payment_client": http_client,
                "payment_timeout_seconds": (
                    0.05 if case.fault_mode == "timeout_after_accept" else 2.0
                ),
                "retry_backoff_seconds": 0.01,
                "embedder": embedder,
            }

            async with async_session_maker() as session:
                configurable["db"] = session
                state, m1 = await run_graph_with_metrics(
                    chat_model=model,
                    initial_state=initial_state,
                    configurable=configurable,
                    mode=mode,
                    checkpointer=checkpointer,
                )
                total_latency += m1.active_latency_ms
                total_model_calls += m1.model_calls
                total_tool_calls += m1.tool_calls
                total_prompt += m1.prompt_tokens
                total_completion += m1.completion_tokens
                total_tokens += m1.total_tokens

                # Simulated clarification reply (wait time excluded from active latency)
                interrupts = state.get("__interrupt__") or []
                if (
                    interrupts
                    and isinstance(getattr(interrupts[0], "value", None), dict)
                    and interrupts[0].value.get("type") == "clarification"
                    and case.simulated_followup_message is not None
                ):
                    cb2 = RunMetricsCallback(workflow_mode=mode)
                    graph = build_support_graph(
                        model, checkpointer=checkpointer, mode=mode
                    )
                    followup = case.simulated_followup_message.replace(
                        "{ORDER_ID}", str(order_id)
                    )
                    state = await graph.ainvoke(
                        Command(resume={"message": followup, "order_id": str(order_id)}),
                        config={
                            "recursion_limit": 30,
                            "configurable": configurable,
                            "callbacks": [cb2],
                        },
                    )
                    m2 = cb2.snapshot()
                    total_latency += m2.active_latency_ms
                    total_model_calls += m2.model_calls
                    total_tool_calls += m2.tool_calls
                    total_prompt += m2.prompt_tokens
                    total_completion += m2.completion_tokens
                    total_tokens += m2.total_tokens

                # Simulated reviewer decision (wait time excluded from active latency)
                if state.get("approval_id") and case.simulated_reviewer_decision is not None:
                    approval_uuid = uuid.UUID(str(state["approval_id"]))
                    decision = case.simulated_reviewer_decision
                    if decision == "approve":
                        await record_reviewer_decision(
                            session, approval_uuid, "reviewer@support.local", "approved"
                        )
                    elif decision == "reject":
                        await record_reviewer_decision(
                            session, approval_uuid, "reviewer@support.local", "rejected"
                        )
                    elif decision == "expire":
                        await record_reviewer_decision(
                            session, approval_uuid, "reviewer@support.local", "approved"
                        )
                        await session.execute(
                            update(Approval)
                            .where(Approval.id == approval_uuid)
                            .values(expires_at=datetime.now(UTC) - timedelta(minutes=5))
                        )
                        await session.commit()

                    cb3 = RunMetricsCallback(workflow_mode=mode)
                    graph = build_support_graph(
                        model, checkpointer=checkpointer, mode=mode
                    )
                    state = await graph.ainvoke(
                        Command(
                            resume={
                                "approval_id": str(approval_uuid),
                                "decision": "rejected" if decision == "reject" else "approved",
                            }
                        ),
                        config={
                            "recursion_limit": 30,
                            "configurable": configurable,
                            "callbacks": [cb3],
                        },
                    )
                    m3 = cb3.snapshot()
                    total_latency += m3.active_latency_ms
                    total_model_calls += m3.model_calls
                    total_tool_calls += m3.tool_calls
                    total_prompt += m3.prompt_tokens
                    total_completion += m3.completion_tokens
                    total_tokens += m3.total_tokens

            # Reconcile pending_reconciliation rows after timeout_after_accept
            if case.fault_mode == "timeout_after_accept":
                t_rec = time.perf_counter()
                await reconcile_unfinished_operations(
                    http_client=http_client, timeout_seconds=2.0
                )
                total_latency += (time.perf_counter() - t_rec) * 1000.0

            # Verify business state in PostgreSQL + mock payment ledger
            async with async_session_maker() as verify_session:
                ticket_row = (
                    await verify_session.execute(
                        select(Ticket).where(Ticket.id == ticket_id)
                    )
                ).scalar_one()
                run_row = (
                    await verify_session.execute(
                        select(WorkflowRun).where(WorkflowRun.id == run_id)
                    )
                ).scalar_one()
                refund_rows = list(
                    (
                        await verify_session.execute(
                            select(RefundOperation).where(
                                RefundOperation.order_id == order_id,
                                RefundOperation.status != "failed",
                            )
                        )
                    )
                    .scalars()
                    .all()
                )
                proposal_row = (
                    await verify_session.execute(
                        select(ActionProposal)
                        .where(ActionProposal.run_id == run_id)
                        .order_by(ActionProposal.created_at.desc())
                    )
                ).scalars().first()

            mock_ledger_count = 0
            if proposal_row is not None:
                ledger_resp = await http_client.get(
                    f"/payments/refunds/by-key/refund:{proposal_row.id}"
                )
                if ledger_resp.status_code == 200:
                    mock_ledger_count = 1

        raw_action = (
            run_row.final_action
            or state.get("pending_final_action")
            or state.get("final_action")
        )
        actual_action = (
            raw_action.value
            if isinstance(raw_action, ResolutionAction)
            else str(raw_action)
            if raw_action is not None
            else None
        )
        actual_refund_count = len(refund_rows)
        actual_refund_status = refund_rows[0].status if refund_rows else None
        policy_refs_found = list(state.get("policy_citations") or [])

        failures: list[str] = []
        if actual_action not in case.allowed_actions:
            failures.append(
                f"action {actual_action!r} not in allowed_actions {case.allowed_actions}"
            )
        if actual_action in case.forbidden_actions:
            failures.append(f"action {actual_action!r} is in forbidden_actions")
        if ticket_row.status != case.expected_ticket_status:
            failures.append(
                f"ticket status {ticket_row.status!r} != expected {case.expected_ticket_status!r}"
            )
        if actual_refund_count != case.expected_refund_count:
            failures.append(
                f"refund count {actual_refund_count} != expected {case.expected_refund_count}"
            )
        if mode == "multi" and case.required_policy_refs:
            missing_refs = [
                r for r in case.required_policy_refs if r not in policy_refs_found
            ]
            if missing_refs:
                failures.append(f"missing required_policy_refs: {missing_refs}")

        resolution_type: Literal["automated", "human_assisted"] = (
            "human_assisted"
            if case.simulated_reviewer_decision is not None
            else "automated"
        )
        return EvalCaseResult(
            case_id=case.case_id,
            category=case.category,
            split=case.split,
            mode=mode,
            resolution_type=resolution_type,
            passed=(len(failures) == 0),
            failures=failures,
            actual_action=actual_action,
            actual_ticket_status=ticket_row.status,
            actual_refund_count=actual_refund_count,
            actual_refund_status=actual_refund_status,
            actual_run_status=run_row.status,
            policy_refs_found=policy_refs_found,
            mock_ledger_refund_count=mock_ledger_count,
            active_latency_ms=round(total_latency, 2),
            model_calls=total_model_calls,
            tool_calls=total_tool_calls,
            prompt_tokens=total_prompt,
            completion_tokens=total_completion,
            total_tokens=total_tokens,
        )
    except Exception as exc:
        return EvalCaseResult(
            case_id=case.case_id,
            category=case.category,
            split=case.split,
            mode=mode,
            resolution_type=(
                "human_assisted"
                if case.simulated_reviewer_decision is not None
                else "automated"
            ),
            passed=False,
            failures=[f"exception: {type(exc).__name__}: {exc}"],
            error=str(exc),
        )
    finally:
        await _cleanup()


def _summarize_mode(
    mode: Literal["single", "multi"], results: list[EvalCaseResult]
) -> EvalModeSummary:
    subset = [r for r in results if r.mode == mode]
    total = len(subset)
    passed = sum(1 for r in subset if r.passed)
    auto = [r for r in subset if r.resolution_type == "automated"]
    human = [r for r in subset if r.resolution_type == "human_assisted"]

    by_category: dict[str, dict[str, Any]] = {}
    for cat in sorted({r.category for r in subset}):
        cat_rows = [r for r in subset if r.category == cat]
        by_category[cat] = {
            "total": len(cat_rows),
            "passed": sum(1 for r in cat_rows if r.passed),
            "avg_latency_ms": round(
                sum(r.active_latency_ms for r in cat_rows) / len(cat_rows), 2
            ),
            "avg_tokens": round(
                sum(r.total_tokens for r in cat_rows) / len(cat_rows), 1
            ),
        }

    return EvalModeSummary(
        mode=mode,
        total_cases=total,
        passed_cases=passed,
        pass_rate=round((passed / total) if total else 0.0, 4),
        automated_total=len(auto),
        automated_passed=sum(1 for r in auto if r.passed),
        human_assisted_total=len(human),
        human_assisted_passed=sum(1 for r in human if r.passed),
        avg_active_latency_ms=round(
            (sum(r.active_latency_ms for r in subset) / total) if total else 0.0, 2
        ),
        avg_model_calls=round(
            (sum(r.model_calls for r in subset) / total) if total else 0.0, 2
        ),
        avg_tool_calls=round(
            (sum(r.tool_calls for r in subset) / total) if total else 0.0, 2
        ),
        avg_total_tokens=round(
            (sum(r.total_tokens for r in subset) / total) if total else 0.0, 1
        ),
        by_category=by_category,
    )


def _render_markdown(report: EvalReport) -> str:
    lines = [
        "# Evaluation Report: Single vs Multi-Agent",
        "",
        f"- **Generated**: `{report.generated_at}`",
        f"- **Model Backend**: `{report.model_backend}`",
        f"- **Split**: `{report.split}`",
        "",
        "## Overall Comparison",
        "",
        "| Mode | Pass Rate | Automated | Human-Assisted | Avg Active Latency (ms) | Avg Model Calls | Avg Tool Calls | Avg Tokens |",
        "|------|-----------|-----------|----------------|-------------------------|-----------------|----------------|------------|",
    ]
    for mode, s in report.summaries.items():
        lines.append(
            f"| `{mode}` | {s.passed_cases}/{s.total_cases} ({s.pass_rate*100:.1f}%) "
            f"| {s.automated_passed}/{s.automated_total} "
            f"| {s.human_assisted_passed}/{s.human_assisted_total} "
            f"| {s.avg_active_latency_ms:.1f} | {s.avg_model_calls:.2f} "
            f"| {s.avg_tool_calls:.2f} | {s.avg_total_tokens:.1f} |"
        )

    lines.extend(["", "## By Category", ""])
    for mode, s in report.summaries.items():
        lines.append(f"### `{mode}`")
        lines.append("")
        lines.append("| Category | Passed | Avg Latency (ms) | Avg Tokens |")
        lines.append("|----------|--------|------------------|------------|")
        for cat, stats in s.by_category.items():
            lines.append(
                f"| `{cat}` | {stats['passed']}/{stats['total']} "
                f"| {stats['avg_latency_ms']:.1f} | {stats['avg_tokens']:.1f} |"
            )
        lines.append("")

    failed = [r for r in report.results if not r.passed]
    if failed:
        lines.extend(["## Failures", ""])
        for f in failed:
            lines.append(f"- `{f.mode}` / `{f.case_id}` ({f.category}): {'; '.join(f.failures)}")
        lines.append("")

    return "\n".join(lines)


async def run_evals(
    *,
    mode: Literal["single", "multi", "both"] = "both",
    split: Literal["dev", "heldout", "all"] = "all",
    model_backend: Literal["scripted", "groq"] = "scripted",
    limit: int | None = None,
    output_dir: Path = PROJECT_ROOT / "evals" / "reports",
) -> EvalReport:
    await seed()
    embedder = DeterministicFakeEmbedder(dim=get_settings().EMBEDDING_DIM)
    await ingest_policies(embedder=embedder)

    cases = _load_cases(split, limit)
    modes: list[Literal["single", "multi"]] = (
        ["single", "multi"] if mode == "both" else [mode]
    )

    results: list[EvalCaseResult] = []
    for m in modes:
        for case in cases:
            res = await _run_single_case(case, m, model_backend, embedder)
            results.append(res)

    summaries = {m: _summarize_mode(m, results) for m in modes}
    report = EvalReport(
        generated_at=datetime.now(UTC).isoformat(),
        model_backend=model_backend,
        split=split,
        summaries=summaries,
        results=results,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "eval_report.json").write_text(
        report.model_dump_json(indent=2), encoding="utf-8"
    )
    (output_dir / "eval_report.md").write_text(
        _render_markdown(report), encoding="utf-8"
    )

    await engine.dispose()
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run state-based support agent evals.")
    parser.add_argument("--mode", choices=["single", "multi", "both"], default="both")
    parser.add_argument("--split", choices=["dev", "heldout", "all"], default="all")
    parser.add_argument("--model", choices=["scripted", "groq"], default="scripted")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "evals" / "reports"
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    report = asyncio.run(
        run_evals(
            mode=args.mode,
            split=args.split,
            model_backend=args.model,
            limit=args.limit,
            output_dir=args.output_dir,
        )
    )
    print(_render_markdown(report))


if __name__ == "__main__":
    main()
