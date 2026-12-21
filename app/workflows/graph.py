import json
import uuid
from typing import Any

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt
from pydantic import ValidationError as PydanticValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.ticket import Ticket
from app.models.workflow import ActionProposal, Approval, WorkflowRun
from app.schemas.workflow import (
    ResolutionAction,
    ResolutionProposal,
    ValidationOutcome,
)
from app.services.approvals import (
    create_proposal_and_approval,
    verify_approval_for_execution,
)
from app.services.exceptions import (
    ConflictError,
    ForbiddenError,
    NotFoundError,
    UpstreamServiceError,
    ValidationError,
)
from app.services.orders import get_order_for_customer
from app.services.refunds import check_refund_eligibility, execute_manual_refund
from app.tools.support_tools import SUPPORT_TOOLS
from app.workflows.policies_temp import TEMP_POLICIES
from app.workflows.state import SupportWorkflowState

MAX_INVESTIGATION_STEPS = 6
_TOOL_BY_NAME = {tool.name: tool for tool in SUPPORT_TOOLS}


def _try_parse_uuid(raw: str | uuid.UUID | None) -> uuid.UUID | None:
    if raw is None:
        return None
    if isinstance(raw, uuid.UUID):
        return raw
    try:
        return uuid.UUID(str(raw).strip())
    except ValueError:
        return None


def _policy_block() -> str:
    return "\n".join(f"- {k}: {v}" for k, v in TEMP_POLICIES.items())


def _extract_runtime(config: RunnableConfig) -> tuple[AsyncSession, uuid.UUID]:
    configurable = config.get("configurable") or {}
    db = configurable.get("db")
    raw_customer_id = configurable.get("authenticated_customer_id")
    if not isinstance(db, AsyncSession):
        raise RuntimeError("Database session missing from RunnableConfig['configurable']")
    customer_id = _try_parse_uuid(raw_customer_id)
    if customer_id is None:
        raise RuntimeError(
            "authenticated_customer_id missing or invalid in RunnableConfig['configurable']"
        )
    return db, customer_id


def _extract_payment_client(config: RunnableConfig) -> httpx.AsyncClient | None:
    configurable = config.get("configurable") or {}
    client = configurable.get("payment_client")
    return client if isinstance(client, httpx.AsyncClient) else None


def _format_minor_amount(amount_minor: int | None, currency: str) -> str:
    if amount_minor is None:
        return currency
    return f"{amount_minor / 100:,.2f} {currency}"


def build_support_graph(
    chat_model: BaseChatModel,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    """Build and compile the durable support resolution LangGraph workflow."""
    model_with_tools = chat_model.bind_tools(SUPPORT_TOOLS)
    structured_model = chat_model.with_structured_output(ResolutionProposal)

    async def classify_complaint(
        state: SupportWorkflowState, config: RunnableConfig
    ) -> dict[str, Any]:
        classification_prompt = [
            SystemMessage(
                content=(
                    "Classify the customer support ticket into one short category label "
                    "(e.g. refund_request, order_status, damaged_item, clarification_needed, general). "
                    "Reply with only the category label."
                )
            ),
            HumanMessage(
                content=(
                    f"Ticket ID: {state['ticket_id']}\n"
                    f"Order ID: {state.get('order_id') or 'None'}\n"
                    f"Subject: {state['ticket_subject']}\n"
                    f"Description: {state['ticket_description']}"
                )
            ),
        ]
        response = await chat_model.ainvoke(classification_prompt, config=config)
        category = str(response.content).strip() or "general"

        investigation_messages = [
            SystemMessage(
                content=(
                    "You are a customer support resolution investigator. Use the available read-only "
                    "tools to gather facts before proposing a resolution.\n"
                    "Policies:\n"
                    f"{_policy_block()}\n"
                    "Do not invent facts or claim refunds have been executed."
                )
            ),
            HumanMessage(
                content=(
                    f"Ticket ID: {state['ticket_id']}\n"
                    f"Category: {category}\n"
                    f"Order ID: {state.get('order_id') or 'None'}\n"
                    f"Subject: {state['ticket_subject']}\n"
                    f"Description: {state['ticket_description']}"
                )
            ),
        ]
        return {
            "category": category,
            "messages": investigation_messages,
            "investigation_steps": 0,
            "verified_facts": dict(state.get("verified_facts") or {}),
        }

    async def investigate(
        state: SupportWorkflowState, config: RunnableConfig
    ) -> dict[str, Any]:
        step = state.get("investigation_steps", 0)
        if step >= MAX_INVESTIGATION_STEPS:
            return {}

        ai_msg = await model_with_tools.ainvoke(state["messages"], config=config)
        tool_calls = getattr(ai_msg, "tool_calls", None) or []
        if not tool_calls:
            return {"messages": [ai_msg]}

        verified_facts = dict(state.get("verified_facts") or {})
        tool_history = list(verified_facts.get("tool_history") or [])
        tool_messages: list[ToolMessage] = []

        for call in tool_calls:
            tool_name = call["name"]
            tool_args = call.get("args") or {}
            tool_fn = _TOOL_BY_NAME.get(tool_name)
            if tool_fn is None:
                tool_result: dict[str, Any] = {
                    "success": False,
                    "error_code": "UNKNOWN_TOOL",
                    "retryable": False,
                    "message": f"Unknown tool: {tool_name}",
                }
            else:
                tool_result = await tool_fn.ainvoke(tool_args, config=config)

            verified_facts[tool_name] = tool_result
            tool_history.append(
                {"tool": tool_name, "args": tool_args, "result": tool_result}
            )
            tool_messages.append(
                ToolMessage(
                    content=json.dumps(tool_result),
                    tool_call_id=call["id"],
                    name=tool_name,
                )
            )

        verified_facts["tool_history"] = tool_history
        return {
            "messages": [ai_msg, *tool_messages],
            "investigation_steps": step + 1,
            "verified_facts": verified_facts,
        }

    def route_after_investigate(state: SupportWorkflowState) -> str:
        if state.get("investigation_steps", 0) >= MAX_INVESTIGATION_STEPS:
            return "propose_resolution"
        messages = state.get("messages") or []
        if messages and isinstance(messages[-1], ToolMessage):
            return "investigate"
        return "propose_resolution"

    async def propose_resolution(
        state: SupportWorkflowState, config: RunnableConfig
    ) -> dict[str, Any]:
        attempt_messages = [
            *state["messages"],
            HumanMessage(
                content=(
                    "Based strictly on the verified tool results and policies, "
                    "propose a ResolutionProposal."
                )
            ),
        ]
        last_error: Exception | None = None
        for attempt in range(2):
            try:
                raw = await structured_model.ainvoke(attempt_messages, config=config)
                proposal = (
                    raw
                    if isinstance(raw, ResolutionProposal)
                    else ResolutionProposal.model_validate(raw)
                )
                return {"proposal": proposal}
            except (PydanticValidationError, ValueError, TypeError) as exc:
                last_error = exc
                if attempt == 0:
                    attempt_messages = [
                        *attempt_messages,
                        HumanMessage(
                            content=(
                                f"Validation error on ResolutionProposal: {exc}. "
                                "Please correct the fields and retry once."
                            )
                        ),
                    ]

        fallback_proposal = ResolutionProposal(
            action=ResolutionAction.ESCALATE,
            order_id=_try_parse_uuid(state.get("order_id")),
            reason=f"Structured output validation failed after retry: {last_error}",
            evidence_refs=[],
            missing_information=[],
        )
        return {"proposal": fallback_proposal}

    async def validate_proposal(
        state: SupportWorkflowState, config: RunnableConfig
    ) -> dict[str, Any]:
        proposal = state.get("proposal")
        if proposal is None:
            outcome = ValidationOutcome(
                is_valid=False,
                override_action=ResolutionAction.ESCALATE,
                reason_code="MISSING_PROPOSAL",
                verified_amount_minor=None,
            )
            return {
                "validation_outcome": outcome,
                "final_action": ResolutionAction.ESCALATE,
            }

        db, customer_id = _extract_runtime(config)
        verified_facts = dict(state.get("verified_facts") or {})
        target_order_id = proposal.order_id or _try_parse_uuid(state.get("order_id"))

        if proposal.action == ResolutionAction.ASK_CLARIFICATION:
            outcome = ValidationOutcome(
                is_valid=True,
                override_action=None,
                reason_code="CLARIFICATION_REQUIRED",
                verified_amount_minor=None,
            )
        elif proposal.action == ResolutionAction.ESCALATE:
            outcome = ValidationOutcome(
                is_valid=True,
                override_action=None,
                reason_code="ESCALATED_TO_HUMAN",
                verified_amount_minor=None,
            )
        elif proposal.action == ResolutionAction.REQUEST_REFUND_APPROVAL:
            if target_order_id is None:
                outcome = ValidationOutcome(
                    is_valid=False,
                    override_action=ResolutionAction.ASK_CLARIFICATION,
                    reason_code="MISSING_ORDER_ID",
                    verified_amount_minor=None,
                )
            else:
                try:
                    eligibility = await check_refund_eligibility(
                        db, order_id=target_order_id, customer_id=customer_id
                    )
                except (NotFoundError, ForbiddenError):
                    verified_facts["refund_eligibility_validation"] = {
                        "order_id": str(target_order_id),
                        "eligible": False,
                        "error_code": "ORDER_NOT_FOUND",
                    }
                    outcome = ValidationOutcome(
                        is_valid=False,
                        override_action=ResolutionAction.ANSWER_ONLY,
                        reason_code="ORDER_NOT_FOUND",
                        verified_amount_minor=None,
                    )
                else:
                    verified_facts["refund_eligibility_validation"] = {
                        "order_id": str(eligibility.order_id),
                        "eligible": eligibility.eligible,
                        "currency": eligibility.currency,
                        "paid_amount_minor": eligibility.paid_amount_minor,
                        "refunded_amount_minor": eligibility.refunded_amount_minor,
                        "refundable_amount_minor": eligibility.refundable_amount_minor,
                        "reason": eligibility.reason,
                    }
                    if not eligibility.eligible:
                        outcome = ValidationOutcome(
                            is_valid=False,
                            override_action=ResolutionAction.ANSWER_ONLY,
                            reason_code="REFUND_INELIGIBLE",
                            verified_amount_minor=0,
                        )
                    else:
                        requested = proposal.amount_minor
                        if (
                            requested is not None
                            and 0 < requested <= eligibility.refundable_amount_minor
                        ):
                            outcome = ValidationOutcome(
                                is_valid=True,
                                override_action=None,
                                reason_code="ELIGIBLE_FOR_REFUND_APPROVAL",
                                verified_amount_minor=requested,
                            )
                        else:
                            outcome = ValidationOutcome(
                                is_valid=False,
                                override_action=ResolutionAction.REQUEST_REFUND_APPROVAL,
                                reason_code="REFUND_AMOUNT_ADJUSTED",
                                verified_amount_minor=eligibility.refundable_amount_minor,
                            )
        else:  # ResolutionAction.ANSWER_ONLY
            if target_order_id is not None:
                try:
                    await get_order_for_customer(
                        db, order_id=target_order_id, customer_id=customer_id
                    )
                except (NotFoundError, ForbiddenError):
                    verified_facts["order_ownership_validation"] = {
                        "order_id": str(target_order_id),
                        "error_code": "ORDER_NOT_FOUND",
                    }
                    outcome = ValidationOutcome(
                        is_valid=False,
                        override_action=ResolutionAction.ANSWER_ONLY,
                        reason_code="ORDER_NOT_FOUND",
                        verified_amount_minor=None,
                    )
                else:
                    outcome = ValidationOutcome(
                        is_valid=True,
                        override_action=None,
                        reason_code="ANSWER_ONLY",
                        verified_amount_minor=None,
                    )
            else:
                outcome = ValidationOutcome(
                    is_valid=True,
                    override_action=None,
                    reason_code="ANSWER_ONLY",
                    verified_amount_minor=None,
                )

        final_action = outcome.override_action or proposal.action
        return {
            "verified_facts": verified_facts,
            "validation_outcome": outcome,
            "final_action": final_action,
        }

    def route_after_validate(state: SupportWorkflowState) -> str:
        final_action = state.get("final_action")
        if (
            final_action == ResolutionAction.REQUEST_REFUND_APPROVAL
            or final_action == ResolutionAction.REQUEST_REFUND_APPROVAL.value
        ):
            return "create_approval_request"
        return "generate_response"

    async def create_approval_request(
        state: SupportWorkflowState, config: RunnableConfig
    ) -> dict[str, Any]:
        db, customer_id = _extract_runtime(config)
        run_id = uuid.UUID(state["run_id"])
        ticket_id = uuid.UUID(state["ticket_id"])
        proposal = state.get("proposal")
        validation = state.get("validation_outcome")
        verified_facts = dict(state.get("verified_facts") or {})

        order_id = (
            proposal.order_id
            if proposal is not None and proposal.order_id is not None
            else _try_parse_uuid(state.get("order_id"))
        )
        elig_fact = verified_facts.get("refund_eligibility_validation") or {}
        amount_minor = (
            validation.verified_amount_minor
            if validation is not None
            else None
        )
        currency = str(
            elig_fact.get("currency")
            or (proposal.currency if proposal is not None and proposal.currency else None)
            or "USD"
        ).upper()
        policy_citations = list(state.get("policy_citations") or [])
        reason = (
            proposal.reason
            if proposal is not None
            else "Eligible refund awaiting human approval."
        )
        evidence_refs = list(proposal.evidence_refs) if proposal is not None else []

        action_payload = {
            "action": ResolutionAction.REQUEST_REFUND_APPROVAL.value,
            "order_id": str(order_id) if order_id is not None else None,
            "customer_id": str(customer_id),
            "ticket_id": str(ticket_id),
            "amount_minor": amount_minor,
            "currency": currency,
            "reason": reason,
            "evidence_refs": evidence_refs,
            "policy_citations": policy_citations,
            "verified_facts": verified_facts,
        }

        action_proposal, approval = await create_proposal_and_approval(
            db, run_id=run_id, payload=action_payload, ttl_minutes=60
        )

        amount_label = _format_minor_amount(amount_minor, currency)
        pending_reply = (
            f"Your return is eligible for a refund of {amount_label}. "
            "A refund approval request has been submitted and is awaiting approval "
            "from a human reviewer."
        )

        workflow_run = (
            await db.execute(select(WorkflowRun).where(WorkflowRun.id == run_id))
        ).scalar_one_or_none()
        if workflow_run is not None:
            workflow_run.status = "awaiting_approval"
            workflow_run.category = state.get("category")
            workflow_run.final_action = ResolutionAction.REQUEST_REFUND_APPROVAL.value
            workflow_run.customer_message = pending_reply
            workflow_run.verified_facts = verified_facts

        ticket = (
            await db.execute(select(Ticket).where(Ticket.id == ticket_id))
        ).scalar_one_or_none()
        if ticket is not None:
            ticket.status = "awaiting_approval"

        await db.commit()

        return {
            "proposal_id": str(action_proposal.id),
            "approval_id": str(approval.id),
            "customer_reply": pending_reply,
        }

    def wait_for_approval(state: SupportWorkflowState) -> dict[str, Any]:
        """Side-effect-free pause node; resumes after human reviewer decision."""
        resume_payload = interrupt(
            {
                "approval_id": state["approval_id"],
                "proposal_id": state["proposal_id"],
            }
        )
        decision = None
        if isinstance(resume_payload, dict):
            decision = resume_payload.get("decision")
        return {"approval_decision": decision}

    async def revalidate_and_execute(
        state: SupportWorkflowState, config: RunnableConfig
    ) -> dict[str, Any]:
        db, _ = _extract_runtime(config)
        payment_client = _extract_payment_client(config)
        proposal_id = uuid.UUID(str(state["proposal_id"]))
        approval_id = uuid.UUID(str(state["approval_id"]))
        run_id = uuid.UUID(str(state["run_id"]))
        ticket_id = uuid.UUID(str(state["ticket_id"]))
        verified_facts = dict(state.get("verified_facts") or {})

        approval_row = (
            await db.execute(select(Approval).where(Approval.id == approval_id))
        ).scalar_one_or_none()
        if approval_row is not None and approval_row.decision == "rejected":
            proposal_row = (
                await db.execute(
                    select(ActionProposal).where(ActionProposal.id == proposal_id)
                )
            ).scalar_one_or_none()
            if proposal_row is not None:
                proposal_row.status = "rejected"
            run_row = (
                await db.execute(select(WorkflowRun).where(WorkflowRun.id == run_id))
            ).scalar_one_or_none()
            if run_row is not None:
                run_row.status = "completed"
                run_row.final_action = "refund_rejected"
            ticket_row = (
                await db.execute(select(Ticket).where(Ticket.id == ticket_id))
            ).scalar_one_or_none()
            if ticket_row is not None:
                ticket_row.status = "closed"
            verified_facts["execution_outcome"] = {
                "status": "rejected",
                "reason": approval_row.decision_reason
                or "Refund request was rejected by a human reviewer.",
            }
            if run_row is not None:
                run_row.verified_facts = verified_facts
            await db.commit()
            return {
                "execution_status": "rejected",
                "execution_error": verified_facts["execution_outcome"]["reason"],
                "refund_operation_id": None,
                "verified_facts": verified_facts,
            }

        try:
            verified = await verify_approval_for_execution(
                db, proposal_id=proposal_id, approval_id=approval_id
            )
        except (ConflictError, ValidationError, NotFoundError) as exc:
            await db.rollback()
            proposal_row = (
                await db.execute(
                    select(ActionProposal).where(ActionProposal.id == proposal_id)
                )
            ).scalar_one_or_none()
            if proposal_row is not None:
                proposal_row.status = "expired"
            run_row = (
                await db.execute(select(WorkflowRun).where(WorkflowRun.id == run_id))
            ).scalar_one_or_none()
            if run_row is not None:
                run_row.status = "escalated"
                run_row.final_action = "refund_blocked"
            ticket_row = (
                await db.execute(select(Ticket).where(Ticket.id == ticket_id))
            ).scalar_one_or_none()
            if ticket_row is not None:
                ticket_row.status = "escalated"
            verified_facts["execution_outcome"] = {
                "status": "expired",
                "reason": str(exc),
            }
            if run_row is not None:
                run_row.verified_facts = verified_facts
            await db.commit()
            return {
                "execution_status": "expired",
                "execution_error": str(exc),
                "refund_operation_id": None,
                "verified_facts": verified_facts,
            }

        order_id = verified.eligibility.order_id
        amount_minor = (
            verified.proposal.payload.get("amount_minor")
            or verified.eligibility.refundable_amount_minor
        )
        idempotency_key = f"proposal-{proposal_id}"

        try:
            refund_op = await execute_manual_refund(
                db,
                order_id=order_id,
                customer_id=verified.workflow_run.customer_id,
                idempotency_key=idempotency_key,
                amount_minor=amount_minor,
                ticket_id=ticket_id,
                proposal_id=proposal_id,
                reason=verified.proposal.payload.get("reason"),
                http_client=payment_client,
            )
        except ConflictError as exc:
            await db.rollback()
            proposal_row = (
                await db.execute(
                    select(ActionProposal).where(ActionProposal.id == proposal_id)
                )
            ).scalar_one_or_none()
            if proposal_row is not None:
                proposal_row.status = "expired"
            run_row = (
                await db.execute(select(WorkflowRun).where(WorkflowRun.id == run_id))
            ).scalar_one_or_none()
            if run_row is not None:
                run_row.status = "escalated"
                run_row.final_action = "refund_blocked"
            ticket_row = (
                await db.execute(select(Ticket).where(Ticket.id == ticket_id))
            ).scalar_one_or_none()
            if ticket_row is not None:
                ticket_row.status = "escalated"
            verified_facts["execution_outcome"] = {
                "status": "expired",
                "reason": str(exc),
            }
            if run_row is not None:
                run_row.verified_facts = verified_facts
            await db.commit()
            return {
                "execution_status": "expired",
                "execution_error": str(exc),
                "refund_operation_id": None,
                "verified_facts": verified_facts,
            }
        except UpstreamServiceError as exc:
            proposal_row = (
                await db.execute(
                    select(ActionProposal).where(ActionProposal.id == proposal_id)
                )
            ).scalar_one_or_none()
            if proposal_row is not None:
                proposal_row.status = "failed"
            run_row = (
                await db.execute(select(WorkflowRun).where(WorkflowRun.id == run_id))
            ).scalar_one_or_none()
            if run_row is not None:
                run_row.status = "failed"
                run_row.final_action = "refund_failed"
            ticket_row = (
                await db.execute(select(Ticket).where(Ticket.id == ticket_id))
            ).scalar_one_or_none()
            if ticket_row is not None:
                ticket_row.status = "escalated"
            verified_facts["execution_outcome"] = {
                "status": "failed",
                "reason": str(exc),
            }
            if run_row is not None:
                run_row.verified_facts = verified_facts
            await db.commit()
            return {
                "execution_status": "failed",
                "execution_error": str(exc),
                "refund_operation_id": None,
                "verified_facts": verified_facts,
            }

        proposal_row = (
            await db.execute(
                select(ActionProposal).where(ActionProposal.id == proposal_id)
            )
        ).scalar_one_or_none()
        if proposal_row is not None:
            proposal_row.status = "executed"
        run_row = (
            await db.execute(select(WorkflowRun).where(WorkflowRun.id == run_id))
        ).scalar_one_or_none()
        if run_row is not None:
            run_row.status = "completed"
            run_row.final_action = "refund_executed"
        ticket_row = (
            await db.execute(select(Ticket).where(Ticket.id == ticket_id))
        ).scalar_one_or_none()
        if ticket_row is not None:
            ticket_row.status = "resolved"

        verified_facts["execution_outcome"] = {
            "status": "executed",
            "refund_operation_id": str(refund_op.id),
            "amount_minor": refund_op.amount_minor,
            "currency": refund_op.currency,
        }
        if run_row is not None:
            run_row.verified_facts = verified_facts
        await db.commit()

        return {
            "execution_status": "executed",
            "execution_error": None,
            "refund_operation_id": str(refund_op.id),
            "verified_facts": verified_facts,
        }

    async def generate_response(
        state: SupportWorkflowState, config: RunnableConfig
    ) -> dict[str, Any]:
        validation = state.get("validation_outcome")
        final_action = state.get("final_action") or ResolutionAction.ESCALATE
        verified_facts = state.get("verified_facts") or {}
        execution_status = state.get("execution_status")

        if execution_status == "executed":
            system_instruction = (
                "Write a concise, helpful reply to the customer confirming that their "
                "approved refund has been executed using strictly the exact details in "
                "verified_facts.execution_outcome. Never invent facts or reveal another "
                "customer's data."
            )
        elif execution_status == "rejected":
            system_instruction = (
                "Write a concise, polite reply to the customer explaining that their "
                "refund request was rejected after human review, grounded strictly in "
                "verified_facts.execution_outcome. NEVER claim a refund has been issued."
            )
        elif execution_status in ("expired", "failed"):
            system_instruction = (
                "Write a concise, helpful reply to the customer explaining that the "
                "refund approval could not be executed (expired, ineligible, or payment "
                "error) and has been escalated for further review, grounded strictly in "
                "verified_facts.execution_outcome. NEVER claim a refund has been issued."
            )
        else:
            system_instruction = (
                "Write a concise, helpful reply to the customer grounded strictly in "
                "verified_facts and validation_outcome. Never invent facts, never reveal "
                "another customer's data, and NEVER claim a refund has already been executed."
            )

        final_action_value = (
            final_action.value
            if isinstance(final_action, ResolutionAction)
            else str(final_action)
        )
        validation_payload = (
            validation.model_dump(mode="json")
            if isinstance(validation, ValidationOutcome)
            else validation
        )

        prompt = [
            SystemMessage(content=system_instruction),
            HumanMessage(
                content=json.dumps(
                    {
                        "final_action": final_action_value,
                        "execution_status": execution_status,
                        "validation_outcome": validation_payload,
                        "verified_facts": verified_facts,
                    }
                )
            ),
        ]
        reply_msg = await chat_model.ainvoke(prompt, config=config)
        reply_text = str(reply_msg.content).strip()

        raw_run_id = state.get("run_id")
        if raw_run_id:
            db, _ = _extract_runtime(config)
            run_row = (
                await db.execute(
                    select(WorkflowRun).where(WorkflowRun.id == uuid.UUID(str(raw_run_id)))
                )
            ).scalar_one_or_none()
            if run_row is not None:
                run_row.customer_message = reply_text
                run_row.verified_facts = verified_facts
                await db.commit()

        return {"customer_reply": reply_text}

    graph = StateGraph(SupportWorkflowState)
    graph.add_node("classify_complaint", classify_complaint)
    graph.add_node("investigate", investigate)
    graph.add_node("propose_resolution", propose_resolution)
    graph.add_node("validate_proposal", validate_proposal)
    graph.add_node("create_approval_request", create_approval_request)
    graph.add_node("wait_for_approval", wait_for_approval)
    graph.add_node("revalidate_and_execute", revalidate_and_execute)
    graph.add_node("generate_response", generate_response)

    graph.add_edge(START, "classify_complaint")
    graph.add_edge("classify_complaint", "investigate")
    graph.add_conditional_edges(
        "investigate",
        route_after_investigate,
        {
            "investigate": "investigate",
            "propose_resolution": "propose_resolution",
        },
    )
    graph.add_edge("propose_resolution", "validate_proposal")
    graph.add_conditional_edges(
        "validate_proposal",
        route_after_validate,
        {
            "create_approval_request": "create_approval_request",
            "generate_response": "generate_response",
        },
    )
    graph.add_edge("create_approval_request", "wait_for_approval")
    graph.add_edge("wait_for_approval", "revalidate_and_execute")
    graph.add_edge("revalidate_and_execute", "generate_response")
    graph.add_edge("generate_response", END)

    return graph.compile(checkpointer=checkpointer)
