import asyncio
import json
import re
import uuid
from typing import Any

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import RetryPolicy, interrupt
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
from app.services.approvals import create_proposal_and_approval
from app.services.audit import record_audit_event
from app.services.exceptions import (
    ConflictError,
    ForbiddenError,
    NotFoundError,
    ValidationError,
)
from app.services.orders import get_order_for_customer
from app.services.refunds import (
    DEFAULT_PAYMENT_TIMEOUT_SECONDS,
    check_refund_eligibility,
    execute_approved_refund,
)
from app.tools.support_tools import SUPPORT_TOOLS
from app.workflows.policies_temp import TEMP_POLICIES
from app.workflows.state import SupportWorkflowState

MAX_INVESTIGATION_STEPS = 6
MAX_CLARIFICATION_ROUNDS = 2
RETRYABLE_READ_TOOLS = frozenset({"get_shipping_status", "get_payment_status"})
MAX_READ_TOOL_RETRIES = 3
READ_TOOL_BASE_BACKOFF_SECONDS = 0.05

_TOOL_BY_NAME = {tool.name: tool for tool in SUPPORT_TOOLS}
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)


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


def _as_action_value(action: Any) -> str:
    if isinstance(action, ResolutionAction):
        return action.value
    return str(action)


def _as_validation_dict(validation: Any) -> dict[str, Any] | None:
    if validation is None:
        return None
    if isinstance(validation, ValidationOutcome):
        return validation.model_dump(mode="json")
    if isinstance(validation, dict):
        return validation
    return None


async def _log_run_event(
    db: AsyncSession,
    state: SupportWorkflowState,
    *,
    actor: str,
    event_type: str,
    payload: dict[str, Any],
    commit: bool = True,
) -> None:
    run_id = _try_parse_uuid(state.get("run_id"))
    if run_id is None:
        return
    await record_audit_event(
        db,
        actor=actor,
        event_type=event_type,
        run_id=run_id,
        payload=payload,
        commit=commit,
    )


async def _invoke_tool_with_backoff(
    tool_name: str,
    tool_fn: Any,
    tool_args: dict[str, Any],
    config: RunnableConfig,
) -> tuple[dict[str, Any], int]:
    """Invoke a read-only tool with bounded exponential backoff on transient failures."""
    configurable = config.get("configurable") or {}
    base_backoff = float(
        configurable.get("retry_backoff_seconds", READ_TOOL_BASE_BACKOFF_SECONDS)
    )
    max_retries = MAX_READ_TOOL_RETRIES if tool_name in RETRYABLE_READ_TOOLS else 0

    last_result: dict[str, Any] = {
        "success": False,
        "error_code": "TOOL_ERROR",
        "retryable": False,
        "message": "Tool invocation did not complete",
    }

    for attempt in range(max_retries + 1):
        try:
            raw_result = await tool_fn.ainvoke(tool_args, config=config)
            last_result = (
                dict(raw_result)
                if isinstance(raw_result, dict)
                else {"success": True, "data": raw_result}
            )
        except (httpx.TransportError, httpx.TimeoutException) as exc:
            last_result = {
                "success": False,
                "error_code": "TRANSIENT_TRANSPORT_ERROR",
                "retryable": True,
                "message": str(exc),
            }

        should_retry = (
            tool_name in RETRYABLE_READ_TOOLS
            and last_result.get("success") is False
            and last_result.get("retryable") is True
            and attempt < max_retries
        )
        if not should_retry:
            return last_result, attempt + 1

        delay = base_backoff * (2**attempt)
        if delay > 0:
            await asyncio.sleep(delay)

    return last_result, max_retries + 1


def build_shared_workflow_nodes(chat_model: BaseChatModel) -> dict[str, Any]:
    """Build Step 5 safety, approval, execution, ticket, and reply nodes shared across graphs."""

    async def validate_proposal(
        state: SupportWorkflowState, config: RunnableConfig
    ) -> dict[str, Any]:
        db, customer_id = _extract_runtime(config)
        proposal = state.get("proposal")
        if proposal is None:
            outcome = ValidationOutcome(
                is_valid=False,
                override_action=ResolutionAction.ESCALATE,
                reason_code="MISSING_PROPOSAL",
                verified_amount_minor=None,
            )
            await _log_run_event(
                db,
                state,
                actor="validator",
                event_type="escalation_triggered",
                payload={"reason_code": "MISSING_PROPOSAL"},
                commit=True,
            )
            return {
                "validation_outcome": outcome,
                "final_action": ResolutionAction.ESCALATE,
            }

        if isinstance(proposal, dict):
            proposal = ResolutionProposal.model_validate(proposal)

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
        if final_action == ResolutionAction.ESCALATE:
            await _log_run_event(
                db,
                state,
                actor="validator",
                event_type="escalation_triggered",
                payload={"reason_code": outcome.reason_code, "reason": proposal.reason},
                commit=True,
            )

        return {
            "verified_facts": verified_facts,
            "validation_outcome": outcome,
            "final_action": final_action,
        }

    def route_after_validate(state: SupportWorkflowState) -> str:
        final_action_val = _as_action_value(state.get("final_action"))
        if final_action_val == ResolutionAction.REQUEST_REFUND_APPROVAL.value:
            return "create_approval_request"
        if (
            final_action_val == ResolutionAction.ASK_CLARIFICATION.value
            and state.get("clarification_rounds", 0) < MAX_CLARIFICATION_ROUNDS
        ):
            return "request_clarification"
        return "generate_response"

    async def request_clarification(
        state: SupportWorkflowState, config: RunnableConfig
    ) -> dict[str, Any]:
        db, _ = _extract_runtime(config)
        run_id = _try_parse_uuid(state.get("run_id"))
        ticket_id = _try_parse_uuid(state.get("ticket_id"))
        proposal = state.get("proposal")
        if isinstance(proposal, dict):
            proposal = ResolutionProposal.model_validate(proposal)

        missing_info = list(proposal.missing_information) if proposal else []
        missing_label = ", ".join(missing_info) if missing_info else "additional details"
        clarification_prompt = (
            f"To continue with your request, please provide: {missing_label}."
        )
        verified_facts = dict(state.get("verified_facts") or {})
        if proposal is not None:
            verified_facts["proposal_snapshot"] = proposal.model_dump(mode="json")
        val_dict = _as_validation_dict(state.get("validation_outcome"))
        if val_dict is not None:
            verified_facts["validation_outcome"] = val_dict

        if run_id is not None:
            run_row = (
                await db.execute(select(WorkflowRun).where(WorkflowRun.id == run_id))
            ).scalar_one_or_none()
            if run_row is not None:
                run_row.status = "needs_clarification"
                run_row.category = state.get("category")
                run_row.final_action = ResolutionAction.ASK_CLARIFICATION.value
                run_row.customer_message = clarification_prompt
                run_row.verified_facts = verified_facts
        if ticket_id is not None:
            ticket_row = (
                await db.execute(select(Ticket).where(Ticket.id == ticket_id))
            ).scalar_one_or_none()
            if ticket_row is not None:
                ticket_row.status = "in_progress"

        await _log_run_event(
            db,
            state,
            actor="workflow",
            event_type="clarification_requested",
            payload={
                "ticket_id": state["ticket_id"],
                "missing_information": missing_info,
                "prompt": clarification_prompt,
            },
            commit=False,
        )
        await db.commit()

        return {
            "clarification_message": clarification_prompt,
            "customer_reply": clarification_prompt,
        }

    def wait_for_clarification(state: SupportWorkflowState) -> dict[str, Any]:
        """Side-effect-free pause node; resumes when the customer replies via /runs/{id}/messages."""
        resume_payload = interrupt(
            {
                "type": "clarification",
                "prompt": state.get("clarification_message")
                or "Please provide additional details to continue.",
            }
        )
        customer_text = ""
        provided_order_id: str | None = state.get("order_id")
        if isinstance(resume_payload, dict):
            customer_text = str(resume_payload.get("message") or "").strip()
            raw_order = resume_payload.get("order_id")
            if raw_order:
                provided_order_id = str(raw_order)
        elif isinstance(resume_payload, str):
            customer_text = resume_payload.strip()

        if provided_order_id is None and customer_text:
            match = _UUID_RE.search(customer_text)
            if match:
                provided_order_id = match.group(0)

        updated_description = (
            f"{state['ticket_description']}\n\nCustomer clarification: {customer_text}"
            if customer_text
            else state["ticket_description"]
        )
        return {
            "messages": [HumanMessage(content=customer_text or "Clarification provided.")],
            "ticket_description": updated_description,
            "order_id": provided_order_id,
            "clarification_rounds": state.get("clarification_rounds", 0) + 1,
            "investigation_steps": 0,
        }

    async def create_approval_request(
        state: SupportWorkflowState, config: RunnableConfig
    ) -> dict[str, Any]:
        db, customer_id = _extract_runtime(config)
        run_id = uuid.UUID(state["run_id"])
        ticket_id = uuid.UUID(state["ticket_id"])
        proposal = state.get("proposal")
        if isinstance(proposal, dict):
            proposal = ResolutionProposal.model_validate(proposal)
        validation = _as_validation_dict(state.get("validation_outcome")) or {}
        verified_facts = dict(state.get("verified_facts") or {})
        if proposal is not None:
            verified_facts["proposal_snapshot"] = proposal.model_dump(mode="json")
        if validation:
            verified_facts["validation_outcome"] = validation

        order_id = (
            proposal.order_id
            if proposal is not None and proposal.order_id is not None
            else _try_parse_uuid(state.get("order_id"))
        )
        elig_fact = verified_facts.get("refund_eligibility_validation") or {}
        amount_minor = validation.get("verified_amount_minor")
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

        await _log_run_event(
            db,
            state,
            actor="workflow",
            event_type="proposal_created",
            payload={
                "proposal_id": str(action_proposal.id),
                "approval_id": str(approval.id),
                "order_id": str(order_id) if order_id else None,
                "amount_minor": amount_minor,
                "currency": currency,
                "policy_citations": policy_citations,
            },
            commit=False,
        )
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

    async def execute_refund(
        state: SupportWorkflowState, config: RunnableConfig
    ) -> dict[str, Any]:
        """Execute approved refund via 3-phase safe pattern without updating tickets."""
        db, _ = _extract_runtime(config)
        configurable = config.get("configurable") or {}
        payment_client = _extract_payment_client(config)
        timeout_seconds = float(
            configurable.get("payment_timeout_seconds", DEFAULT_PAYMENT_TIMEOUT_SECONDS)
        )

        proposal_id = uuid.UUID(str(state["proposal_id"]))
        approval_id = uuid.UUID(str(state["approval_id"]))
        verified_facts = dict(state.get("verified_facts") or {})

        approval_row = (
            await db.execute(select(Approval).where(Approval.id == approval_id))
        ).scalar_one_or_none()
        decision = approval_row.decision if approval_row is not None else None
        decision_reason = (
            approval_row.decision_reason if approval_row is not None else None
        )
        reviewer_actor = (
            approval_row.reviewer_id
            if approval_row is not None and approval_row.reviewer_id
            else "system"
        )
        await db.commit()

        if decision == "rejected":
            proposal_row = (
                await db.execute(
                    select(ActionProposal).where(ActionProposal.id == proposal_id)
                )
            ).scalar_one_or_none()
            if proposal_row is not None:
                proposal_row.status = "rejected"
            reason_text = (
                decision_reason or "Refund request was rejected by a human reviewer."
            )
            verified_facts["execution_outcome"] = {
                "status": "rejected",
                "reason": reason_text,
            }
            await _log_run_event(
                db,
                state,
                actor=reviewer_actor,
                event_type="provider_response",
                payload={"status": "rejected", "proposal_id": str(proposal_id)},
                commit=False,
            )
            await db.commit()
            return {
                "execution_status": "rejected",
                "execution_error": reason_text,
                "refund_operation_id": None,
                "pending_ticket_status": "closed",
                "pending_run_status": "completed",
                "pending_final_action": "refund_rejected",
                "verified_facts": verified_facts,
            }

        try:
            refund_op = await execute_approved_refund(
                db,
                proposal_id=proposal_id,
                approval_id=approval_id,
                http_client=payment_client,
                timeout_seconds=timeout_seconds,
                actor=reviewer_actor,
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
            verified_facts["execution_outcome"] = {
                "status": "expired",
                "reason": str(exc),
            }
            await _log_run_event(
                db,
                state,
                actor="validator",
                event_type="escalation_triggered",
                payload={
                    "proposal_id": str(proposal_id),
                    "reason": str(exc),
                    "status": "expired",
                },
                commit=False,
            )
            await db.commit()
            return {
                "execution_status": "expired",
                "execution_error": str(exc),
                "refund_operation_id": None,
                "pending_ticket_status": "escalated",
                "pending_run_status": "escalated",
                "pending_final_action": "refund_blocked",
                "verified_facts": verified_facts,
            }

        status_map = {
            "succeeded": ("executed", "resolved", "completed", "refund_executed"),
            "submitted": ("approved", "in_progress", "completed", "refund_processing"),
            "processing": ("approved", "in_progress", "completed", "refund_processing"),
            "pending_reconciliation": (
                "approved",
                "escalated",
                "escalated",
                "refund_pending_reconciliation",
            ),
            "failed": ("failed", "escalated", "failed", "refund_failed"),
        }
        proposal_status, ticket_status, run_status, final_action_label = status_map.get(
            refund_op.status,
            ("approved", "escalated", "escalated", "refund_pending_reconciliation"),
        )

        proposal_row = (
            await db.execute(
                select(ActionProposal).where(ActionProposal.id == proposal_id)
            )
        ).scalar_one_or_none()
        if proposal_row is not None:
            proposal_row.status = proposal_status

        verified_facts["execution_outcome"] = {
            "status": refund_op.status,
            "refund_operation_id": str(refund_op.id),
            "provider_refund_id": refund_op.provider_refund_id,
            "amount_minor": refund_op.amount_minor,
            "currency": refund_op.currency,
            "error": refund_op.last_error,
        }
        await _log_run_event(
            db,
            state,
            actor="payment_gateway",
            event_type="provider_response",
            payload={
                "proposal_id": str(proposal_id),
                "refund_operation_id": str(refund_op.id),
                "status": refund_op.status,
                "error": refund_op.last_error,
            },
            commit=False,
        )
        await db.commit()

        return {
            "execution_status": refund_op.status,
            "execution_error": refund_op.last_error,
            "refund_operation_id": str(refund_op.id),
            "pending_ticket_status": ticket_status,
            "pending_run_status": run_status,
            "pending_final_action": final_action_label,
            "verified_facts": verified_facts,
        }

    async def update_ticket(
        state: SupportWorkflowState, config: RunnableConfig
    ) -> dict[str, Any]:
        """Update ticket and workflow_run statuses separately so retries never replay payment."""
        db, _ = _extract_runtime(config)
        configurable = config.get("configurable") or {}
        ticket_id = uuid.UUID(str(state["ticket_id"]))
        run_id = uuid.UUID(str(state["run_id"]))
        ticket_status = state.get("pending_ticket_status") or "escalated"
        run_status = state.get("pending_run_status") or "completed"
        final_action_label = state.get("pending_final_action") or "refund_processed"
        verified_facts = dict(state.get("verified_facts") or {})

        hook = configurable.get("ticket_update_hook")
        if callable(hook):
            maybe_coro = hook(ticket_id=ticket_id, status=ticket_status)
            if asyncio.iscoroutine(maybe_coro):
                await maybe_coro

        ticket_row = (
            await db.execute(select(Ticket).where(Ticket.id == ticket_id))
        ).scalar_one_or_none()
        if ticket_row is not None:
            ticket_row.status = ticket_status

        run_row = (
            await db.execute(select(WorkflowRun).where(WorkflowRun.id == run_id))
        ).scalar_one_or_none()
        if run_row is not None:
            run_row.status = run_status
            run_row.final_action = final_action_label
            run_row.verified_facts = verified_facts

        await _log_run_event(
            db,
            state,
            actor="workflow",
            event_type="ticket_updated",
            payload={
                "ticket_id": str(ticket_id),
                "ticket_status": ticket_status,
                "run_status": run_status,
                "execution_status": state.get("execution_status"),
            },
            commit=False,
        )
        if ticket_status == "escalated":
            await _log_run_event(
                db,
                state,
                actor="workflow",
                event_type="escalation_triggered",
                payload={
                    "ticket_id": str(ticket_id),
                    "reason": state.get("execution_error") or state.get("execution_status"),
                },
                commit=False,
            )
        await db.commit()
        return {}

    async def generate_response(
        state: SupportWorkflowState, config: RunnableConfig
    ) -> dict[str, Any]:
        validation = state.get("validation_outcome")
        final_action_value = _as_action_value(
            state.get("final_action") or ResolutionAction.ESCALATE
        )
        verified_facts = state.get("verified_facts") or {}
        execution_status = state.get("execution_status")

        if execution_status in ("succeeded", "executed"):
            system_instruction = (
                "Write a concise, helpful reply to the customer confirming that their "
                "approved refund has succeeded using strictly the exact details in "
                "verified_facts.execution_outcome. Never invent facts or reveal another "
                "customer's data."
            )
        elif execution_status in ("processing", "submitted"):
            system_instruction = (
                "Write a concise, helpful reply to the customer stating that their "
                "approved refund has been submitted and is currently processing. "
                "Do NOT claim the refund has already completed or settled."
            )
        elif execution_status == "pending_reconciliation":
            system_instruction = (
                "Write a concise, helpful reply to the customer explaining that their "
                "refund status is pending verification/reconciliation with the payment "
                "provider and has been flagged for specialist follow-up. "
                "NEVER claim the refund succeeded or failed, and NEVER promise a second refund."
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
                "refund could not be completed (expired, ineligible, or failed) and "
                "has been escalated for further review, grounded strictly in "
                "verified_facts.execution_outcome. NEVER claim a refund has been issued."
            )
        else:
            system_instruction = (
                "Write a concise, helpful reply to the customer grounded strictly in "
                "verified_facts and validation_outcome. Never invent facts, never reveal "
                "another customer's data, and NEVER claim a refund has already been executed."
            )

        prompt = [
            SystemMessage(content=system_instruction),
            HumanMessage(
                content=json.dumps(
                    {
                        "final_action": final_action_value,
                        "execution_status": execution_status,
                        "validation_outcome": _as_validation_dict(validation),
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
                    select(WorkflowRun).where(
                        WorkflowRun.id == uuid.UUID(str(raw_run_id))
                    )
                )
            ).scalar_one_or_none()
            if run_row is not None:
                run_row.customer_message = reply_text
                run_row.verified_facts = verified_facts
                await db.commit()

        return {"customer_reply": reply_text}

    return {
        "validate_proposal": validate_proposal,
        "route_after_validate": route_after_validate,
        "request_clarification": request_clarification,
        "wait_for_clarification": wait_for_clarification,
        "create_approval_request": create_approval_request,
        "wait_for_approval": wait_for_approval,
        "execute_refund": execute_refund,
        "update_ticket": update_ticket,
        "generate_response": generate_response,
    }


def wire_shared_post_validation(
    graph: StateGraph,
    nodes: dict[str, Any],
    *,
    clarification_return_node: str = "classify_complaint",
) -> None:
    """Register shared Step 5 nodes and edges starting at validate_proposal."""
    graph.add_node("validate_proposal", nodes["validate_proposal"])
    graph.add_node("request_clarification", nodes["request_clarification"])
    graph.add_node("wait_for_clarification", nodes["wait_for_clarification"])
    graph.add_node("create_approval_request", nodes["create_approval_request"])
    graph.add_node("wait_for_approval", nodes["wait_for_approval"])
    graph.add_node("execute_refund", nodes["execute_refund"])
    graph.add_node(
        "update_ticket",
        nodes["update_ticket"],
        retry_policy=RetryPolicy(
            initial_interval=0.05,
            backoff_factor=2.0,
            max_attempts=3,
            jitter=False,
            retry_on=Exception,
        ),
    )
    graph.add_node("generate_response", nodes["generate_response"])

    graph.add_conditional_edges(
        "validate_proposal",
        nodes["route_after_validate"],
        {
            "create_approval_request": "create_approval_request",
            "request_clarification": "request_clarification",
            "generate_response": "generate_response",
        },
    )
    graph.add_edge("request_clarification", "wait_for_clarification")
    graph.add_edge("wait_for_clarification", clarification_return_node)
    graph.add_edge("create_approval_request", "wait_for_approval")
    graph.add_edge("wait_for_approval", "execute_refund")
    graph.add_edge("execute_refund", "update_ticket")
    graph.add_edge("update_ticket", "generate_response")
    graph.add_edge("generate_response", END)


def build_single_agent_graph(
    chat_model: BaseChatModel,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    """Build and compile the baseline single-agent support resolution LangGraph."""
    model_with_tools = chat_model.bind_tools(SUPPORT_TOOLS)
    structured_model = chat_model.with_structured_output(ResolutionProposal)
    shared_nodes = build_shared_workflow_nodes(chat_model)

    async def classify_complaint(
        state: SupportWorkflowState, config: RunnableConfig
    ) -> dict[str, Any]:
        db, _ = _extract_runtime(config)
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

        await _log_run_event(
            db,
            state,
            actor="workflow",
            event_type="ticket_classified",
            payload={
                "ticket_id": state["ticket_id"],
                "order_id": state.get("order_id"),
                "category": category,
                "workflow_mode": "single",
            },
            commit=True,
        )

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
            "workflow_mode": "single",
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

        db, _ = _extract_runtime(config)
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
                attempts = 1
            else:
                tool_result, attempts = await _invoke_tool_with_backoff(
                    tool_name, tool_fn, tool_args, config
                )

            if attempts > 1:
                await _log_run_event(
                    db,
                    state,
                    actor="workflow",
                    event_type="tool_retried",
                    payload={
                        "tool": tool_name,
                        "attempts": attempts,
                        "success": bool(tool_result.get("success")),
                    },
                    commit=True,
                )

            verified_facts[tool_name] = tool_result
            tool_history.append(
                {
                    "tool": tool_name,
                    "args": tool_args,
                    "result": tool_result,
                    "attempts": attempts,
                }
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

    graph = StateGraph(SupportWorkflowState)
    graph.add_node("classify_complaint", classify_complaint)
    graph.add_node("investigate", investigate)
    graph.add_node("propose_resolution", propose_resolution)
    wire_shared_post_validation(
        graph, shared_nodes, clarification_return_node="classify_complaint"
    )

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

    return graph.compile(checkpointer=checkpointer)


build_support_graph = build_single_agent_graph
