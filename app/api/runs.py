import uuid
from collections.abc import AsyncGenerator

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, status
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_groq import ChatGroq
from langgraph.checkpoint.base import BaseCheckpointSaver
from pydantic import SecretStr
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.routes import get_payment_client
from app.auth.dependencies import get_authenticated_customer_id
from app.config import get_settings
from app.db.checkpointer import get_checkpointer
from app.db.session import get_db
from app.models.audit import AuditEvent
from app.models.refund_operation import RefundOperation
from app.models.ticket import Ticket
from app.models.workflow import ActionProposal, Approval, WorkflowRun
from app.schemas.workflow import (
    AuditEventResponse,
    ResolutionAction,
    ResolutionProposal,
    RunAcceptedResponse,
    RunMessageRequest,
    RunResponse,
    ValidationOutcome,
)
from app.services.audit import record_audit_event
from app.services.exceptions import ConflictError, ForbiddenError, NotFoundError
from app.services.runner import launch_workflow_run, resume_clarification_run

router = APIRouter()


async def get_chat_model() -> BaseChatModel:
    """Dependency providing the configured Groq chat model (overridable in tests)."""
    settings = get_settings()
    if not settings.GROQ_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="GROQ_API_KEY is not configured.",
        )
    return ChatGroq(
        api_key=SecretStr(settings.GROQ_API_KEY),
        model=settings.GROQ_MODEL,
        temperature=0,
    )


async def get_tool_http_client() -> AsyncGenerator[httpx.AsyncClient | None, None]:
    """Optional httpx client hook for shipping tool calls in tests."""
    yield None


def get_workflow_checkpointer(request: Request) -> BaseCheckpointSaver:
    """Return the app-scoped LangGraph checkpointer (overridable in tests)."""
    return get_checkpointer(request)


def _coerce_resolution_action(raw: str | None) -> ResolutionAction:
    if raw is None:
        return ResolutionAction.ESCALATE
    try:
        return ResolutionAction(raw)
    except ValueError:
        if raw.startswith("refund_"):
            return ResolutionAction.REQUEST_REFUND_APPROVAL
        return ResolutionAction.ESCALATE


@router.post(
    "/tickets/{ticket_id}/runs",
    response_model=RunAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def create_ticket_run(
    ticket_id: uuid.UUID,
    customer_id: uuid.UUID = Depends(get_authenticated_customer_id),
    db: AsyncSession = Depends(get_db),
    chat_model: BaseChatModel = Depends(get_chat_model),
    http_client: httpx.AsyncClient | None = Depends(get_tool_http_client),
    payment_client: httpx.AsyncClient | None = Depends(get_payment_client),
    checkpointer: BaseCheckpointSaver = Depends(get_workflow_checkpointer),
) -> RunAcceptedResponse:
    """Persist a workflow_runs row, start execution asynchronously, and return 202 Accepted."""
    result = await db.execute(select(Ticket).where(Ticket.id == ticket_id))
    ticket = result.scalar_one_or_none()
    if ticket is None:
        raise NotFoundError(f"Ticket {ticket_id} not found")
    if ticket.customer_id != customer_id:
        raise ForbiddenError("You do not have access to this ticket")

    run_id = uuid.uuid4()
    thread_id = f"run-{run_id}"
    workflow_run = WorkflowRun(
        id=run_id,
        ticket_id=ticket.id,
        customer_id=customer_id,
        thread_id=thread_id,
        status="running",
    )
    db.add(workflow_run)
    await db.commit()
    await db.refresh(workflow_run)

    initial_state = {
        "run_id": str(workflow_run.id),
        "ticket_id": str(ticket.id),
        "ticket_subject": ticket.subject,
        "ticket_description": ticket.description,
        "order_id": str(ticket.order_id) if ticket.order_id else None,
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
    }

    launch_workflow_run(
        run_id=workflow_run.id,
        thread_id=thread_id,
        customer_id=customer_id,
        initial_state=initial_state,
        chat_model=chat_model,
        checkpointer=checkpointer,
        http_client=http_client,
        payment_client=payment_client,
    )

    return RunAcceptedResponse(
        run_id=workflow_run.id,
        ticket_id=ticket.id,
        thread_id=thread_id,
        status="running",
    )


@router.get("/runs/{run_id}", response_model=RunResponse)
async def get_run(
    run_id: uuid.UUID,
    customer_id: uuid.UUID = Depends(get_authenticated_customer_id),
    db: AsyncSession = Depends(get_db),
) -> RunResponse:
    """Return current run status, proposal details, and verified outcome for the owner."""
    workflow_run = (
        await db.execute(select(WorkflowRun).where(WorkflowRun.id == run_id))
    ).scalar_one_or_none()
    if workflow_run is None:
        raise NotFoundError(f"Workflow run {run_id} not found")
    if workflow_run.customer_id != customer_id:
        raise ForbiddenError("You do not have access to this workflow run")

    action_proposal = (
        await db.execute(
            select(ActionProposal)
            .where(ActionProposal.run_id == workflow_run.id)
            .order_by(ActionProposal.created_at.desc())
        )
    ).scalars().first()

    approval = None
    refund_op_id: uuid.UUID | None = None
    refund_op_status: str | None = None
    provider_ref: str | None = None
    proposal_model: ResolutionProposal | None = None
    policy_citations: list[str] = []

    if action_proposal is not None:
        approval = (
            await db.execute(
                select(Approval)
                .where(Approval.proposal_id == action_proposal.id)
                .order_by(Approval.created_at.desc())
            )
        ).scalars().first()

        refund_op = (
            await db.execute(
                select(RefundOperation)
                .where(RefundOperation.proposal_id == action_proposal.id)
                .order_by(RefundOperation.created_at.desc())
            )
        ).scalars().first()
        if refund_op is not None:
            refund_op_id = refund_op.id
            refund_op_status = refund_op.status
            provider_ref = refund_op.provider_refund_id

        payload = action_proposal.payload or {}
        policy_citations = list(payload.get("policy_citations") or [])
        raw_order_id = payload.get("order_id")
        try:
            proposal_model = ResolutionProposal(
                action=_coerce_resolution_action(payload.get("action")),
                order_id=uuid.UUID(str(raw_order_id)) if raw_order_id else None,
                amount_minor=payload.get("amount_minor"),
                currency=payload.get("currency"),
                reason=str(payload.get("reason") or "Refund approval proposal"),
                evidence_refs=list(payload.get("evidence_refs") or []),
                missing_information=[],
            )
        except Exception:
            proposal_model = None

    verified_facts = dict(workflow_run.verified_facts or {})
    validation_model: ValidationOutcome | None = None
    raw_validation = verified_facts.get("validation_outcome")
    if isinstance(raw_validation, dict):
        try:
            validation_model = ValidationOutcome.model_validate(raw_validation)
        except Exception:
            validation_model = None

    if isinstance(verified_facts.get("proposal_snapshot"), dict):
        try:
            proposal_model = ResolutionProposal.model_validate(
                verified_facts["proposal_snapshot"]
            )
        except Exception:
            pass

    return RunResponse(
        run_id=workflow_run.id,
        ticket_id=workflow_run.ticket_id,
        thread_id=workflow_run.thread_id,
        action=_coerce_resolution_action(workflow_run.final_action),
        status=workflow_run.status,
        requires_human_approval=(workflow_run.status == "awaiting_approval"),
        proposal=proposal_model,
        validation=validation_model,
        proposal_id=action_proposal.id if action_proposal is not None else None,
        approval_id=approval.id if approval is not None else None,
        approval_status=approval.decision if approval is not None else None,
        customer_message=workflow_run.customer_message,
        verified_facts=verified_facts,
        policy_citations=policy_citations,
        refund_operation_id=refund_op_id,
        refund_operation_status=refund_op_status,
        provider_reference=provider_ref,
    )


@router.get("/runs/{run_id}/events", response_model=list[AuditEventResponse])
async def get_run_events(
    run_id: uuid.UUID,
    customer_id: uuid.UUID = Depends(get_authenticated_customer_id),
    db: AsyncSession = Depends(get_db),
) -> list[AuditEventResponse]:
    """Return the redacted audit_events timeline for a customer-owned workflow run."""
    workflow_run = (
        await db.execute(select(WorkflowRun).where(WorkflowRun.id == run_id))
    ).scalar_one_or_none()
    if workflow_run is None:
        raise NotFoundError(f"Workflow run {run_id} not found")
    if workflow_run.customer_id != customer_id:
        raise ForbiddenError("You do not have access to this workflow run")

    events = (
        await db.execute(
            select(AuditEvent)
            .where(AuditEvent.run_id == workflow_run.id)
            .order_by(AuditEvent.created_at.asc())
        )
    ).scalars().all()
    return [AuditEventResponse.model_validate(event) for event in events]


@router.post(
    "/runs/{run_id}/messages",
    response_model=RunAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def post_run_message(
    run_id: uuid.UUID,
    body: RunMessageRequest,
    customer_id: uuid.UUID = Depends(get_authenticated_customer_id),
    db: AsyncSession = Depends(get_db),
    chat_model: BaseChatModel = Depends(get_chat_model),
    http_client: httpx.AsyncClient | None = Depends(get_tool_http_client),
    payment_client: httpx.AsyncClient | None = Depends(get_payment_client),
    checkpointer: BaseCheckpointSaver = Depends(get_workflow_checkpointer),
) -> RunAcceptedResponse:
    """Resume a clarification-paused workflow run with the customer's reply."""
    workflow_run = (
        await db.execute(select(WorkflowRun).where(WorkflowRun.id == run_id))
    ).scalar_one_or_none()
    if workflow_run is None:
        raise NotFoundError(f"Workflow run {run_id} not found")
    if workflow_run.customer_id != customer_id:
        raise ForbiddenError("You do not have access to this workflow run")
    if workflow_run.status != "needs_clarification":
        raise ConflictError(
            f"Run {run_id} is not awaiting clarification (status={workflow_run.status})"
        )

    workflow_run.status = "running"
    await record_audit_event(
        db,
        actor=f"customer:{customer_id}",
        event_type="customer_clarification_received",
        run_id=workflow_run.id,
        payload={
            "message": body.message,
            "order_id": str(body.order_id) if body.order_id else None,
        },
        commit=False,
    )
    await db.commit()

    resume_clarification_run(
        run_id=workflow_run.id,
        thread_id=workflow_run.thread_id,
        customer_id=customer_id,
        message=body.message,
        order_id=body.order_id,
        chat_model=chat_model,
        checkpointer=checkpointer,
        http_client=http_client,
        payment_client=payment_client,
    )

    return RunAcceptedResponse(
        run_id=workflow_run.id,
        ticket_id=workflow_run.ticket_id,
        thread_id=workflow_run.thread_id,
        status="running",
    )
