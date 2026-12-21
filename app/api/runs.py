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
from app.models.refund_operation import RefundOperation
from app.models.ticket import Ticket
from app.models.workflow import ActionProposal, Approval, WorkflowRun
from app.schemas.workflow import ResolutionAction, ResolutionProposal, RunResponse
from app.services.exceptions import ForbiddenError, NotFoundError
from app.workflows.graph import build_support_graph

router = APIRouter()

_ACTION_TO_RUN_STATUS: dict[ResolutionAction, str] = {
    ResolutionAction.REQUEST_REFUND_APPROVAL: "awaiting_approval",
    ResolutionAction.ANSWER_ONLY: "completed",
    ResolutionAction.ASK_CLARIFICATION: "needs_clarification",
    ResolutionAction.ESCALATE: "escalated",
}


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


@router.post("/tickets/{ticket_id}/runs", response_model=RunResponse)
async def create_ticket_run(
    ticket_id: uuid.UUID,
    customer_id: uuid.UUID = Depends(get_authenticated_customer_id),
    db: AsyncSession = Depends(get_db),
    chat_model: BaseChatModel = Depends(get_chat_model),
    http_client: httpx.AsyncClient | None = Depends(get_tool_http_client),
    payment_client: httpx.AsyncClient | None = Depends(get_payment_client),
    checkpointer: BaseCheckpointSaver = Depends(get_workflow_checkpointer),
) -> RunResponse:
    """Create a durable workflow_runs row and run the support graph to completion or interrupt."""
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

    graph = build_support_graph(chat_model, checkpointer=checkpointer)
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
        "execution_status": None,
        "execution_error": None,
        "refund_operation_id": None,
        "customer_reply": None,
    }
    config = {
        "recursion_limit": 25,
        "configurable": {
            "thread_id": thread_id,
            "db": db,
            "authenticated_customer_id": customer_id,
            **({"http_client": http_client} if http_client is not None else {}),
            **(
                {"payment_client": payment_client}
                if payment_client is not None
                else {}
            ),
        },
    }

    final_state = await graph.ainvoke(initial_state, config=config)
    interrupts = final_state.get("__interrupt__") or []

    if interrupts:
        interrupt_val = getattr(interrupts[0], "value", None)
        if not isinstance(interrupt_val, dict):
            interrupt_val = {}
        raw_approval_id = interrupt_val.get("approval_id") or final_state.get(
            "approval_id"
        )
        raw_proposal_id = interrupt_val.get("proposal_id") or final_state.get(
            "proposal_id"
        )
        approval_uuid = uuid.UUID(str(raw_approval_id)) if raw_approval_id else None
        proposal_uuid = uuid.UUID(str(raw_proposal_id)) if raw_proposal_id else None

        return RunResponse(
            run_id=workflow_run.id,
            ticket_id=ticket.id,
            thread_id=thread_id,
            action=ResolutionAction.REQUEST_REFUND_APPROVAL,
            status="awaiting_approval",
            requires_human_approval=True,
            proposal=final_state.get("proposal"),
            validation=final_state.get("validation_outcome"),
            proposal_id=proposal_uuid,
            approval_id=approval_uuid,
            approval_status="pending",
            customer_message=final_state.get("customer_reply"),
            verified_facts=final_state.get("verified_facts") or {},
            policy_citations=list(final_state.get("policy_citations") or []),
            refund_operation_id=None,
        )

    final_action: ResolutionAction = (
        final_state.get("final_action") or ResolutionAction.ESCALATE
    )
    run_status = _ACTION_TO_RUN_STATUS.get(final_action, "completed")
    workflow_run.status = run_status
    workflow_run.category = final_state.get("category")
    workflow_run.final_action = final_action.value
    workflow_run.customer_message = final_state.get("customer_reply")
    workflow_run.verified_facts = final_state.get("verified_facts") or {}
    await db.commit()

    return RunResponse(
        run_id=workflow_run.id,
        ticket_id=ticket.id,
        thread_id=thread_id,
        action=final_action,
        status=run_status,
        requires_human_approval=False,
        proposal=final_state.get("proposal"),
        validation=final_state.get("validation_outcome"),
        customer_message=final_state.get("customer_reply"),
        verified_facts=final_state.get("verified_facts") or {},
        policy_citations=list(final_state.get("policy_citations") or []),
        refund_operation_id=None,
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

        refund_op_id = (
            await db.execute(
                select(RefundOperation.id)
                .where(RefundOperation.proposal_id == action_proposal.id)
                .order_by(RefundOperation.created_at.desc())
            )
        ).scalars().first()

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

    return RunResponse(
        run_id=workflow_run.id,
        ticket_id=workflow_run.ticket_id,
        thread_id=workflow_run.thread_id,
        action=_coerce_resolution_action(workflow_run.final_action),
        status=workflow_run.status,
        requires_human_approval=(workflow_run.status == "awaiting_approval"),
        proposal=proposal_model,
        validation=None,
        proposal_id=action_proposal.id if action_proposal is not None else None,
        approval_id=approval.id if approval is not None else None,
        approval_status=approval.decision if approval is not None else None,
        customer_message=workflow_run.customer_message,
        verified_facts=dict(workflow_run.verified_facts or {}),
        policy_citations=policy_citations,
        refund_operation_id=refund_op_id,
    )
