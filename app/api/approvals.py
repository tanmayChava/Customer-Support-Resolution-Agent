import uuid

import httpx
from fastapi import APIRouter, Depends
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Command
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.routes import get_payment_client
from app.api.runs import get_chat_model, get_workflow_checkpointer
from app.auth.reviewer import ReviewerPrincipal, get_authenticated_reviewer
from app.db.session import get_db
from app.models.order import Order
from app.models.refund_operation import RefundOperation
from app.models.ticket import Ticket
from app.models.workflow import ActionProposal, Approval, WorkflowRun
from app.schemas.workflow import (
    ApprovalDecisionRequest,
    ApprovalDecisionResponse,
    ApprovalQueueItem,
)
from app.services.approvals import record_reviewer_decision
from app.services.exceptions import NotFoundError
from app.workflows.graph import build_support_graph

router = APIRouter()


def _parse_optional_uuid(raw: object) -> uuid.UUID | None:
    if raw is None:
        return None
    try:
        return uuid.UUID(str(raw))
    except ValueError:
        return None


@router.get("/approvals", response_model=list[ApprovalQueueItem])
async def list_pending_approvals(
    _reviewer: ReviewerPrincipal = Depends(get_authenticated_reviewer),
    db: AsyncSession = Depends(get_db),
) -> list[ApprovalQueueItem]:
    """List pending approval requests for human reviewers with full context."""
    rows = (
        await db.execute(
            select(Approval, ActionProposal, WorkflowRun, Ticket)
            .join(ActionProposal, Approval.proposal_id == ActionProposal.id)
            .join(WorkflowRun, ActionProposal.run_id == WorkflowRun.id)
            .join(Ticket, WorkflowRun.ticket_id == Ticket.id)
            .where(Approval.decision == "pending")
            .order_by(Approval.created_at.asc())
        )
    ).all()

    order_ids: set[uuid.UUID] = set()
    for _, proposal, _, ticket in rows:
        payload_order_id = _parse_optional_uuid((proposal.payload or {}).get("order_id"))
        resolved = payload_order_id or ticket.order_id
        if resolved is not None:
            order_ids.add(resolved)

    order_numbers: dict[uuid.UUID, str] = {}
    if order_ids:
        order_rows = (
            await db.execute(
                select(Order.id, Order.order_number).where(Order.id.in_(order_ids))
            )
        ).all()
        order_numbers = {row.id: row.order_number for row in order_rows}

    items: list[ApprovalQueueItem] = []
    for approval, proposal, workflow_run, ticket in rows:
        payload = proposal.payload or {}
        order_id = _parse_optional_uuid(payload.get("order_id")) or ticket.order_id
        evidence = payload.get("verified_facts")
        if not isinstance(evidence, dict):
            evidence = dict(workflow_run.verified_facts or {})

        items.append(
            ApprovalQueueItem(
                approval_id=approval.id,
                proposal_id=proposal.id,
                run_id=workflow_run.id,
                ticket_id=ticket.id,
                customer_id=workflow_run.customer_id,
                order_id=order_id,
                order_number=order_numbers.get(order_id) if order_id else None,
                amount_minor=payload.get("amount_minor"),
                currency=payload.get("currency"),
                reason=payload.get("reason"),
                decision=approval.decision,
                proposal_status=proposal.status,
                evidence=evidence,
                evidence_refs=list(payload.get("evidence_refs") or []),
                policy_citations=list(payload.get("policy_citations") or []),
                expires_at=approval.expires_at,
                created_at=approval.created_at,
            )
        )

    return items


@router.post(
    "/approvals/{approval_id}/decision",
    response_model=ApprovalDecisionResponse,
)
async def decide_approval(
    approval_id: uuid.UUID,
    body: ApprovalDecisionRequest,
    reviewer: ReviewerPrincipal = Depends(get_authenticated_reviewer),
    db: AsyncSession = Depends(get_db),
    chat_model: BaseChatModel = Depends(get_chat_model),
    payment_client: httpx.AsyncClient | None = Depends(get_payment_client),
    checkpointer: BaseCheckpointSaver = Depends(get_workflow_checkpointer),
) -> ApprovalDecisionResponse:
    """Persist reviewer decision in PostgreSQL and resume the exact LangGraph thread."""
    approval = await record_reviewer_decision(
        db,
        approval_id=approval_id,
        reviewer_id=reviewer.reviewer_id,
        decision=body.decision,
        reason=body.reason,
    )

    row = (
        await db.execute(
            select(ActionProposal, WorkflowRun, Ticket)
            .join(WorkflowRun, ActionProposal.run_id == WorkflowRun.id)
            .join(Ticket, WorkflowRun.ticket_id == Ticket.id)
            .where(ActionProposal.id == approval.proposal_id)
        )
    ).first()
    if row is None:
        raise NotFoundError(f"Proposal {approval.proposal_id} not found")

    proposal, workflow_run, ticket = row
    graph = build_support_graph(chat_model, checkpointer=checkpointer)
    resume_config = {
        "recursion_limit": 25,
        "configurable": {
            "thread_id": workflow_run.thread_id,
            "db": db,
            "authenticated_customer_id": workflow_run.customer_id,
            **(
                {"payment_client": payment_client}
                if payment_client is not None
                else {}
            ),
        },
    }

    final_state = await graph.ainvoke(
        Command(
            resume={
                "approval_id": str(approval.id),
                "decision": approval.decision,
            }
        ),
        config=resume_config,
    )

    await db.refresh(approval)
    await db.refresh(proposal)
    await db.refresh(workflow_run)
    await db.refresh(ticket)

    refund_op_id = (
        await db.execute(
            select(RefundOperation.id)
            .where(RefundOperation.proposal_id == proposal.id)
            .order_by(RefundOperation.created_at.desc())
        )
    ).scalars().first()

    return ApprovalDecisionResponse(
        approval_id=approval.id,
        proposal_id=proposal.id,
        run_id=workflow_run.id,
        thread_id=workflow_run.thread_id,
        decision=approval.decision,
        proposal_status=proposal.status,
        run_status=workflow_run.status,
        ticket_status=ticket.status,
        reviewer_id=approval.reviewer_id or reviewer.reviewer_id,
        decided_at=approval.decided_at or approval.updated_at,
        refund_operation_id=refund_op_id,
        customer_message=final_state.get("customer_reply")
        or workflow_run.customer_message,
        error_detail=final_state.get("execution_error"),
    )
