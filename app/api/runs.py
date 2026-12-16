import uuid
from collections.abc import AsyncGenerator

import httpx
from fastapi import APIRouter, Depends, HTTPException, status
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_groq import ChatGroq
from pydantic import SecretStr
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.dependencies import get_authenticated_customer_id
from app.config import get_settings
from app.db.session import get_db
from app.models.ticket import Ticket
from app.schemas.workflow import ResolutionAction, RunResponse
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


@router.post("/tickets/{ticket_id}/runs", response_model=RunResponse)
async def create_ticket_run(
    ticket_id: uuid.UUID,
    customer_id: uuid.UUID = Depends(get_authenticated_customer_id),
    db: AsyncSession = Depends(get_db),
    chat_model: BaseChatModel = Depends(get_chat_model),
    http_client: httpx.AsyncClient | None = Depends(get_tool_http_client),
) -> RunResponse:
    """Synchronously run the single-agent support workflow for a customer-owned ticket."""
    result = await db.execute(select(Ticket).where(Ticket.id == ticket_id))
    ticket = result.scalar_one_or_none()
    if ticket is None:
        raise NotFoundError(f"Ticket {ticket_id} not found")
    if ticket.customer_id != customer_id:
        raise ForbiddenError("You do not have access to this ticket")

    graph = build_support_graph(chat_model)
    initial_state = {
        "ticket_id": str(ticket.id),
        "ticket_subject": ticket.subject,
        "ticket_description": ticket.description,
        "order_id": str(ticket.order_id) if ticket.order_id else None,
        "category": None,
        "messages": [],
        "investigation_steps": 0,
        "verified_facts": {},
        "proposal": None,
        "validation_outcome": None,
        "final_action": None,
        "customer_reply": None,
    }
    config = {
        "recursion_limit": 25,
        "configurable": {
            "db": db,
            "authenticated_customer_id": customer_id,
            **({"http_client": http_client} if http_client is not None else {}),
        },
    }

    final_state = await graph.ainvoke(initial_state, config=config)
    final_action: ResolutionAction = (
        final_state.get("final_action") or ResolutionAction.ESCALATE
    )

    return RunResponse(
        run_id=uuid.uuid4(),
        ticket_id=ticket.id,
        action=final_action,
        status=_ACTION_TO_RUN_STATUS.get(final_action, "completed"),
        requires_human_approval=(
            final_action == ResolutionAction.REQUEST_REFUND_APPROVAL
        ),
        proposal=final_state.get("proposal"),
        validation=final_state.get("validation_outcome"),
        customer_message=final_state.get("customer_reply"),
        verified_facts=final_state.get("verified_facts") or {},
        refund_operation_id=None,
    )
