from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from app.schemas.workflow import (
    ResolutionAction,
    ResolutionProposal,
    ValidationOutcome,
)


class SupportWorkflowState(TypedDict):
    """State passed through the Step 2 single-agent support resolution graph."""

    ticket_id: str
    ticket_subject: str
    ticket_description: str
    order_id: str | None
    category: str | None
    messages: Annotated[list[AnyMessage], add_messages]
    investigation_steps: int
    verified_facts: dict[str, Any]
    proposal: ResolutionProposal | None
    validation_outcome: ValidationOutcome | None
    final_action: ResolutionAction | None
    customer_reply: str | None
