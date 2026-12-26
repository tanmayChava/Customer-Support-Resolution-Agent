from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from app.schemas.workflow import (
    ResolutionAction,
    ResolutionProposal,
    ValidationOutcome,
)


class SupportWorkflowState(TypedDict):
    """State passed through the support resolution LangGraph workflow."""

    run_id: str
    ticket_id: str
    ticket_subject: str
    ticket_description: str
    order_id: str | None
    category: str | None
    messages: Annotated[list[AnyMessage], add_messages]
    investigation_steps: int
    verified_facts: dict[str, Any]
    policy_citations: list[str]
    evidence_summary: Any | None
    policy_findings: Any | None
    proposal: ResolutionProposal | None
    validation_outcome: ValidationOutcome | None
    final_action: ResolutionAction | None
    proposal_id: str | None
    approval_id: str | None
    approval_decision: str | None
    clarification_rounds: int
    clarification_message: str | None
    execution_status: str | None
    execution_error: str | None
    refund_operation_id: str | None
    pending_ticket_status: str | None
    pending_run_status: str | None
    pending_final_action: str | None
    workflow_mode: str | None
    metrics: dict[str, Any]
    customer_reply: str | None
