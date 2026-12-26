import uuid
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ResolutionAction(StrEnum):
    """Allowed support resolution actions proposed or enforced by the workflow."""

    REQUEST_REFUND_APPROVAL = "request_refund_approval"
    ANSWER_ONLY = "answer_only"
    ASK_CLARIFICATION = "ask_clarification"
    ESCALATE = "escalate"


class ResolutionProposal(BaseModel):
    """Structured resolution proposed by the agent before deterministic validation."""

    model_config = ConfigDict(extra="forbid")

    action: ResolutionAction
    order_id: uuid.UUID | None = None
    amount_minor: int | None = Field(default=None, ge=0)
    currency: str | None = Field(default=None, min_length=3, max_length=3)
    reason: str = Field(min_length=1)
    evidence_refs: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)


class ValidationOutcome(BaseModel):
    """Deterministic policy and database validation outcome."""

    model_config = ConfigDict(extra="forbid")

    is_valid: bool
    override_action: ResolutionAction | None = None
    reason_code: str = Field(min_length=1)
    verified_amount_minor: int | None = Field(default=None, ge=0)


class RunResponse(BaseModel):
    """API response returned after running or querying a support resolution workflow."""

    model_config = ConfigDict(from_attributes=True)

    run_id: uuid.UUID
    ticket_id: uuid.UUID
    thread_id: str | None = None
    action: ResolutionAction
    status: str
    requires_human_approval: bool = False
    proposal: ResolutionProposal | None = None
    validation: ValidationOutcome | None = None
    proposal_id: uuid.UUID | None = None
    approval_id: uuid.UUID | None = None
    approval_status: str | None = None
    customer_message: str | None = None
    verified_facts: dict[str, Any] = Field(default_factory=dict)
    policy_citations: list[str] = Field(default_factory=list)
    refund_operation_id: uuid.UUID | None = None
    refund_operation_status: str | None = None
    provider_reference: str | None = None


class ApprovalQueueItem(BaseModel):
    """Pending human-in-the-loop refund approval item for reviewer queue."""

    approval_id: uuid.UUID
    proposal_id: uuid.UUID
    run_id: uuid.UUID
    ticket_id: uuid.UUID
    customer_id: uuid.UUID
    order_id: uuid.UUID | None = None
    order_number: str | None = None
    amount_minor: int | None = None
    currency: str | None = None
    reason: str | None = None
    decision: str
    proposal_status: str
    evidence: dict[str, Any] = Field(default_factory=dict)
    evidence_refs: list[str] = Field(default_factory=list)
    policy_citations: list[str] = Field(default_factory=list)
    expires_at: datetime
    created_at: datetime


class ApprovalDecisionRequest(BaseModel):
    """Payload submitted by a human reviewer to approve or reject a proposal."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal["approved", "rejected"]
    reason: str | None = None


class RunAcceptedResponse(BaseModel):
    """202 Accepted response returned when a workflow run or resume is scheduled."""

    run_id: uuid.UUID
    ticket_id: uuid.UUID
    thread_id: str
    status: str


class RunMessageRequest(BaseModel):
    """Customer clarification reply resuming a paused clarification workflow."""

    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=4000)
    order_id: uuid.UUID | None = None


class AuditEventResponse(BaseModel):
    """Redacted audit event timeline entry for a workflow run."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    run_id: uuid.UUID | None = None
    actor: str
    event_type: str
    redacted_payload: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class ApprovalDecisionResponse(BaseModel):
    """Outcome after recording a reviewer decision and resuming the workflow thread."""

    approval_id: uuid.UUID
    proposal_id: uuid.UUID
    run_id: uuid.UUID
    thread_id: str
    decision: str
    proposal_status: str
    run_status: str
    ticket_status: str
    reviewer_id: str
    decided_at: datetime
    refund_operation_id: uuid.UUID | None = None
    customer_message: str | None = None
    error_detail: str | None = None
