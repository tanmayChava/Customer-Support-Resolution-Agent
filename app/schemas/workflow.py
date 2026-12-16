import uuid
from enum import StrEnum
from typing import Any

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
    """API response returned after running the support resolution workflow."""

    model_config = ConfigDict(from_attributes=True)

    run_id: uuid.UUID
    ticket_id: uuid.UUID
    action: ResolutionAction
    status: str
    requires_human_approval: bool = False
    proposal: ResolutionProposal | None = None
    validation: ValidationOutcome | None = None
    customer_message: str | None = None
    verified_facts: dict[str, Any] = Field(default_factory=dict)
    refund_operation_id: uuid.UUID | None = None
