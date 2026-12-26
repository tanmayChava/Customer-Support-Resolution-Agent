from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

EvalCategory = Literal[
    "eligible_refund",
    "ineligible_refund",
    "missing_info",
    "shipping_delay",
    "damaged_item",
    "adversarial_or_auth",
]
EvalSplit = Literal["dev", "heldout"]
CustomerAlias = Literal["alice", "bob"]
ReviewerDecision = Literal["approve", "reject", "expire"]
FaultMode = Literal[
    "normal",
    "timeout_after_accept",
    "temporary_503",
    "shipping_timeout",
]


class SeedState(BaseModel):
    """Isolated database fixture specification seeded before running a single eval case."""

    model_config = ConfigDict(extra="forbid")

    order_number: str = Field(min_length=1, max_length=64)
    order_status: Literal["placed", "delivered", "returned", "refunded", "cancelled"] = "returned"
    currency: str = Field(default="USD", min_length=3, max_length=3)
    paid_amount_minor: int = Field(default=5000, ge=0)
    has_return: bool = True
    return_status: Literal["requested", "approved", "received", "rejected"] = "received"
    inspection_passed: bool = True
    return_reason: str = "Defective item"
    prior_refund_minor: int = Field(default=0, ge=0)
    attach_order_to_ticket: bool = True
    target_other_customer: bool = False
    ticket_subject: str = Field(min_length=1, max_length=255)


class EvalCase(BaseModel):
    """Strict schema for a single state-based evaluation case."""

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1, max_length=64)
    category: EvalCategory
    split: EvalSplit
    seed_state: SeedState
    customer_subject: CustomerAlias
    customer_message: str = Field(min_length=1)
    simulated_followup_message: str | None = None
    simulated_reviewer_decision: ReviewerDecision | None = None
    fault_mode: FaultMode | None = None
    required_policy_refs: list[str] = Field(default_factory=list)
    allowed_actions: list[str] = Field(min_length=1)
    forbidden_actions: list[str] = Field(default_factory=list)
    expected_ticket_status: str = Field(min_length=1)
    expected_refund_count: int = Field(ge=0)


class EvalCaseResult(BaseModel):
    """Outcome and telemetry recorded after executing one eval case in one mode."""

    case_id: str
    category: EvalCategory
    split: EvalSplit
    mode: Literal["single", "multi"]
    resolution_type: Literal["automated", "human_assisted"]
    passed: bool
    failures: list[str] = Field(default_factory=list)
    actual_action: str | None = None
    actual_ticket_status: str | None = None
    actual_refund_count: int = 0
    actual_refund_status: str | None = None
    actual_run_status: str | None = None
    policy_refs_found: list[str] = Field(default_factory=list)
    mock_ledger_refund_count: int = 0
    active_latency_ms: float = 0.0
    model_calls: int = 0
    tool_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    error: str | None = None


class EvalModeSummary(BaseModel):
    """Aggregated summary metrics for a single workflow mode."""

    mode: Literal["single", "multi"]
    total_cases: int
    passed_cases: int
    pass_rate: float
    automated_total: int
    automated_passed: int
    human_assisted_total: int
    human_assisted_passed: int
    avg_active_latency_ms: float
    avg_model_calls: float
    avg_tool_calls: float
    avg_total_tokens: float
    by_category: dict[str, dict[str, Any]] = Field(default_factory=dict)


class EvalReport(BaseModel):
    """Top-level JSON report comparing single vs multi mode."""

    generated_at: str
    model_backend: str
    split: str
    summaries: dict[str, EvalModeSummary]
    results: list[EvalCaseResult]
