import hmac
import hashlib
import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.workflow import ActionProposal, Approval, WorkflowRun
from app.services.audit import record_audit_event
from app.services.exceptions import ConflictError, NotFoundError, ValidationError
from app.services.refunds import RefundEligibilityResult, check_refund_eligibility

ALLOWED_DECISIONS = frozenset({"approved", "rejected"})


@dataclass(frozen=True, slots=True)
class VerifiedApproval:
    """Verified approval bundle cleared for downstream refund execution."""

    proposal: ActionProposal
    approval: Approval
    workflow_run: WorkflowRun
    eligibility: RefundEligibilityResult


def compute_payload_hash(payload: dict[str, Any]) -> str:
    """Compute canonical sorted-JSON SHA-256 hex digest for an action payload."""
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


async def _db_now(db: AsyncSession) -> datetime:
    """Fetch authoritative current timestamp from PostgreSQL."""
    now = (await db.execute(select(func.now()))).scalar_one()
    return now


async def create_proposal_and_approval(
    db: AsyncSession,
    run_id: uuid.UUID,
    payload: dict[str, Any],
    ttl_minutes: int = 60,
) -> tuple[ActionProposal, Approval]:
    """Persist an ActionProposal with SHA-256 hash and a pending Approval with TTL."""
    if ttl_minutes <= 0:
        raise ValidationError("ttl_minutes must be positive")
    if not isinstance(payload, dict) or not payload:
        raise ValidationError("Proposal payload must be a non-empty JSON object")

    run = (
        await db.execute(select(WorkflowRun).where(WorkflowRun.id == run_id))
    ).scalar_one_or_none()
    if run is None:
        raise NotFoundError(f"WorkflowRun {run_id} not found")

    db_now = await _db_now(db)
    expires_at = db_now + timedelta(minutes=ttl_minutes)
    normalized_payload = json.loads(
        json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    )
    payload_hash = compute_payload_hash(normalized_payload)
    action_type = str(
        normalized_payload.get("action")
        or normalized_payload.get("action_type")
        or "refund"
    )

    proposal = ActionProposal(
        run_id=run.id,
        action_type=action_type,
        payload=normalized_payload,
        payload_hash=payload_hash,
        status="pending",
    )
    db.add(proposal)
    await db.flush()

    approval = Approval(
        proposal_id=proposal.id,
        decision="pending",
        expires_at=expires_at,
    )
    db.add(approval)
    await db.commit()
    await db.refresh(proposal)
    await db.refresh(approval)
    return proposal, approval


async def record_reviewer_decision(
    db: AsyncSession,
    approval_id: uuid.UUID,
    reviewer_id: str,
    decision: str,
    *,
    reason: str | None = None,
) -> Approval:
    """Record a human reviewer's approve/reject decision against PostgreSQL."""
    normalized_decision = decision.strip().lower()
    if normalized_decision not in ALLOWED_DECISIONS:
        raise ValidationError(
            f"Decision must be one of {sorted(ALLOWED_DECISIONS)}, got {decision!r}"
        )
    cleaned_reviewer = reviewer_id.strip()
    if not cleaned_reviewer:
        raise ValidationError("reviewer_id cannot be blank")

    row = (
        await db.execute(
            select(Approval, ActionProposal)
            .join(ActionProposal, Approval.proposal_id == ActionProposal.id)
            .where(Approval.id == approval_id)
            .with_for_update(of=(Approval, ActionProposal))
        )
    ).first()
    if row is None:
        raise NotFoundError(f"Approval {approval_id} not found")

    approval, proposal = row
    if approval.decision != "pending":
        raise ConflictError(
            f"Approval {approval_id} has already been decided ({approval.decision})"
        )

    db_now = await _db_now(db)
    if db_now >= approval.expires_at:
        raise ConflictError(f"Approval {approval_id} has expired")

    approval.reviewer_id = cleaned_reviewer
    approval.decision = normalized_decision
    approval.decision_reason = reason
    approval.decided_at = db_now
    proposal.status = normalized_decision

    await record_audit_event(
        db,
        actor=cleaned_reviewer,
        event_type="approval_decided",
        run_id=proposal.run_id,
        payload={
            "approval_id": str(approval.id),
            "proposal_id": str(proposal.id),
            "decision": normalized_decision,
            "reason": reason,
        },
        commit=False,
    )

    await db.commit()
    await db.refresh(approval)
    return approval


async def verify_approval_for_execution(
    db: AsyncSession,
    proposal_id: uuid.UUID,
    approval_id: uuid.UUID,
) -> VerifiedApproval:
    """Verify approval status, PostgreSQL expiry, SHA-256 payload hash, and live eligibility."""
    row = (
        await db.execute(
            select(
                Approval,
                ActionProposal,
                WorkflowRun,
                (func.now() < Approval.expires_at).label("is_unexpired"),
            )
            .join(ActionProposal, Approval.proposal_id == ActionProposal.id)
            .join(WorkflowRun, ActionProposal.run_id == WorkflowRun.id)
            .where(Approval.id == approval_id)
            .with_for_update(of=(Approval, ActionProposal))
        )
    ).first()

    if row is None:
        raise NotFoundError(f"Approval {approval_id} not found")

    approval, proposal, workflow_run, is_unexpired = row

    if proposal.id != proposal_id:
        raise ConflictError(
            f"Approval {approval_id} does not belong to proposal {proposal_id}"
        )

    if approval.decision != "approved":
        raise ConflictError(
            f"Approval {approval_id} is not approved (decision={approval.decision})"
        )
    if not approval.reviewer_id or approval.decided_at is None:
        raise ConflictError(
            f"Approval {approval_id} is missing reviewer audit metadata"
        )
    if proposal.status != "approved":
        raise ConflictError(
            f"Proposal {proposal_id} is not in 'approved' state (status={proposal.status})"
        )

    if not is_unexpired:
        raise ConflictError(f"Approval {approval_id} has expired")

    expected_hash = compute_payload_hash(proposal.payload)
    if not hmac.compare_digest(expected_hash, proposal.payload_hash):
        raise ConflictError(
            f"Proposal {proposal_id} payload_hash mismatch: integrity check failed"
        )

    raw_order_id = proposal.payload.get("order_id")
    if not raw_order_id:
        raise ValidationError("Proposal payload is missing order_id")
    try:
        order_id = uuid.UUID(str(raw_order_id))
    except ValueError as exc:
        raise ValidationError(f"Invalid order_id in proposal payload: {raw_order_id!r}") from exc

    raw_customer_id = proposal.payload.get("customer_id")
    if raw_customer_id is not None:
        try:
            payload_customer_id = uuid.UUID(str(raw_customer_id))
        except ValueError as exc:
            raise ValidationError(
                f"Invalid customer_id in proposal payload: {raw_customer_id!r}"
            ) from exc
        if payload_customer_id != workflow_run.customer_id:
            raise ConflictError(
                "Proposal payload customer_id does not match workflow_run.customer_id"
            )

    eligibility = await check_refund_eligibility(
        db, order_id=order_id, customer_id=workflow_run.customer_id
    )
    if not eligibility.eligible:
        raise ConflictError(
            f"Order {order_id} is no longer eligible for refund: {eligibility.reason}"
        )

    raw_amount = proposal.payload.get("amount_minor")
    if raw_amount is not None:
        if isinstance(raw_amount, bool) or not isinstance(raw_amount, int) or raw_amount <= 0:
            raise ValidationError("Proposal payload amount_minor must be a positive integer")
        if raw_amount > eligibility.refundable_amount_minor:
            raise ConflictError(
                f"Proposed refund {raw_amount} exceeds refundable balance {eligibility.refundable_amount_minor}"
            )

    raw_currency = proposal.payload.get("currency")
    if raw_currency is not None and str(raw_currency).upper() != eligibility.currency.upper():
        raise ConflictError(
            f"Proposal currency {raw_currency!r} does not match order currency {eligibility.currency!r}"
        )

    return VerifiedApproval(
        proposal=proposal,
        approval=approval,
        workflow_run=workflow_run,
        eligibility=eligibility,
    )
