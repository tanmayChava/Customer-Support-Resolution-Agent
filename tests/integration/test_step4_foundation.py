import uuid
from collections.abc import AsyncGenerator
from datetime import UTC, datetime, timedelta

import pytest
import pytest_asyncio
from fastapi import HTTPException
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from sqlalchemy import delete, text, update

from app.auth.reviewer import get_authenticated_reviewer
from app.db.session import async_session_maker, engine
from app.main import app
from app.models import ActionProposal, Approval, RefundOperation, Ticket, WorkflowRun
from app.services.approvals import (
    compute_payload_hash,
    create_proposal_and_approval,
    record_reviewer_decision,
    verify_approval_for_execution,
)
from app.services.exceptions import ConflictError
from scripts.seed_data import (
    ALICE_ID,
    ORDER_ELIGIBLE_RETURN_ID,
    ORDER_UNRETURNED_ID,
    seed,
)


@pytest_asyncio.fixture(scope="session", autouse=True)
async def setup_step4_database() -> AsyncGenerator[None, None]:
    """Ensure base seed data exists and dispose engine after session."""
    await seed()
    yield
    await engine.dispose()


@pytest_asyncio.fixture
async def clean_step4_records() -> AsyncGenerator[dict[str, uuid.UUID], None]:
    """Create an isolated Ticket + WorkflowRun for Step 4 approval tests and clean up."""
    ticket_id = uuid.uuid4()
    run_id = uuid.uuid4()

    async with async_session_maker() as session:
        async with session.begin():
            session.add(
                Ticket(
                    id=ticket_id,
                    customer_id=ALICE_ID,
                    order_id=ORDER_ELIGIBLE_RETURN_ID,
                    subject="Step 4 refund approval test",
                    description="Requesting refund for returned order ORD-1001",
                    status="open",
                )
            )
            await session.flush()
            session.add(
                WorkflowRun(
                    id=run_id,
                    ticket_id=ticket_id,
                    customer_id=ALICE_ID,
                    thread_id=f"step4-test-{run_id}",
                    status="awaiting_approval",
                    category="refund_request",
                    final_action="request_refund_approval",
                )
            )

    try:
        yield {"ticket_id": ticket_id, "run_id": run_id}
    finally:
        async with async_session_maker() as session:
            async with session.begin():
                await session.execute(
                    delete(RefundOperation).where(
                        RefundOperation.order_id == ORDER_ELIGIBLE_RETURN_ID
                    )
                )
                await session.execute(
                    delete(WorkflowRun).where(WorkflowRun.id == run_id)
                )
                await session.execute(delete(Ticket).where(Ticket.id == ticket_id))


async def test_fastapi_lifespan_initializes_postgres_checkpointer() -> None:
    """FastAPI lifespan opens AsyncConnectionPool, runs checkpointer.setup(), and creates tables."""
    async with app.router.lifespan_context(app):
        checkpointer = getattr(app.state, "checkpointer", None)
        assert isinstance(checkpointer, AsyncPostgresSaver)

        async with async_session_maker() as session:
            rows = (
                await session.execute(
                    text(
                        "SELECT tablename FROM pg_tables "
                        "WHERE schemaname = 'public' "
                        "AND tablename IN ("
                        "'checkpoints', 'checkpoint_blobs', "
                        "'checkpoint_writes', 'checkpoint_migrations'"
                        ")"
                    )
                )
            ).scalars().all()
            assert set(rows) == {
                "checkpoints",
                "checkpoint_blobs",
                "checkpoint_writes",
                "checkpoint_migrations",
            }

    assert getattr(app.state, "checkpointer", None) is None


async def test_reviewer_auth_verifies_role_and_rejects_customers_with_403() -> None:
    """Reviewer auth rejects missing header (401) and customer/invalid tokens (403)."""
    async with async_session_maker() as session:
        with pytest.raises(HTTPException) as missing_exc:
            await get_authenticated_reviewer(
                x_reviewer_subject=None,
                x_reviewer_role=None,
                x_customer_subject=None,
                db=session,
            )
        assert missing_exc.value.status_code == 401

        # X-Customer-Subject without X-Reviewer-Subject must be rejected with 403
        with pytest.raises(HTTPException) as customer_header_exc:
            await get_authenticated_reviewer(
                x_reviewer_subject=None,
                x_reviewer_role=None,
                x_customer_subject=str(ALICE_ID),
                db=session,
            )
        assert customer_header_exc.value.status_code == 403

        # Customer UUID must be rejected with 403
        with pytest.raises(HTTPException) as cust_uuid_exc:
            await get_authenticated_reviewer(
                x_reviewer_subject=str(ALICE_ID), x_reviewer_role="reviewer", db=session
            )
        assert cust_uuid_exc.value.status_code == 403

        # Customer email must be rejected with 403
        with pytest.raises(HTTPException) as cust_email_exc:
            await get_authenticated_reviewer(
                x_reviewer_subject="alice@example.com",
                x_reviewer_role="refund_reviewer",
                db=session,
            )
        assert cust_email_exc.value.status_code == 403

        # Customer role prefix or header must be rejected with 403
        with pytest.raises(HTTPException) as cust_role_exc:
            await get_authenticated_reviewer(
                x_reviewer_subject="customer:rev-1", x_reviewer_role=None, db=session
            )
        assert cust_role_exc.value.status_code == 403

        # Valid configured reviewer subject succeeds
        principal_cfg = await get_authenticated_reviewer(
            x_reviewer_subject="reviewer@support.local",
            x_reviewer_role=None,
            db=session,
        )
        assert principal_cfg.reviewer_id == "reviewer@support.local"
        assert principal_cfg.role == "refund_reviewer"

        # Valid role-prefixed reviewer subject succeeds
        principal_prefixed = await get_authenticated_reviewer(
            x_reviewer_subject="refund_reviewer:rev-42",
            x_reviewer_role=None,
            db=session,
        )
        assert principal_prefixed.reviewer_id == "rev-42"
        assert principal_prefixed.role == "refund_reviewer"


async def test_approval_lifecycle_and_execution_verification(
    clean_step4_records: dict[str, uuid.UUID],
) -> None:
    """create -> approve -> verify_approval_for_execution succeeds and links RefundOperation FK."""
    run_id = clean_step4_records["run_id"]
    payload = {
        "action": "request_refund_approval",
        "order_id": ORDER_ELIGIBLE_RETURN_ID,
        "customer_id": ALICE_ID,
        "amount_minor": 4999,
        "currency": "USD",
    }

    async with async_session_maker() as session:
        proposal, approval = await create_proposal_and_approval(
            session, run_id=run_id, payload=payload, ttl_minutes=60
        )
        assert proposal.payload_hash == compute_payload_hash(payload)
        assert approval.decision == "pending"

        # Pending approval cannot be executed
        with pytest.raises(ConflictError, match="not approved"):
            await verify_approval_for_execution(session, proposal.id, approval.id)

        decided = await record_reviewer_decision(
            session,
            approval_id=approval.id,
            reviewer_id="reviewer@support.local",
            decision="approved",
            reason="Verified warehouse return",
        )
        assert decided.decision == "approved"
        assert decided.reviewer_id == "reviewer@support.local"
        assert decided.decided_at is not None

        verified = await verify_approval_for_execution(
            session, proposal_id=proposal.id, approval_id=approval.id
        )
        assert verified.proposal.id == proposal.id
        assert verified.approval.id == approval.id
        assert verified.eligibility.eligible is True
        assert verified.eligibility.refundable_amount_minor == 4999

        # Verify nullable proposal_id FK on RefundOperation
        refund_op = RefundOperation(
            order_id=ORDER_ELIGIBLE_RETURN_ID,
            ticket_id=clean_step4_records["ticket_id"],
            proposal_id=proposal.id,
            idempotency_key=f"step4-fk-test-{uuid.uuid4()}",
            amount_minor=4999,
            currency="USD",
            status="succeeded",
        )
        session.add(refund_op)
        await session.commit()
        await session.refresh(refund_op)
        assert refund_op.proposal_id == proposal.id


async def test_verify_approval_rejects_expired_tampered_and_ineligible(
    clean_step4_records: dict[str, uuid.UUID],
) -> None:
    """verify_approval_for_execution blocks expired, hash-tampered, and ineligible proposals."""
    run_id = clean_step4_records["run_id"]

    # 1. Expired approval blocked by PostgreSQL now() < expires_at
    async with async_session_maker() as session:
        p_exp, a_exp = await create_proposal_and_approval(
            session,
            run_id=run_id,
            payload={
                "action": "request_refund_approval",
                "order_id": str(ORDER_ELIGIBLE_RETURN_ID),
                "amount_minor": 4999,
                "currency": "USD",
            },
            ttl_minutes=60,
        )
        await record_reviewer_decision(
            session, a_exp.id, "reviewer@support.local", "approved"
        )
        await session.execute(
            update(Approval)
            .where(Approval.id == a_exp.id)
            .values(expires_at=datetime.now(UTC) - timedelta(minutes=1))
        )
        await session.commit()

        with pytest.raises(ConflictError, match="expired"):
            await verify_approval_for_execution(session, p_exp.id, a_exp.id)

    # 2. Tampered JSONB payload fails SHA-256 payload_hash check
    async with async_session_maker() as session:
        p_tamper, a_tamper = await create_proposal_and_approval(
            session,
            run_id=run_id,
            payload={
                "action": "request_refund_approval",
                "order_id": str(ORDER_ELIGIBLE_RETURN_ID),
                "amount_minor": 4999,
                "currency": "USD",
            },
            ttl_minutes=60,
        )
        await record_reviewer_decision(
            session, a_tamper.id, "reviewer@support.local", "approved"
        )
        await session.execute(
            update(ActionProposal)
            .where(ActionProposal.id == p_tamper.id)
            .values(
                payload={
                    "action": "request_refund_approval",
                    "order_id": str(ORDER_ELIGIBLE_RETURN_ID),
                    "amount_minor": 999999,
                    "currency": "USD",
                }
            )
        )
        await session.commit()

        with pytest.raises(ConflictError, match="payload_hash mismatch"):
            await verify_approval_for_execution(session, p_tamper.id, a_tamper.id)

    # 3. Re-running check_refund_eligibility blocks unreturned order
    async with async_session_maker() as session:
        p_inelig, a_inelig = await create_proposal_and_approval(
            session,
            run_id=run_id,
            payload={
                "action": "request_refund_approval",
                "order_id": str(ORDER_UNRETURNED_ID),
                "amount_minor": 2500,
                "currency": "USD",
            },
            ttl_minutes=60,
        )
        await record_reviewer_decision(
            session, a_inelig.id, "reviewer@support.local", "approved"
        )

        with pytest.raises(ConflictError, match="no longer eligible"):
            await verify_approval_for_execution(session, p_inelig.id, a_inelig.id)
