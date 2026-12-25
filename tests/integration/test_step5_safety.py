import asyncio
import uuid
from collections.abc import AsyncGenerator
from datetime import UTC, datetime, timedelta

import httpx
import pytest
import pytest_asyncio
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import async_session_maker, engine
from app.models import (
    AuditEvent,
    Order,
    RefundOperation,
    Return,
    Ticket,
    WorkflowRun,
)
from app.services.approvals import (
    create_proposal_and_approval,
    record_reviewer_decision,
)
from app.services.audit import record_audit_event
from app.services.refunds import (
    check_refund_eligibility,
    execute_approved_refund,
    reconcile_refund_operation,
)
from mock_services.main import app as mock_app, reset_mock_state
from scripts.seed_data import ALICE_ID, seed

ORD_STEP5_ID = uuid.UUID("aaaaaaaa-0005-0005-0005-000000005500")
RET_STEP5_ID = uuid.UUID("cccccccc-0005-0005-0005-000000005500")


class SpyTimeoutTransport(httpx.AsyncBaseTransport):
    """Enforces client timeouts on in-process ASGI calls and records DB txn state + calls."""

    def __init__(self, session: AsyncSession) -> None:
        self._inner = httpx.ASGITransport(app=mock_app)
        self._session = session
        self.db_in_transaction_during_http: list[bool] = []
        self.calls: list[tuple[str, str]] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.calls.append((request.method, request.url.path))
        self.db_in_transaction_during_http.append(self._session.in_transaction())
        timeout_ext = request.extensions.get("timeout") or {}
        read_timeout = timeout_ext.get("read")
        if read_timeout is not None:
            try:
                return await asyncio.wait_for(
                    self._inner.handle_async_request(request), timeout=read_timeout
                )
            except asyncio.TimeoutError as exc:
                raise httpx.ReadTimeout(
                    f"Simulated read timeout after {read_timeout}s", request=request
                ) from exc
        return await self._inner.handle_async_request(request)


@pytest_asyncio.fixture(scope="session", autouse=True)
async def setup_step5_db() -> AsyncGenerator[None, None]:
    """Ensure seed data exists and dispose engine after session."""
    await seed()
    yield
    await engine.dispose()


@pytest_asyncio.fixture
async def step5_case() -> AsyncGenerator[dict[str, uuid.UUID], None]:
    """Create isolated order, return, ticket, workflow_run, and approved proposal."""
    reset_mock_state()
    ticket_id = uuid.uuid4()
    run_id = uuid.uuid4()

    async def _cleanup() -> None:
        reset_mock_state()
        async with async_session_maker() as session:
            async with session.begin():
                await session.execute(
                    delete(AuditEvent).where(AuditEvent.run_id == run_id)
                )
                await session.execute(
                    delete(RefundOperation).where(
                        RefundOperation.order_id == ORD_STEP5_ID
                    )
                )
                await session.execute(
                    delete(WorkflowRun).where(WorkflowRun.id == run_id)
                )
                await session.execute(delete(Ticket).where(Ticket.id == ticket_id))
                await session.execute(
                    delete(Return).where(Return.id == RET_STEP5_ID)
                )
                await session.execute(
                    delete(Order).where(Order.id == ORD_STEP5_ID)
                )

    await _cleanup()
    async with async_session_maker() as session:
        async with session.begin():
            session.add(
                Order(
                    id=ORD_STEP5_ID,
                    customer_id=ALICE_ID,
                    order_number="ORD-5500",
                    status="returned",
                    currency="USD",
                    paid_amount_minor=5000,
                )
            )
            await session.flush()
            session.add(
                Return(
                    id=RET_STEP5_ID,
                    order_id=ORD_STEP5_ID,
                    customer_id=ALICE_ID,
                    status="received",
                    reason="Defective",
                    inspection_passed=True,
                    received_at=datetime.now(UTC) - timedelta(days=1),
                )
            )
            session.add(
                Ticket(
                    id=ticket_id,
                    customer_id=ALICE_ID,
                    order_id=ORD_STEP5_ID,
                    subject="Step 5 safe refund test",
                    description="Please refund ORD-5500.",
                    status="awaiting_approval",
                )
            )
            await session.flush()
            session.add(
                WorkflowRun(
                    id=run_id,
                    ticket_id=ticket_id,
                    customer_id=ALICE_ID,
                    thread_id=f"step5-{run_id}",
                    status="awaiting_approval",
                    category="refund_request",
                    final_action="request_refund_approval",
                )
            )

    async with async_session_maker() as session:
        proposal, approval = await create_proposal_and_approval(
            session,
            run_id=run_id,
            payload={
                "action": "request_refund_approval",
                "order_id": str(ORD_STEP5_ID),
                "customer_id": str(ALICE_ID),
                "ticket_id": str(ticket_id),
                "amount_minor": 5000,
                "currency": "USD",
                "reason": "Verified defective return",
            },
            ttl_minutes=60,
        )
        await record_reviewer_decision(
            session, approval.id, "reviewer@support.local", "approved"
        )

    try:
        yield {
            "order_id": ORD_STEP5_ID,
            "ticket_id": ticket_id,
            "run_id": run_id,
            "proposal_id": proposal.id,
            "approval_id": approval.id,
        }
    finally:
        await _cleanup()


async def test_three_phase_execution_releases_db_txn_before_http(
    step5_case: dict[str, uuid.UUID],
) -> None:
    """No DB transaction is held open across POST /payments/refunds; audit events persisted."""
    async with async_session_maker() as session:
        spy = SpyTimeoutTransport(session)
        async with httpx.AsyncClient(
            transport=spy, base_url="http://mock-services"
        ) as client:
            op = await execute_approved_refund(
                session,
                proposal_id=step5_case["proposal_id"],
                approval_id=step5_case["approval_id"],
                http_client=client,
                timeout_seconds=2.0,
                actor="reviewer@support.local",
            )

        assert op.status == "succeeded"
        assert op.idempotency_key == f"refund:{step5_case['proposal_id']}"
        assert op.provider_refund_id is not None
        assert spy.calls == [("POST", "/payments/refunds")]
        assert spy.db_in_transaction_during_http == [False]

        events = (
            await session.execute(
                select(AuditEvent.event_type)
                .where(AuditEvent.run_id == step5_case["run_id"])
                .order_by(AuditEvent.created_at.asc())
            )
        ).scalars().all()
        assert "refund_reserved" in events
        assert "refund_succeeded" in events

        order = (
            await session.execute(
                select(Order).where(Order.id == step5_case["order_id"])
            )
        ).scalar_one()
        assert order.status == "refunded"


async def test_timeout_after_accept_sets_pending_reconciliation_and_reconciles_via_get(
    step5_case: dict[str, uuid.UUID],
) -> None:
    """timeout_after_accept -> pending_reconciliation -> reconcile via GET without duplicate POST."""
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=mock_app), base_url="http://mock-services"
    ) as admin_client:
        await admin_client.post(
            "/admin/faults",
            json={"mode": "timeout_after_accept", "sleep_seconds": 0.4},
        )

    async with async_session_maker() as session:
        spy = SpyTimeoutTransport(session)
        async with httpx.AsyncClient(
            transport=spy, base_url="http://mock-services"
        ) as client:
            op = await execute_approved_refund(
                session,
                proposal_id=step5_case["proposal_id"],
                approval_id=step5_case["approval_id"],
                http_client=client,
                timeout_seconds=0.05,
                actor="system",
            )

        assert op.status == "pending_reconciliation"
        assert op.last_error is not None
        assert spy.db_in_transaction_during_http == [False]

        # Balance check MUST count pending_reconciliation so duplicate refunds are blocked
        elig = await check_refund_eligibility(
            session, order_id=step5_case["order_id"], customer_id=ALICE_ID
        )
        assert elig.eligible is False
        assert elig.refundable_amount_minor == 0

        # Reconcile queries GET /payments/refunds/by-key/{key} and NEVER sends POST
        spy.calls.clear()
        spy.db_in_transaction_during_http.clear()
        async with httpx.AsyncClient(
            transport=spy, base_url="http://mock-services"
        ) as client:
            reconciled = await reconcile_refund_operation(
                session,
                op.id,
                http_client=client,
                timeout_seconds=2.0,
            )

        assert reconciled.status == "succeeded"
        assert reconciled.provider_refund_id is not None
        assert spy.calls == [
            ("GET", f"/payments/refunds/by-key/{op.idempotency_key}")
        ]
        assert spy.db_in_transaction_during_http == [False]


async def test_temporary_503_records_pending_reconciliation(
    step5_case: dict[str, uuid.UUID],
) -> None:
    """HTTP 503 during Phase 2 marks operation pending_reconciliation; GET 404 keeps it pending."""
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=mock_app), base_url="http://mock-services"
    ) as admin_client:
        await admin_client.post(
            "/admin/faults",
            json={"mode": "temporary_503", "fail_count": 1},
        )

    async with async_session_maker() as session:
        spy = SpyTimeoutTransport(session)
        async with httpx.AsyncClient(
            transport=spy, base_url="http://mock-services"
        ) as client:
            op = await execute_approved_refund(
                session,
                proposal_id=step5_case["proposal_id"],
                approval_id=step5_case["approval_id"],
                http_client=client,
                timeout_seconds=2.0,
            )
            assert op.status == "pending_reconciliation"
            assert "503" in (op.last_error or "")

            reconciled = await reconcile_refund_operation(
                session, op.id, http_client=client, timeout_seconds=2.0
            )
            assert reconciled.status == "pending_reconciliation"
            assert "404" in (reconciled.last_error or "")
            assert spy.calls == [
                ("POST", "/payments/refunds"),
                ("GET", f"/payments/refunds/by-key/{op.idempotency_key}"),
            ]


@pytest.mark.parametrize(
    "active_status",
    ["reserved", "submitted", "processing", "succeeded", "pending_reconciliation"],
)
async def test_balance_counts_all_active_refund_statuses(
    step5_case: dict[str, uuid.UUID],
    active_status: str,
) -> None:
    """check_refund_eligibility counts reserved/submitted/processing/succeeded/pending_reconciliation."""
    async with async_session_maker() as session:
        session.add(
            RefundOperation(
                order_id=step5_case["order_id"],
                ticket_id=step5_case["ticket_id"],
                idempotency_key=f"status-check-{active_status}-{uuid.uuid4()}",
                amount_minor=5000,
                currency="USD",
                status=active_status,
            )
        )
        await session.commit()

        elig = await check_refund_eligibility(
            session, order_id=step5_case["order_id"], customer_id=ALICE_ID
        )
        assert elig.eligible is False
        assert elig.refunded_amount_minor == 5000
        assert elig.refundable_amount_minor == 0


async def test_record_audit_event_persists_redacted_payload(
    step5_case: dict[str, uuid.UUID],
) -> None:
    """audit_events never stores raw emails, auth headers, or secrets."""
    async with async_session_maker() as session:
        event = await record_audit_event(
            session,
            actor="system",
            event_type="security_test",
            run_id=step5_case["run_id"],
            payload={
                "email": "alice@example.com",
                "authorization": "Bearer secret-jwt",
                "note": "Contact alice@example.com with gsk_secret12345",
            },
        )
        persisted = (
            await session.execute(
                select(AuditEvent).where(AuditEvent.id == event.id)
            )
        ).scalar_one()
        blob = str(persisted.redacted_payload)
        assert "alice@example.com" not in blob
        assert "secret-jwt" not in blob
        assert "gsk_secret12345" not in blob
