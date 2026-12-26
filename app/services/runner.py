import asyncio
import logging
import uuid
from typing import Any

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Command
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import get_settings
from app.db.session import async_session_maker
from app.models.refund_operation import RefundOperation
from app.models.ticket import Ticket
from app.models.workflow import ActionProposal, WorkflowRun
from app.schemas.workflow import ResolutionAction
from app.services.audit import record_audit_event
from app.services.refunds import (
    DEFAULT_PAYMENT_TIMEOUT_SECONDS,
    reconcile_refund_operation,
)
from app.workflows.graph import build_support_graph
from app.workflows.metrics import RunMetrics, RunMetricsCallback

logger = logging.getLogger(__name__)

_ACTION_TO_RUN_STATUS: dict[ResolutionAction, str] = {
    ResolutionAction.REQUEST_REFUND_APPROVAL: "awaiting_approval",
    ResolutionAction.ANSWER_ONLY: "completed",
    ResolutionAction.ASK_CLARIFICATION: "needs_clarification",
    ResolutionAction.ESCALATE: "escalated",
}

_background_tasks: set[asyncio.Task[None]] = set()


def _track_task(task: asyncio.Task[None]) -> asyncio.Task[None]:
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
    return task


async def wait_for_run_tasks() -> None:
    """Await all currently scheduled background workflow tasks."""
    while _background_tasks:
        pending = list(_background_tasks)
        await asyncio.gather(*pending, return_exceptions=True)


async def _finalize_workflow_run(
    session: AsyncSession,
    run_id: uuid.UUID,
    final_state: dict[str, Any],
    *,
    metrics: RunMetrics | None = None,
) -> None:
    if final_state.get("__interrupt__"):
        if metrics is not None:
            workflow_run = (
                await session.execute(select(WorkflowRun).where(WorkflowRun.id == run_id))
            ).scalar_one_or_none()
            if workflow_run is not None:
                vf = dict(workflow_run.verified_facts or {})
                vf["workflow_mode"] = metrics.workflow_mode
                vf["metrics"] = metrics.model_dump()
                workflow_run.verified_facts = vf
                await session.commit()
        return

    workflow_run = (
        await session.execute(select(WorkflowRun).where(WorkflowRun.id == run_id))
    ).scalar_one_or_none()
    if workflow_run is None:
        return

    # Approval / clarification paths already persisted specific terminal statuses in update_ticket
    if final_state.get("execution_status") is not None:
        if final_state.get("customer_reply") is not None:
            workflow_run.customer_message = final_state.get("customer_reply")
        if metrics is not None:
            vf = dict(workflow_run.verified_facts or {})
            vf["workflow_mode"] = metrics.workflow_mode
            vf["metrics"] = metrics.model_dump()
            workflow_run.verified_facts = vf
        await session.commit()
        return

    raw_action = final_state.get("final_action") or ResolutionAction.ESCALATE
    try:
        final_action = (
            raw_action
            if isinstance(raw_action, ResolutionAction)
            else ResolutionAction(str(raw_action))
        )
    except ValueError:
        final_action = ResolutionAction.ESCALATE

    verified_facts = dict(final_state.get("verified_facts") or {})
    if metrics is not None:
        verified_facts["workflow_mode"] = metrics.workflow_mode
        verified_facts["metrics"] = metrics.model_dump()
    raw_proposal = final_state.get("proposal")
    if raw_proposal is not None:
        verified_facts["proposal_snapshot"] = (
            raw_proposal.model_dump(mode="json")
            if hasattr(raw_proposal, "model_dump")
            else raw_proposal
        )
    raw_validation = final_state.get("validation_outcome")
    if raw_validation is not None:
        verified_facts["validation_outcome"] = (
            raw_validation.model_dump(mode="json")
            if hasattr(raw_validation, "model_dump")
            else raw_validation
        )

    workflow_run.status = _ACTION_TO_RUN_STATUS.get(final_action, "completed")
    workflow_run.category = final_state.get("category")
    workflow_run.final_action = final_action.value
    workflow_run.customer_message = final_state.get("customer_reply")
    workflow_run.verified_facts = verified_facts
    await session.commit()


async def _mark_run_failed(
    session_maker: async_sessionmaker[AsyncSession],
    run_id: uuid.UUID,
    exc: Exception,
) -> None:
    try:
        async with session_maker() as err_session:
            workflow_run = (
                await err_session.execute(
                    select(WorkflowRun).where(WorkflowRun.id == run_id)
                )
            ).scalar_one_or_none()
            if workflow_run is not None:
                workflow_run.status = "failed"
            await record_audit_event(
                err_session,
                actor="runner",
                event_type="run_failed",
                run_id=run_id,
                payload={"error": str(exc), "error_type": type(exc).__name__},
                commit=False,
            )
            await err_session.commit()
    except Exception:
        logger.exception("Failed to record workflow run failure for run_id=%s", run_id)


async def _execute_workflow_task(
    *,
    run_id: uuid.UUID,
    thread_id: str,
    customer_id: uuid.UUID,
    chat_model: BaseChatModel,
    checkpointer: BaseCheckpointSaver | None,
    graph_input: Any,
    session_maker: async_sessionmaker[AsyncSession] = async_session_maker,
    http_client: httpx.AsyncClient | None = None,
    payment_client: httpx.AsyncClient | None = None,
    payment_timeout_seconds: float | None = None,
    retry_backoff_seconds: float | None = None,
    workflow_mode: str | None = None,
    ticket_update_hook: Any = None,
) -> None:
    resolved_mode = (workflow_mode or get_settings().WORKFLOW_MODE).strip().lower()
    metrics_cb = RunMetricsCallback(workflow_mode=resolved_mode)
    configurable: dict[str, Any] = {
        "thread_id": thread_id,
        "authenticated_customer_id": customer_id,
    }
    if http_client is not None:
        configurable["http_client"] = http_client
    if payment_client is not None:
        configurable["payment_client"] = payment_client
    if payment_timeout_seconds is not None:
        configurable["payment_timeout_seconds"] = payment_timeout_seconds
    if retry_backoff_seconds is not None:
        configurable["retry_backoff_seconds"] = retry_backoff_seconds
    if ticket_update_hook is not None:
        configurable["ticket_update_hook"] = ticket_update_hook

    graph = build_support_graph(
        chat_model, checkpointer=checkpointer, mode=resolved_mode  # type: ignore[arg-type]
    )
    try:
        async with session_maker() as session:
            configurable["db"] = session
            final_state = await graph.ainvoke(
                graph_input,
                config={
                    "recursion_limit": 30,
                    "configurable": configurable,
                    "callbacks": [metrics_cb],
                },
            )
            await _finalize_workflow_run(
                session, run_id, final_state, metrics=metrics_cb.snapshot()
            )
    except Exception as exc:
        logger.exception("Workflow run failed run_id=%s thread_id=%s", run_id, thread_id)
        await _mark_run_failed(session_maker, run_id, exc)


async def run_graph_with_metrics(
    *,
    chat_model: BaseChatModel,
    initial_state: dict[str, Any],
    configurable: dict[str, Any],
    mode: str | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
) -> tuple[dict[str, Any], RunMetrics]:
    """Run either single or multi workflow and return (final_state, RunMetrics)."""
    resolved_mode = (mode or get_settings().WORKFLOW_MODE).strip().lower()
    metrics_cb = RunMetricsCallback(workflow_mode=resolved_mode)
    graph = build_support_graph(
        chat_model, checkpointer=checkpointer, mode=resolved_mode  # type: ignore[arg-type]
    )
    final_state = await graph.ainvoke(
        initial_state,
        config={
            "recursion_limit": 30,
            "configurable": configurable,
            "callbacks": [metrics_cb],
        },
    )
    return final_state, metrics_cb.snapshot()


def launch_workflow_run(
    *,
    run_id: uuid.UUID,
    thread_id: str,
    customer_id: uuid.UUID,
    initial_state: dict[str, Any],
    chat_model: BaseChatModel,
    checkpointer: BaseCheckpointSaver | None,
    session_maker: async_sessionmaker[AsyncSession] = async_session_maker,
    http_client: httpx.AsyncClient | None = None,
    payment_client: httpx.AsyncClient | None = None,
    payment_timeout_seconds: float | None = None,
    retry_backoff_seconds: float | None = None,
    ticket_update_hook: Any = None,
) -> asyncio.Task[None]:
    """Schedule a LangGraph workflow run asynchronously in the background."""
    task = asyncio.create_task(
        _execute_workflow_task(
            run_id=run_id,
            thread_id=thread_id,
            customer_id=customer_id,
            chat_model=chat_model,
            checkpointer=checkpointer,
            graph_input=initial_state,
            session_maker=session_maker,
            http_client=http_client,
            payment_client=payment_client,
            payment_timeout_seconds=payment_timeout_seconds,
            retry_backoff_seconds=retry_backoff_seconds,
            ticket_update_hook=ticket_update_hook,
        )
    )
    return _track_task(task)


def resume_clarification_run(
    *,
    run_id: uuid.UUID,
    thread_id: str,
    customer_id: uuid.UUID,
    message: str,
    order_id: uuid.UUID | None,
    chat_model: BaseChatModel,
    checkpointer: BaseCheckpointSaver | None,
    session_maker: async_sessionmaker[AsyncSession] = async_session_maker,
    http_client: httpx.AsyncClient | None = None,
    payment_client: httpx.AsyncClient | None = None,
) -> asyncio.Task[None]:
    """Resume a clarification-paused LangGraph thread asynchronously."""
    resume_payload: dict[str, Any] = {"message": message}
    if order_id is not None:
        resume_payload["order_id"] = str(order_id)

    task = asyncio.create_task(
        _execute_workflow_task(
            run_id=run_id,
            thread_id=thread_id,
            customer_id=customer_id,
            chat_model=chat_model,
            checkpointer=checkpointer,
            graph_input=Command(resume=resume_payload),
            session_maker=session_maker,
            http_client=http_client,
            payment_client=payment_client,
        )
    )
    return _track_task(task)


async def reconcile_unfinished_operations(
    session_maker: async_sessionmaker[AsyncSession] = async_session_maker,
    *,
    http_client: httpx.AsyncClient | None = None,
    timeout_seconds: float = DEFAULT_PAYMENT_TIMEOUT_SECONDS,
) -> list[dict[str, str]]:
    """Find refund_operations in pending_reconciliation or reserved and reconcile them."""
    async with session_maker() as session:
        op_ids = list(
            (
                await session.execute(
                    select(RefundOperation.id)
                    .where(
                        RefundOperation.status.in_(
                            ("pending_reconciliation", "reserved")
                        )
                    )
                    .order_by(RefundOperation.created_at.asc())
                )
            )
            .scalars()
            .all()
        )

    outcomes: list[dict[str, str]] = []
    for op_id in op_ids:
        try:
            async with session_maker() as session:
                reconciled = await reconcile_refund_operation(
                    session,
                    op_id,
                    http_client=http_client,
                    timeout_seconds=timeout_seconds,
                    actor="startup_reconciler",
                )
                if reconciled.status == "succeeded" and reconciled.proposal_id is not None:
                    proposal = (
                        await session.execute(
                            select(ActionProposal).where(
                                ActionProposal.id == reconciled.proposal_id
                            )
                        )
                    ).scalar_one_or_none()
                    if proposal is not None:
                        proposal.status = "executed"
                        run_row = (
                            await session.execute(
                                select(WorkflowRun).where(
                                    WorkflowRun.id == proposal.run_id
                                )
                            )
                        ).scalar_one_or_none()
                        if run_row is not None:
                            run_row.status = "completed"
                            run_row.final_action = "refund_executed"
                            ticket_row = (
                                await session.execute(
                                    select(Ticket).where(Ticket.id == run_row.ticket_id)
                                )
                            ).scalar_one_or_none()
                            if ticket_row is not None and ticket_row.status in (
                                "awaiting_approval",
                                "in_progress",
                                "escalated",
                            ):
                                ticket_row.status = "resolved"
                    await session.commit()
                outcomes.append(
                    {"operation_id": str(op_id), "status": reconciled.status}
                )
        except Exception as exc:
            logger.exception("Startup reconciliation failed for operation_id=%s", op_id)
            outcomes.append({"operation_id": str(op_id), "error": str(exc)})

    return outcomes
