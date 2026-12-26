from __future__ import annotations

import json
import uuid
from typing import TYPE_CHECKING, Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field
from pydantic import ValidationError as PydanticValidationError

from app.tools.support_tools import (
    get_order,
    get_payment_status,
    get_return_status,
    get_shipping_status,
    get_ticket,
)

if TYPE_CHECKING:
    from app.workflows.state import SupportWorkflowState

# Strictly read-only fact tools: zero policy or write tools.
INVESTIGATION_TOOLS = [
    get_order,
    get_return_status,
    get_payment_status,
    get_shipping_status,
    get_ticket,
]
_INVESTIGATION_TOOL_BY_NAME = {tool.name: tool for tool in INVESTIGATION_TOOLS}


class EvidenceSummary(BaseModel):
    """Structured read-only factual evidence gathered by the investigation specialist."""

    order_found: bool = False
    order_id: uuid.UUID | None = None
    order_status: str | None = None
    currency: str | None = None
    paid_amount_minor: int | None = None
    refunded_amount_minor: int | None = None
    refundable_amount_minor: int | None = None
    return_status: str | None = None
    inspection_passed: bool | None = None
    shipping_status: str | None = None
    eligible_for_refund: bool | None = None
    facts: dict[str, Any] = Field(default_factory=dict)
    evidence_refs: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    summary: str = Field(min_length=1)


def _fallback_evidence_summary(
    verified_facts: dict[str, Any],
    order_id_raw: str | None,
) -> EvidenceSummary:
    order_fact = verified_facts.get("get_order") or {}
    return_fact = verified_facts.get("get_return_status") or {}
    payment_fact = verified_facts.get("get_payment_status") or {}
    shipping_fact = verified_facts.get("get_shipping_status") or {}

    order_data = order_fact.get("data") if order_fact.get("success") else {}
    return_data = return_fact.get("data") if return_fact.get("success") else {}
    latest_return = (return_data or {}).get("latest_return") or {}
    payment_data = payment_fact.get("data") if payment_fact.get("success") else {}
    shipping_data = shipping_fact.get("data") if shipping_fact.get("success") else {}

    parsed_order_id: uuid.UUID | None = None
    candidate_id = (order_data or {}).get("order_id") or (payment_data or {}).get("order_id") or order_id_raw
    if candidate_id:
        try:
            parsed_order_id = uuid.UUID(str(candidate_id))
        except ValueError:
            parsed_order_id = None

    refs = [
        name
        for name in (
            "get_order",
            "get_return_status",
            "get_payment_status",
            "get_shipping_status",
            "get_ticket",
        )
        if name in verified_facts
    ]
    missing: list[str] = []
    if parsed_order_id is None:
        missing.append("order_id")

    return EvidenceSummary(
        order_found=bool(order_fact.get("success") or payment_fact.get("success")),
        order_id=parsed_order_id,
        order_status=(order_data or {}).get("status"),
        currency=(payment_data or {}).get("currency") or (order_data or {}).get("currency"),
        paid_amount_minor=(payment_data or {}).get("paid_amount_minor")
        or (order_data or {}).get("paid_amount_minor"),
        refunded_amount_minor=(payment_data or {}).get("refunded_amount_minor"),
        refundable_amount_minor=(payment_data or {}).get("refundable_amount_minor"),
        return_status=latest_return.get("status"),
        inspection_passed=latest_return.get("inspection_passed"),
        shipping_status=(shipping_data or {}).get("status"),
        eligible_for_refund=(payment_data or {}).get("eligible_for_refund"),
        facts={k: v for k, v in verified_facts.items() if k != "tool_history"},
        evidence_refs=refs,
        missing_information=missing,
        summary="Factual evidence collected from read-only support tools.",
    )


async def run_investigation_specialist(
    chat_model: BaseChatModel,
    state: SupportWorkflowState,
    config: RunnableConfig,
) -> tuple[EvidenceSummary, dict[str, Any]]:
    """Run the read-only facts specialist and return (EvidenceSummary, verified_facts)."""
    from app.workflows.graph_single import (
        MAX_INVESTIGATION_STEPS,
        _extract_runtime,
        _invoke_tool_with_backoff,
        _log_run_event,
    )

    db, _ = _extract_runtime(config)
    model_with_tools = chat_model.bind_tools(INVESTIGATION_TOOLS)
    structured_model = chat_model.with_structured_output(EvidenceSummary)

    messages: list[Any] = [
        SystemMessage(
            content=(
                "You are the Investigation Specialist. Your sole responsibility is to gather "
                "verified factual evidence using read-only order, return, payment, shipping, "
                "and ticket tools. You have no policy or write tools. Never fabricate facts "
                "or propose refunds."
            )
        ),
        HumanMessage(
            content=(
                f"Ticket ID: {state['ticket_id']}\n"
                f"Category: {state.get('category') or 'general'}\n"
                f"Order ID: {state.get('order_id') or 'None'}\n"
                f"Subject: {state['ticket_subject']}\n"
                f"Description: {state['ticket_description']}"
            )
        ),
    ]

    verified_facts = dict(state.get("verified_facts") or {})
    tool_history = list(verified_facts.get("tool_history") or [])

    for _step in range(MAX_INVESTIGATION_STEPS):
        ai_msg = await model_with_tools.ainvoke(messages, config=config)
        tool_calls = getattr(ai_msg, "tool_calls", None) or []
        messages.append(ai_msg)
        if not tool_calls:
            break

        for call in tool_calls:
            tool_name = call["name"]
            tool_args = call.get("args") or {}
            tool_fn = _INVESTIGATION_TOOL_BY_NAME.get(tool_name)
            if tool_fn is None:
                tool_result: dict[str, Any] = {
                    "success": False,
                    "error_code": "TOOL_NOT_ALLOWED",
                    "retryable": False,
                    "message": (
                        f"Investigation specialist is not allowed to call tool: {tool_name}"
                    ),
                }
                attempts = 1
            else:
                tool_result, attempts = await _invoke_tool_with_backoff(
                    tool_name, tool_fn, tool_args, config
                )

            if attempts > 1:
                await _log_run_event(
                    db,
                    state,
                    actor="investigation_specialist",
                    event_type="tool_retried",
                    payload={
                        "tool": tool_name,
                        "attempts": attempts,
                        "success": bool(tool_result.get("success")),
                    },
                    commit=True,
                )

            verified_facts[tool_name] = tool_result
            tool_history.append(
                {
                    "tool": tool_name,
                    "args": tool_args,
                    "result": tool_result,
                    "attempts": attempts,
                    "agent": "investigation_specialist",
                }
            )
            messages.append(
                ToolMessage(
                    content=json.dumps(tool_result),
                    tool_call_id=call["id"],
                    name=tool_name,
                )
            )

    verified_facts["tool_history"] = tool_history

    summary_messages = [
        *messages,
        HumanMessage(
            content=(
                "Summarize strictly the verified tool outputs above as an EvidenceSummary. "
                "Do not infer unverified facts."
            )
        ),
    ]
    evidence: EvidenceSummary | None = None
    for attempt in range(2):
        try:
            raw = await structured_model.ainvoke(summary_messages, config=config)
            evidence = (
                raw
                if isinstance(raw, EvidenceSummary)
                else EvidenceSummary.model_validate(raw)
            )
            break
        except (PydanticValidationError, ValueError, TypeError) as exc:
            if attempt == 0:
                summary_messages.append(
                    HumanMessage(
                        content=f"Validation error on EvidenceSummary: {exc}. Retry once."
                    )
                )

    if evidence is None:
        evidence = _fallback_evidence_summary(verified_facts, state.get("order_id"))

    if not evidence.facts:
        evidence = evidence.model_copy(
            update={"facts": {k: v for k, v in verified_facts.items() if k != "tool_history"}}
        )

    return evidence, verified_facts
