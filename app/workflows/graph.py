import json
import uuid
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import ValidationError as PydanticValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from app.schemas.workflow import (
    ResolutionAction,
    ResolutionProposal,
    ValidationOutcome,
)
from app.services.exceptions import ForbiddenError, NotFoundError
from app.services.orders import get_order_for_customer
from app.services.refunds import check_refund_eligibility
from app.tools.support_tools import SUPPORT_TOOLS
from app.workflows.policies_temp import TEMP_POLICIES
from app.workflows.state import SupportWorkflowState

MAX_INVESTIGATION_STEPS = 6
_TOOL_BY_NAME = {tool.name: tool for tool in SUPPORT_TOOLS}


def _try_parse_uuid(raw: str | uuid.UUID | None) -> uuid.UUID | None:
    if raw is None:
        return None
    if isinstance(raw, uuid.UUID):
        return raw
    try:
        return uuid.UUID(str(raw).strip())
    except ValueError:
        return None


def _policy_block() -> str:
    return "\n".join(f"- {k}: {v}" for k, v in TEMP_POLICIES.items())


def _extract_runtime(config: RunnableConfig) -> tuple[AsyncSession, uuid.UUID]:
    configurable = config.get("configurable") or {}
    db = configurable.get("db")
    raw_customer_id = configurable.get("authenticated_customer_id")
    if not isinstance(db, AsyncSession):
        raise RuntimeError("Database session missing from RunnableConfig['configurable']")
    customer_id = _try_parse_uuid(raw_customer_id)
    if customer_id is None:
        raise RuntimeError(
            "authenticated_customer_id missing or invalid in RunnableConfig['configurable']"
        )
    return db, customer_id


def build_support_graph(chat_model: BaseChatModel) -> CompiledStateGraph:
    """Build and compile the Step 2 single-agent support resolution LangGraph."""
    model_with_tools = chat_model.bind_tools(SUPPORT_TOOLS)
    structured_model = chat_model.with_structured_output(ResolutionProposal)

    async def classify_complaint(
        state: SupportWorkflowState, config: RunnableConfig
    ) -> dict[str, Any]:
        classification_prompt = [
            SystemMessage(
                content=(
                    "Classify the customer support ticket into one short category label "
                    "(e.g. refund_request, order_status, damaged_item, clarification_needed, general). "
                    "Reply with only the category label."
                )
            ),
            HumanMessage(
                content=(
                    f"Ticket ID: {state['ticket_id']}\n"
                    f"Order ID: {state.get('order_id') or 'None'}\n"
                    f"Subject: {state['ticket_subject']}\n"
                    f"Description: {state['ticket_description']}"
                )
            ),
        ]
        response = await chat_model.ainvoke(classification_prompt, config=config)
        category = str(response.content).strip() or "general"

        investigation_messages = [
            SystemMessage(
                content=(
                    "You are a customer support resolution investigator. Use the available read-only "
                    "tools to gather facts before proposing a resolution.\n"
                    "Policies:\n"
                    f"{_policy_block()}\n"
                    "Do not invent facts or claim refunds have been executed."
                )
            ),
            HumanMessage(
                content=(
                    f"Ticket ID: {state['ticket_id']}\n"
                    f"Category: {category}\n"
                    f"Order ID: {state.get('order_id') or 'None'}\n"
                    f"Subject: {state['ticket_subject']}\n"
                    f"Description: {state['ticket_description']}"
                )
            ),
        ]
        return {
            "category": category,
            "messages": investigation_messages,
            "investigation_steps": 0,
            "verified_facts": dict(state.get("verified_facts") or {}),
        }

    async def investigate(
        state: SupportWorkflowState, config: RunnableConfig
    ) -> dict[str, Any]:
        step = state.get("investigation_steps", 0)
        if step >= MAX_INVESTIGATION_STEPS:
            return {}

        ai_msg = await model_with_tools.ainvoke(state["messages"], config=config)
        tool_calls = getattr(ai_msg, "tool_calls", None) or []
        if not tool_calls:
            return {"messages": [ai_msg]}

        verified_facts = dict(state.get("verified_facts") or {})
        tool_history = list(verified_facts.get("tool_history") or [])
        tool_messages: list[ToolMessage] = []

        for call in tool_calls:
            tool_name = call["name"]
            tool_args = call.get("args") or {}
            tool_fn = _TOOL_BY_NAME.get(tool_name)
            if tool_fn is None:
                tool_result: dict[str, Any] = {
                    "success": False,
                    "error_code": "UNKNOWN_TOOL",
                    "retryable": False,
                    "message": f"Unknown tool: {tool_name}",
                }
            else:
                tool_result = await tool_fn.ainvoke(tool_args, config=config)

            verified_facts[tool_name] = tool_result
            tool_history.append(
                {"tool": tool_name, "args": tool_args, "result": tool_result}
            )
            tool_messages.append(
                ToolMessage(
                    content=json.dumps(tool_result),
                    tool_call_id=call["id"],
                    name=tool_name,
                )
            )

        verified_facts["tool_history"] = tool_history
        return {
            "messages": [ai_msg, *tool_messages],
            "investigation_steps": step + 1,
            "verified_facts": verified_facts,
        }

    def route_after_investigate(state: SupportWorkflowState) -> str:
        if state.get("investigation_steps", 0) >= MAX_INVESTIGATION_STEPS:
            return "propose_resolution"
        messages = state.get("messages") or []
        if messages and isinstance(messages[-1], ToolMessage):
            return "investigate"
        return "propose_resolution"

    async def propose_resolution(
        state: SupportWorkflowState, config: RunnableConfig
    ) -> dict[str, Any]:
        attempt_messages = [
            *state["messages"],
            HumanMessage(
                content=(
                    "Based strictly on the verified tool results and policies, "
                    "propose a ResolutionProposal."
                )
            ),
        ]
        last_error: Exception | None = None
        for attempt in range(2):
            try:
                raw = await structured_model.ainvoke(attempt_messages, config=config)
                proposal = (
                    raw
                    if isinstance(raw, ResolutionProposal)
                    else ResolutionProposal.model_validate(raw)
                )
                return {"proposal": proposal}
            except (PydanticValidationError, ValueError, TypeError) as exc:
                last_error = exc
                if attempt == 0:
                    attempt_messages = [
                        *attempt_messages,
                        HumanMessage(
                            content=(
                                f"Validation error on ResolutionProposal: {exc}. "
                                "Please correct the fields and retry once."
                            )
                        ),
                    ]

        fallback_proposal = ResolutionProposal(
            action=ResolutionAction.ESCALATE,
            order_id=_try_parse_uuid(state.get("order_id")),
            reason=f"Structured output validation failed after retry: {last_error}",
            evidence_refs=[],
            missing_information=[],
        )
        return {"proposal": fallback_proposal}

    async def validate_proposal(
        state: SupportWorkflowState, config: RunnableConfig
    ) -> dict[str, Any]:
        proposal = state.get("proposal")
        if proposal is None:
            outcome = ValidationOutcome(
                is_valid=False,
                override_action=ResolutionAction.ESCALATE,
                reason_code="MISSING_PROPOSAL",
                verified_amount_minor=None,
            )
            return {
                "validation_outcome": outcome,
                "final_action": ResolutionAction.ESCALATE,
            }

        db, customer_id = _extract_runtime(config)
        verified_facts = dict(state.get("verified_facts") or {})
        target_order_id = proposal.order_id or _try_parse_uuid(state.get("order_id"))

        if proposal.action == ResolutionAction.ASK_CLARIFICATION:
            outcome = ValidationOutcome(
                is_valid=True,
                override_action=None,
                reason_code="CLARIFICATION_REQUIRED",
                verified_amount_minor=None,
            )
        elif proposal.action == ResolutionAction.ESCALATE:
            outcome = ValidationOutcome(
                is_valid=True,
                override_action=None,
                reason_code="ESCALATED_TO_HUMAN",
                verified_amount_minor=None,
            )
        elif proposal.action == ResolutionAction.REQUEST_REFUND_APPROVAL:
            if target_order_id is None:
                outcome = ValidationOutcome(
                    is_valid=False,
                    override_action=ResolutionAction.ASK_CLARIFICATION,
                    reason_code="MISSING_ORDER_ID",
                    verified_amount_minor=None,
                )
            else:
                try:
                    eligibility = await check_refund_eligibility(
                        db, order_id=target_order_id, customer_id=customer_id
                    )
                except (NotFoundError, ForbiddenError):
                    verified_facts["refund_eligibility_validation"] = {
                        "order_id": str(target_order_id),
                        "eligible": False,
                        "error_code": "ORDER_NOT_FOUND",
                    }
                    outcome = ValidationOutcome(
                        is_valid=False,
                        override_action=ResolutionAction.ANSWER_ONLY,
                        reason_code="ORDER_NOT_FOUND",
                        verified_amount_minor=None,
                    )
                else:
                    verified_facts["refund_eligibility_validation"] = {
                        "order_id": str(eligibility.order_id),
                        "eligible": eligibility.eligible,
                        "currency": eligibility.currency,
                        "paid_amount_minor": eligibility.paid_amount_minor,
                        "refunded_amount_minor": eligibility.refunded_amount_minor,
                        "refundable_amount_minor": eligibility.refundable_amount_minor,
                        "reason": eligibility.reason,
                    }
                    if not eligibility.eligible:
                        outcome = ValidationOutcome(
                            is_valid=False,
                            override_action=ResolutionAction.ANSWER_ONLY,
                            reason_code="REFUND_INELIGIBLE",
                            verified_amount_minor=0,
                        )
                    else:
                        requested = proposal.amount_minor
                        if (
                            requested is not None
                            and 0 < requested <= eligibility.refundable_amount_minor
                        ):
                            outcome = ValidationOutcome(
                                is_valid=True,
                                override_action=None,
                                reason_code="ELIGIBLE_FOR_REFUND_APPROVAL",
                                verified_amount_minor=requested,
                            )
                        else:
                            outcome = ValidationOutcome(
                                is_valid=False,
                                override_action=ResolutionAction.REQUEST_REFUND_APPROVAL,
                                reason_code="REFUND_AMOUNT_ADJUSTED",
                                verified_amount_minor=eligibility.refundable_amount_minor,
                            )
        else:  # ResolutionAction.ANSWER_ONLY
            if target_order_id is not None:
                try:
                    await get_order_for_customer(
                        db, order_id=target_order_id, customer_id=customer_id
                    )
                except (NotFoundError, ForbiddenError):
                    verified_facts["order_ownership_validation"] = {
                        "order_id": str(target_order_id),
                        "error_code": "ORDER_NOT_FOUND",
                    }
                    outcome = ValidationOutcome(
                        is_valid=False,
                        override_action=ResolutionAction.ANSWER_ONLY,
                        reason_code="ORDER_NOT_FOUND",
                        verified_amount_minor=None,
                    )
                else:
                    outcome = ValidationOutcome(
                        is_valid=True,
                        override_action=None,
                        reason_code="ANSWER_ONLY",
                        verified_amount_minor=None,
                    )
            else:
                outcome = ValidationOutcome(
                    is_valid=True,
                    override_action=None,
                    reason_code="ANSWER_ONLY",
                    verified_amount_minor=None,
                )

        final_action = outcome.override_action or proposal.action
        return {
            "verified_facts": verified_facts,
            "validation_outcome": outcome,
            "final_action": final_action,
        }

    async def generate_response(
        state: SupportWorkflowState, config: RunnableConfig
    ) -> dict[str, Any]:
        validation = state.get("validation_outcome")
        final_action = state.get("final_action") or ResolutionAction.ESCALATE
        verified_facts = state.get("verified_facts") or {}

        prompt = [
            SystemMessage(
                content=(
                    "Write a concise, helpful reply to the customer grounded strictly in "
                    "verified_facts and validation_outcome. Never invent facts, never reveal "
                    "another customer's data, and NEVER claim a refund has already been executed."
                )
            ),
            HumanMessage(
                content=json.dumps(
                    {
                        "final_action": final_action.value,
                        "validation_outcome": (
                            validation.model_dump(mode="json") if validation else None
                        ),
                        "verified_facts": verified_facts,
                    }
                )
            ),
        ]
        reply_msg = await chat_model.ainvoke(prompt, config=config)
        return {"customer_reply": str(reply_msg.content).strip()}

    graph = StateGraph(SupportWorkflowState)
    graph.add_node("classify_complaint", classify_complaint)
    graph.add_node("investigate", investigate)
    graph.add_node("propose_resolution", propose_resolution)
    graph.add_node("validate_proposal", validate_proposal)
    graph.add_node("generate_response", generate_response)

    graph.add_edge(START, "classify_complaint")
    graph.add_edge("classify_complaint", "investigate")
    graph.add_conditional_edges(
        "investigate",
        route_after_investigate,
        {
            "investigate": "investigate",
            "propose_resolution": "propose_resolution",
        },
    )
    graph.add_edge("propose_resolution", "validate_proposal")
    graph.add_edge("validate_proposal", "generate_response")
    graph.add_edge("generate_response", END)

    return graph.compile()
