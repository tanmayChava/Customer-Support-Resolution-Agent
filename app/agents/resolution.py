from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from pydantic import ValidationError as PydanticValidationError

from app.agents.investigation import EvidenceSummary
from app.agents.policy import PolicyFindings
from app.schemas.workflow import ResolutionAction, ResolutionProposal

if TYPE_CHECKING:
    from app.workflows.state import SupportWorkflowState

# Strictly tool-free synthesis specialist.
RESOLUTION_TOOLS: tuple[Any, ...] = ()


def _try_parse_uuid(raw: str | None) -> uuid.UUID | None:
    if not raw:
        return None
    try:
        return uuid.UUID(str(raw).strip())
    except ValueError:
        return None


async def run_resolution_specialist(
    chat_model: BaseChatModel,
    state: SupportWorkflowState,
    evidence: EvidenceSummary,
    policy_findings: PolicyFindings,
    config: RunnableConfig,
) -> ResolutionProposal:
    """Tool-free synthesis specialist converting EvidenceSummary + PolicyFindings to ResolutionProposal."""
    structured_model = chat_model.with_structured_output(ResolutionProposal)

    attempt_messages = [
        SystemMessage(
            content=(
                "You are the Resolution Synthesis Specialist. You have NO tools. "
                "Synthesize the provided EvidenceSummary and PolicyFindings into a single "
                "ResolutionProposal. Do not invent order IDs, amounts, or policy citations. "
                "If policy_conflict is true or evidence is ambiguous, choose escalate."
            )
        ),
        HumanMessage(
            content=(
                f"Ticket ID: {state['ticket_id']}\n"
                f"Category: {state.get('category') or 'general'}\n"
                f"Subject: {state['ticket_subject']}\n"
                f"Description: {state['ticket_description']}\n"
                f"EvidenceSummary: {evidence.model_dump_json()}\n"
                f"PolicyFindings: {policy_findings.model_dump_json()}"
            )
        ),
    ]

    last_error: Exception | None = None
    for attempt in range(2):
        try:
            raw = await structured_model.ainvoke(attempt_messages, config=config)
            return (
                raw
                if isinstance(raw, ResolutionProposal)
                else ResolutionProposal.model_validate(raw)
            )
        except (PydanticValidationError, ValueError, TypeError) as exc:
            last_error = exc
            if attempt == 0:
                attempt_messages.append(
                    HumanMessage(
                        content=(
                            f"Validation error on ResolutionProposal: {exc}. "
                            "Please correct the fields and retry once."
                        )
                    )
                )

    return ResolutionProposal(
        action=ResolutionAction.ESCALATE,
        order_id=evidence.order_id or _try_parse_uuid(state.get("order_id")),
        reason=f"Resolution synthesis validation failed after retry: {last_error}",
        evidence_refs=list(evidence.evidence_refs),
        missing_information=list(evidence.missing_information),
    )
