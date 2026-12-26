from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.agents.investigation import EvidenceSummary, run_investigation_specialist
from app.agents.policy import PolicyFindings, run_policy_specialist
from app.agents.resolution import run_resolution_specialist
from app.workflows.graph_single import (
    _extract_runtime,
    _log_run_event,
    build_shared_workflow_nodes,
    wire_shared_post_validation,
)
from app.workflows.state import SupportWorkflowState


def build_multi_agent_graph(
    chat_model: BaseChatModel,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    """Build the 3-specialist LangGraph reusing all Step 5 safety and execution nodes.

    Flow:
        START -> classify_complaint
              -> investigation_specialist (read-only facts tools -> EvidenceSummary)
              -> policy_specialist (search_policy tool only -> PolicyFindings)
              -> resolution_specialist (tool-free -> ResolutionProposal)
              -> validate_proposal -> [approval interrupt | clarification interrupt | reply]
              -> execute_refund -> update_ticket -> generate_response -> END
    """
    shared_nodes = build_shared_workflow_nodes(chat_model)

    async def classify_complaint(
        state: SupportWorkflowState, config: RunnableConfig
    ) -> dict[str, Any]:
        db, _ = _extract_runtime(config)
        prompt = [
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
        response = await chat_model.ainvoke(prompt, config=config)
        category = str(response.content).strip() or "general"

        await _log_run_event(
            db,
            state,
            actor="workflow",
            event_type="ticket_classified",
            payload={
                "ticket_id": state["ticket_id"],
                "order_id": state.get("order_id"),
                "category": category,
                "workflow_mode": "multi",
            },
            commit=True,
        )
        return {
            "category": category,
            "workflow_mode": "multi",
            "verified_facts": dict(state.get("verified_facts") or {}),
        }

    async def investigation_specialist(
        state: SupportWorkflowState, config: RunnableConfig
    ) -> dict[str, Any]:
        evidence, verified_facts = await run_investigation_specialist(
            chat_model, state, config
        )
        verified_facts["evidence_summary"] = evidence.model_dump(mode="json")
        return {
            "evidence_summary": evidence,
            "verified_facts": verified_facts,
        }

    async def policy_specialist(
        state: SupportWorkflowState, config: RunnableConfig
    ) -> dict[str, Any]:
        raw_evidence = state.get("evidence_summary")
        evidence = (
            raw_evidence
            if isinstance(raw_evidence, EvidenceSummary)
            else EvidenceSummary.model_validate(
                raw_evidence or {"summary": "No evidence summary available."}
            )
        )
        findings = await run_policy_specialist(chat_model, state, evidence, config)
        verified_facts = dict(state.get("verified_facts") or {})
        verified_facts["policy_findings"] = findings.model_dump(mode="json")
        return {
            "policy_findings": findings,
            "policy_citations": list(findings.citation_ids),
            "verified_facts": verified_facts,
        }

    async def resolution_specialist(
        state: SupportWorkflowState, config: RunnableConfig
    ) -> dict[str, Any]:
        raw_evidence = state.get("evidence_summary")
        evidence = (
            raw_evidence
            if isinstance(raw_evidence, EvidenceSummary)
            else EvidenceSummary.model_validate(
                raw_evidence or {"summary": "No evidence summary available."}
            )
        )
        raw_findings = state.get("policy_findings")
        findings = (
            raw_findings
            if isinstance(raw_findings, PolicyFindings)
            else PolicyFindings.model_validate(
                raw_findings or {"summary": "No policy findings available."}
            )
        )
        proposal = await run_resolution_specialist(
            chat_model, state, evidence, findings, config
        )
        return {"proposal": proposal}

    graph = StateGraph(SupportWorkflowState)
    graph.add_node("classify_complaint", classify_complaint)
    graph.add_node("investigation_specialist", investigation_specialist)
    graph.add_node("policy_specialist", policy_specialist)
    graph.add_node("resolution_specialist", resolution_specialist)
    wire_shared_post_validation(
        graph, shared_nodes, clarification_return_node="classify_complaint"
    )

    graph.add_edge(START, "classify_complaint")
    graph.add_edge("classify_complaint", "investigation_specialist")
    graph.add_edge("investigation_specialist", "policy_specialist")
    graph.add_edge("policy_specialist", "resolution_specialist")
    graph.add_edge("resolution_specialist", "validate_proposal")

    return graph.compile(checkpointer=checkpointer)
