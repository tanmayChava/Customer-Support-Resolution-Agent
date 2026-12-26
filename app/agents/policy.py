from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from pydantic import ValidationError as PydanticValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.investigation import EvidenceSummary
from app.config import get_settings
from app.policies.embedder import DeterministicFakeEmbedder, Embedder, get_embedder
from app.policies.retriever import PolicyRetriever

if TYPE_CHECKING:
    from app.workflows.state import SupportWorkflowState

MAX_POLICY_STEPS = 3


class _SearchPolicyInput(BaseModel):
    """LLM-visible input schema for the policy RAG search tool."""

    query: str = Field(..., min_length=1, description="Search query for active policies.")
    category: str | None = Field(
        default=None,
        description="Optional policy category filter (refund, returns, damaged_items, shipping, escalations).",
    )
    top_k: int = Field(default=4, ge=1, le=10)


class PolicyFindings(BaseModel):
    """Structured active-policy findings returned by the policy specialist."""

    applicable_rules: list[str] = Field(default_factory=list)
    citation_ids: list[str] = Field(default_factory=list)
    policy_conflict: bool = False
    conflict_details: str | None = None
    summary: str = Field(min_length=1)


def _resolve_retriever(config: RunnableConfig) -> PolicyRetriever:
    configurable = config.get("configurable") or {}
    existing = configurable.get("policy_retriever")
    if isinstance(existing, PolicyRetriever):
        return existing

    embedder = configurable.get("embedder")
    if not isinstance(embedder, Embedder):
        settings = get_settings()
        if settings.EMBEDDING_PROVIDER.lower() == "openai" and settings.EMBEDDING_API_KEY:
            embedder = get_embedder("openai")
        else:
            embedder = DeterministicFakeEmbedder(dim=settings.EMBEDDING_DIM)
    return PolicyRetriever(embedder, default_top_k=4, default_min_similarity=0.15)


@tool("search_policy", args_schema=_SearchPolicyInput)
async def search_policy(
    query: str,
    config: RunnableConfig,
    category: str | None = None,
    top_k: int = 4,
) -> dict[str, Any]:
    """Search active effective-dated company policies via pgvector RAG."""
    configurable = config.get("configurable") or {}
    db = configurable.get("db")
    if not isinstance(db, AsyncSession):
        return {
            "success": False,
            "error_code": "MISSING_DB_SESSION",
            "message": "Database session missing from RunnableConfig['configurable']",
        }

    retriever = _resolve_retriever(config)
    chunks = await retriever.retrieve(
        db,
        query,
        top_k=top_k,
        category=category,
    )
    return {
        "success": True,
        "chunks": [
            {
                "citation_id": c.citation_id,
                "doc_key": c.doc_key,
                "version": c.version,
                "category": c.category,
                "section_id": c.section_id,
                "similarity": round(c.similarity, 4),
                "content": c.content,
            }
            for c in chunks
        ],
    }


# Strictly policy retrieval tool only: zero order/payment/shipping/write tools.
POLICY_TOOLS = [search_policy]
_POLICY_TOOL_BY_NAME = {tool.name: tool for tool in POLICY_TOOLS}


def _fallback_policy_findings(retrieved_chunks: list[dict[str, Any]]) -> PolicyFindings:
    citations = sorted(
        {str(c["citation_id"]) for c in retrieved_chunks if c.get("citation_id")}
    )
    rules = [
        str(c.get("content", "")).splitlines()[0].strip()
        for c in retrieved_chunks
        if c.get("content")
    ]
    return PolicyFindings(
        applicable_rules=rules,
        citation_ids=citations,
        policy_conflict=False,
        conflict_details=None,
        summary=(
            f"Retrieved {len(retrieved_chunks)} active policy chunk(s)."
            if retrieved_chunks
            else "No matching active policy chunks found."
        ),
    )


async def run_policy_specialist(
    chat_model: BaseChatModel,
    state: SupportWorkflowState,
    evidence: EvidenceSummary,
    config: RunnableConfig,
) -> PolicyFindings:
    """Run the policy specialist (search_policy tool only) and return PolicyFindings."""
    model_with_tools = chat_model.bind_tools(POLICY_TOOLS)
    structured_model = chat_model.with_structured_output(PolicyFindings)

    messages: list[Any] = [
        SystemMessage(
            content=(
                "You are the Policy Specialist. Use ONLY the search_policy tool to retrieve "
                "currently effective company policies relevant to the ticket and evidence. "
                "Never invent citation_ids; report policy_conflict=true if retrieved rules "
                "contradict each other or conflict with the requested resolution."
            )
        ),
        HumanMessage(
            content=(
                f"Category: {state.get('category') or 'general'}\n"
                f"Subject: {state['ticket_subject']}\n"
                f"Description: {state['ticket_description']}\n"
                f"EvidenceSummary: {evidence.model_dump_json()}"
            )
        ),
    ]

    retrieved_chunks: list[dict[str, Any]] = []
    valid_citations: set[str] = set()

    for _step in range(MAX_POLICY_STEPS):
        ai_msg = await model_with_tools.ainvoke(messages, config=config)
        tool_calls = getattr(ai_msg, "tool_calls", None) or []
        messages.append(ai_msg)
        if not tool_calls:
            break

        for call in tool_calls:
            tool_name = call["name"]
            tool_args = call.get("args") or {}
            tool_fn = _POLICY_TOOL_BY_NAME.get(tool_name)
            if tool_fn is None:
                tool_result: dict[str, Any] = {
                    "success": False,
                    "error_code": "TOOL_NOT_ALLOWED",
                    "message": (
                        f"Policy specialist is not allowed to call tool: {tool_name}"
                    ),
                }
            else:
                raw_res = await tool_fn.ainvoke(tool_args, config=config)
                tool_result = (
                    dict(raw_res)
                    if isinstance(raw_res, dict)
                    else {"success": True, "chunks": []}
                )
                for chunk in tool_result.get("chunks") or []:
                    if isinstance(chunk, dict) and chunk.get("citation_id"):
                        retrieved_chunks.append(chunk)
                        valid_citations.add(str(chunk["citation_id"]))

            messages.append(
                ToolMessage(
                    content=json.dumps(tool_result),
                    tool_call_id=call["id"],
                    name=tool_name,
                )
            )

    findings_messages = [
        *messages,
        HumanMessage(
            content=(
                "Based strictly on the search_policy results above, output PolicyFindings "
                "with grounded citation_ids and policy_conflict."
            )
        ),
    ]

    findings: PolicyFindings | None = None
    for attempt in range(2):
        try:
            raw = await structured_model.ainvoke(findings_messages, config=config)
            findings = (
                raw
                if isinstance(raw, PolicyFindings)
                else PolicyFindings.model_validate(raw)
            )
            break
        except (PydanticValidationError, ValueError, TypeError) as exc:
            if attempt == 0:
                findings_messages.append(
                    HumanMessage(
                        content=f"Validation error on PolicyFindings: {exc}. Retry once."
                    )
                )

    if findings is None:
        return _fallback_policy_findings(retrieved_chunks)

    # Filter out any hallucinated citation_ids that were not actually retrieved
    if valid_citations:
        grounded_citations = [c for c in findings.citation_ids if c in valid_citations]
        if not grounded_citations:
            grounded_citations = sorted(valid_citations)
        findings = findings.model_copy(update={"citation_ids": grounded_citations})
    elif findings.citation_ids:
        findings = findings.model_copy(update={"citation_ids": []})

    return findings
