from typing import Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph

from app.config import get_settings
from app.workflows.graph_multi import build_multi_agent_graph
from app.workflows.graph_single import (
    MAX_CLARIFICATION_ROUNDS,
    MAX_INVESTIGATION_STEPS,
    MAX_READ_TOOL_RETRIES,
    RETRYABLE_READ_TOOLS,
    build_shared_workflow_nodes,
    build_single_agent_graph,
    wire_shared_post_validation,
)


def build_support_graph(
    chat_model: BaseChatModel,
    checkpointer: BaseCheckpointSaver | None = None,
    *,
    mode: Literal["single", "multi"] | None = None,
) -> CompiledStateGraph:
    """Build either the baseline single-agent or 3-specialist multi-agent workflow.

    Defaults to Settings.WORKFLOW_MODE ('single' | 'multi').
    """
    resolved_mode = (mode or get_settings().WORKFLOW_MODE).strip().lower()
    if resolved_mode == "multi":
        return build_multi_agent_graph(chat_model, checkpointer=checkpointer)
    if resolved_mode == "single":
        return build_single_agent_graph(chat_model, checkpointer=checkpointer)
    raise ValueError(
        f"Unsupported WORKFLOW_MODE={resolved_mode!r}; expected 'single' or 'multi'."
    )


__all__ = [
    "MAX_CLARIFICATION_ROUNDS",
    "MAX_INVESTIGATION_STEPS",
    "MAX_READ_TOOL_RETRIES",
    "RETRYABLE_READ_TOOLS",
    "build_multi_agent_graph",
    "build_shared_workflow_nodes",
    "build_single_agent_graph",
    "build_support_graph",
    "wire_shared_post_validation",
]
