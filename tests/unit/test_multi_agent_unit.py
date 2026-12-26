import pytest
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_core.messages import AIMessage

from app.agents import INVESTIGATION_TOOLS, POLICY_TOOLS, RESOLUTION_TOOLS
from app.config import Settings
from app.workflows.metrics import RunMetricsCallback


def test_specialist_tool_isolation_boundaries() -> None:
    """Each specialist has strictly scoped tools matching its responsibility."""
    inv_names = {t.name for t in INVESTIGATION_TOOLS}
    assert inv_names == {
        "get_order",
        "get_return_status",
        "get_payment_status",
        "get_shipping_status",
        "get_ticket",
    }
    assert "search_policy" not in inv_names

    pol_names = {t.name for t in POLICY_TOOLS}
    assert pol_names == {"search_policy"}
    assert pol_names.isdisjoint(inv_names)

    assert len(RESOLUTION_TOOLS) == 0


def test_workflow_mode_config_setting() -> None:
    """Settings.WORKFLOW_MODE supports single (default) and multi."""
    assert Settings().WORKFLOW_MODE == "single"
    assert Settings(WORKFLOW_MODE="multi").WORKFLOW_MODE == "multi"
    with pytest.raises(Exception):
        Settings(WORKFLOW_MODE="invalid")  # type: ignore[arg-type]


async def test_run_metrics_callback_tracks_calls_and_tokens() -> None:
    """RunMetricsCallback tracks active latency, model calls, tool calls, and token usage."""
    cb = RunMetricsCallback(workflow_mode="multi")
    await cb.on_chat_model_start({}, [])
    await cb.on_llm_end(
        LLMResult(
            generations=[
                [
                    ChatGeneration(
                        message=AIMessage(
                            content="ok",
                            usage_metadata={
                                "input_tokens": 120,
                                "output_tokens": 30,
                                "total_tokens": 150,
                            },
                        )
                    )
                ]
            ]
        )
    )
    await cb.on_tool_start({"name": "search_policy"}, "refund eligibility")
    await cb.on_chat_model_start({}, [])
    await cb.on_llm_end(
        LLMResult(
            generations=[[ChatGeneration(message=AIMessage(content="done"))]],
            llm_output={
                "token_usage": {
                    "prompt_tokens": 80,
                    "completion_tokens": 20,
                    "total_tokens": 100,
                }
            },
        )
    )

    metrics = cb.snapshot()
    assert metrics.workflow_mode == "multi"
    assert metrics.active_latency_ms >= 0.0
    assert metrics.model_calls == 2
    assert metrics.tool_calls == 1
    assert metrics.prompt_tokens == 200
    assert metrics.completion_tokens == 50
    assert metrics.total_tokens == 250
