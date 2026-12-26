import time
from typing import Any

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.outputs import LLMResult
from pydantic import BaseModel


class RunMetrics(BaseModel):
    """Per-run execution telemetry for comparing single vs multi-agent workflows."""

    workflow_mode: str
    active_latency_ms: float = 0.0
    model_calls: int = 0
    tool_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


def _extract_usage_from_llm_result(response: LLMResult) -> tuple[int, int, int]:
    """Extract (prompt_tokens, completion_tokens, total_tokens) from LLMResult."""
    prompt = 0
    completion = 0
    total = 0

    llm_output = response.llm_output or {}
    token_usage = llm_output.get("token_usage") or llm_output.get("usage")
    if isinstance(token_usage, dict):
        prompt = int(token_usage.get("prompt_tokens") or token_usage.get("input_tokens") or 0)
        completion = int(
            token_usage.get("completion_tokens") or token_usage.get("output_tokens") or 0
        )
        total = int(token_usage.get("total_tokens") or (prompt + completion))
        return prompt, completion, total

    for generation_list in response.generations:
        for gen in generation_list:
            msg = getattr(gen, "message", None)
            usage = getattr(msg, "usage_metadata", None) if msg is not None else None
            if isinstance(usage, dict):
                p = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
                c = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
                t = int(usage.get("total_tokens") or (p + c))
                prompt += p
                completion += c
                total += t

    return prompt, completion, total


class RunMetricsCallback(AsyncCallbackHandler):
    """Async callback handler recording active latency, model calls, tool calls, and tokens."""

    def __init__(self, workflow_mode: str) -> None:
        self.workflow_mode = workflow_mode
        self._start_time = time.perf_counter()
        self.model_calls = 0
        self.tool_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0

    async def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        **kwargs: Any,
    ) -> None:
        self.model_calls += 1

    async def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        **kwargs: Any,
    ) -> None:
        self.model_calls += 1

    async def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        p, c, t = _extract_usage_from_llm_result(response)
        self.prompt_tokens += p
        self.completion_tokens += c
        self.total_tokens += t

    async def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        **kwargs: Any,
    ) -> None:
        self.tool_calls += 1

    def snapshot(self) -> RunMetrics:
        """Return a snapshot of accumulated metrics with elapsed active latency."""
        elapsed_ms = (time.perf_counter() - self._start_time) * 1000.0
        return RunMetrics(
            workflow_mode=self.workflow_mode,
            active_latency_ms=round(elapsed_ms, 2),
            model_calls=self.model_calls,
            tool_calls=self.tool_calls,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            total_tokens=self.total_tokens,
        )
