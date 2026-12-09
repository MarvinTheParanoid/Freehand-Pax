"""TurnMeter capability: Per-turn resource telemetry injected at tail.

Article link: [FREEHAND #3 - a resource meter]. (Tags: see package docstring.)

What we did and why:
- Instead of an automatic threshold compactor that silently rewrites history
  when context gets big, we just *tell the model* its turn count, context
  fill, cost and elapsed time, and let it decide whether to prune
  `.agent/context.md` (see editable_history.py), wrap up, or spend more.
  [FREEHAND] argues this self-regulation beats harness-imposed policy for
  frontier models.
- The meter goes at the TAIL of the latest request, never the system prompt, so
  the cacheable prefix (system prompt + earlier turns) is unchanged between
  turns. Only the last message differs, keeping provider prompt caching hot.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import genai_prices
from pydantic_ai import ModelRequestContext, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage, ModelRequest, UserPromptPart

# Sensible context-window defaults (tokens) by model substring.
# The meter's ctx% is only useful if the denominator is roughly right, so we
# infer it from the model name; override with `context_limit_tokens` if wrong.
DEFAULT_CONTEXT_LIMITS: dict[str, int] = {
    "claude": 200_000,
    "gemini": 1_000_000,
    "gpt-6": 400_000,
    "gpt-5": 400_000,
    "gpt-4.1": 1_000_000,
    "gpt-4o": 128_000,
    "o3": 200_000,
    "o4": 200_000,
}


def _infer_context_limit(model_name: str, fallback: int) -> int:
    lower = model_name.lower()
    for key, limit in DEFAULT_CONTEXT_LIMITS.items():
        if key in lower:
            return limit
    return fallback


def _estimate_tokens_from_messages(messages: list[ModelMessage]) -> int:
    # Fast ~4 chars/token heuristic for turn 1 before provider usage is reported
    total_chars = sum(len(str(part)) for msg in messages for part in msg.parts)
    return max(1, total_chars // 4)


def _format_tokens(tokens: int) -> str:
    if tokens >= 1_000_000:
        return f"{tokens / 1_000_000:.2f}M"
    if tokens >= 1_000:
        return f"{tokens / 1_000:.1f}k"
    return str(tokens)


@dataclass
class TurnMeter(AbstractCapability[Any]):
    """Injects a compact per-turn resource meter at the tail of each request.

    Never mutates the system prompt so provider prompt prefix caching remains intact.
    """

    context_limit_tokens: int | None = None
    default_context_limit: int = 200_000
    _turn: int = field(default=0, init=False, repr=False)
    _start_time: float = field(default_factory=time.monotonic, init=False, repr=False)

    def _estimate_cost(self, ctx: RunContext[Any], model_name: str) -> float:
        usage = ctx.usage
        if getattr(usage, "cost", None):
            try:
                return float(usage.cost)
            except (TypeError, ValueError):
                pass
        try:
            price = genai_prices.calc_price(
                genai_prices.Usage(
                    input_tokens=usage.input_tokens or 0,
                    output_tokens=usage.output_tokens or 0,
                    cache_read_tokens=usage.cache_read_tokens or 0,
                    cache_write_tokens=usage.cache_write_tokens or 0,
                ),
                model_ref=model_name,
            )
            return float(price.total_price)
        except Exception:
            return 0.0

    def format_meter(
        self,
        *,
        turn: int,
        ctx_tokens: int,
        ctx_limit: int,
        cost_usd: float,
        elapsed_s: int,
    ) -> str:
        pct = (ctx_tokens / ctx_limit * 100.0) if ctx_limit > 0 else 0.0
        return (
            f"[meter] turn={turn} | "
            f"ctx={_format_tokens(ctx_tokens)}/{_format_tokens(ctx_limit)} ({pct:.1f}%) | "
            f"cost=${cost_usd:.4f} | elapsed={elapsed_s}s"
        )

    async def before_model_request(
        self,
        ctx: RunContext[Any],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        self._turn += 1
        model_name = str(
            request_context.model_id
            or getattr(request_context.model, "model_name", "unknown")
        )
        ctx_limit = (
            self.context_limit_tokens
            if self.context_limit_tokens is not None
            else _infer_context_limit(model_name, self.default_context_limit)
        )

        # [FREEHAND #3] ctx: how full the *active* context is. After the model
        # prunes context.md the estimate shrinks, so the model sees the benefit
        # of its own edit on the next turn (hence min(...) against the estimate).
        est_tokens = _estimate_tokens_from_messages(request_context.messages)
        if ctx.usage.input_tokens:
            # Blend/prefer actual last reported input_tokens if messages haven't shrunk drastically
            ctx_tokens = min(ctx.usage.input_tokens, est_tokens * 2) if est_tokens > 0 else ctx.usage.input_tokens
        else:
            ctx_tokens = est_tokens

        cost_usd = self._estimate_cost(ctx, model_name)
        elapsed_s = int(time.monotonic() - self._start_time)
        meter_line = self.format_meter(
            turn=self._turn,
            ctx_tokens=ctx_tokens,
            ctx_limit=ctx_limit,
            cost_usd=cost_usd,
            elapsed_s=elapsed_s,
        )

        # Append meter to the tail of the latest ModelRequest (never the system prompt)
        # so the cached prefix is untouched (see module docstring).
        messages = list(request_context.messages)
        if messages and isinstance(messages[-1], ModelRequest):
            last_req = messages[-1]
            new_parts = [*last_req.parts, UserPromptPart(content=meter_line)]
            messages[-1] = ModelRequest(parts=new_parts, instructions=last_req.instructions)
            request_context.messages = messages

        return request_context
