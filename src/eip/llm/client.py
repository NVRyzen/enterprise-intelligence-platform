"""Provider-neutral LLM interface + the Claude implementation.

Agents depend only on the ``LLM`` protocol:

* ``structured`` – a validated Pydantic object (structured outputs),
* ``text`` – plain text,
* ``tool_loop`` – a multi-turn tool-calling loop where *our* code executes the tools.

Implementations: ``ClaudeLLM`` (this module) and ``OpenAILLM`` (``openai_client.py``),
selected by ``EIP_LLM_PROVIDER`` via ``build_llm``. Both resolve a *tier*
(primary / balanced / fast, chosen by ``router.py``) to a concrete model, record token
costs into the request's ``CostLedger``, emit OpenTelemetry spans, and map provider
errors to the provider-agnostic exceptions below.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, TypeVar

from pydantic import BaseModel

from eip.config import Settings, get_settings
from eip.observability.costs import current_ledger
from eip.observability.tracing import log, span

Tier = Literal["primary", "balanced", "fast"]
Effort = Literal["low", "medium", "high", "xhigh", "max"]
T = TypeVar("T", bound=BaseModel)


# --------------------------------------------------------------------------- errors
class LLMRefusalError(RuntimeError):
    """The model declined the request."""


class LLMNotConfiguredError(RuntimeError):
    """No credentials for the configured provider."""


class LLMRateLimitError(RuntimeError):
    def __init__(self, message: str, retry_after: str | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class LLMProviderError(RuntimeError):
    """Any other upstream provider failure."""


# --------------------------------------------------------------------------- tool loop types
@dataclass
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]
    strict: bool = False


# (tool_name, arguments) -> (output_text, is_error)
ToolExecutor = Callable[[str, dict[str, Any]], Awaitable[tuple[str, bool]]]


@dataclass
class ToolLoopResult:
    final_text: str
    # url, title, cited_text, excerpt ("source_quote" | "model_summary")
    web_sources: list[dict[str, str]] = field(default_factory=list)
    turns: int = 0


class LLM(Protocol):
    async def structured(
        self,
        *,
        tier: Tier,
        system: str,
        prompt: str,
        schema: type[T],
        purpose: str,
        effort: Effort | None = None,
        max_tokens: int = 8000,
    ) -> T: ...

    async def text(
        self,
        *,
        tier: Tier,
        system: str,
        prompt: str,
        purpose: str,
        effort: Effort | None = None,
        max_tokens: int = 8000,
    ) -> str: ...

    async def tool_loop(
        self,
        *,
        tier: Tier,
        system: str,
        prompt: str,
        tools: list[ToolSpec],
        execute: ToolExecutor,
        purpose: str,
        effort: Effort | None = None,
        max_turns: int = 6,
        web_search: bool = False,
        max_tokens: int = 16000,
    ) -> ToolLoopResult: ...


def record_usage(
    purpose: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_creation_tokens: int,
    cache_read_tokens: int,
    started: float,
    request_id: str | None,
) -> None:
    entry = current_ledger().record(
        purpose=purpose,
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_creation_tokens=cache_creation_tokens,
        cache_read_tokens=cache_read_tokens,
        latency_ms=(time.perf_counter() - started) * 1000,
    )
    log.info(
        "llm_call",
        purpose=purpose,
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens,
        cost_usd=round(entry.cost_usd, 6),
        request_id=request_id,
    )


def record_fee(purpose: str, label: str, cost: float) -> None:
    """Record a non-token charge (e.g. a hosted web search call) in the request's ledger."""
    current_ledger().record_fee(purpose=purpose, label=label, cost=cost)
    log.info("llm_fee", purpose=purpose, label=label, cost_usd=round(cost, 6))


def build_llm(settings: Settings | None = None) -> LLM:
    settings = settings or get_settings()
    if settings.llm_provider == "openai":
        from eip.llm.openai_client import OpenAILLM

        return OpenAILLM(settings)
    return ClaudeLLM(settings)


# =========================================================================== Claude

# Models that accept the server-side `fallbacks` parameter.
_FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5", "claude-opus-5", "claude-fable-5-2"}
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


class ClaudeLLM:
    """Claude via the Anthropic SDK: structured outputs, prompt caching, refusal fallbacks."""

    def __init__(self, settings: Settings | None = None, client: Any | None = None) -> None:
        import anthropic

        self._anthropic = anthropic
        self.settings = settings or get_settings()
        self.client = client or anthropic.AsyncAnthropic(
            max_retries=self.settings.llm_max_retries,
            timeout=self.settings.llm_timeout_seconds,
        )

    def model_for(self, tier: Tier) -> str:
        s = self.settings
        return {"primary": s.model_primary, "balanced": s.model_balanced, "fast": s.model_fast}[
            tier
        ]

    def _common_kwargs(self, model: str, system: str, effort: Effort | None) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": model,
            # Stable system prompts are cached; volatile content goes in messages.
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        }
        if effort:
            kwargs["output_config"] = {"effort": effort}
        if self.settings.llm_enable_fallbacks and model in _FALLBACK_MODELS:
            kwargs["betas"] = [_FALLBACK_BETA]
            kwargs["fallbacks"] = "default"
        return kwargs

    async def _call(self, fn: Callable[..., Awaitable[Any]], purpose: str, **kwargs: Any) -> Any:
        a = self._anthropic
        started = time.perf_counter()
        try:
            response = await fn(**kwargs)
        except TypeError as exc:
            if "authentication method" in str(exc):
                raise LLMNotConfiguredError("Set ANTHROPIC_API_KEY") from exc
            raise
        except a.AuthenticationError as exc:
            raise LLMNotConfiguredError(str(exc)) from exc
        except a.RateLimitError as exc:
            raise LLMRateLimitError(str(exc), exc.response.headers.get("retry-after")) from exc
        except a.APIError as exc:
            raise LLMProviderError(str(exc)) from exc
        u = response.usage
        record_usage(
            purpose,
            response.model,
            u.input_tokens or 0,
            u.output_tokens or 0,
            getattr(u, "cache_creation_input_tokens", 0) or 0,
            getattr(u, "cache_read_input_tokens", 0) or 0,
            started,
            getattr(response, "_request_id", None),
        )
        if response.stop_reason == "refusal":
            details = response.stop_details
            raise LLMRefusalError(
                f"Model declined ({purpose}); category={getattr(details, 'category', None)}"
            )
        if response.stop_reason == "max_tokens":
            log.warning("llm_max_tokens", purpose=purpose)
        return response

    async def structured(
        self, *, tier, system, prompt, schema, purpose, effort=None, max_tokens=8000
    ):
        model = self.model_for(tier)
        with span("llm.structured", provider="anthropic", purpose=purpose, model=model):
            response = await self._call(
                self.client.beta.messages.parse,
                purpose,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
                output_format=schema,
                **self._common_kwargs(model, system, effort),
            )
            if response.parsed_output is None:
                raise LLMProviderError(f"No structured output returned for {purpose}")
            return response.parsed_output

    async def text(self, *, tier, system, prompt, purpose, effort=None, max_tokens=8000) -> str:
        model = self.model_for(tier)
        with span("llm.text", provider="anthropic", purpose=purpose, model=model):
            response = await self._call(
                self.client.beta.messages.create,
                purpose,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
                **self._common_kwargs(model, system, effort),
            )
            return "".join(b.text for b in response.content if b.type == "text")

    async def tool_loop(
        self,
        *,
        tier,
        system,
        prompt,
        tools,
        execute,
        purpose,
        effort=None,
        max_turns=6,
        web_search=False,
        max_tokens=16000,
    ) -> ToolLoopResult:
        model = self.model_for(tier)
        defs: list[dict[str, Any]] = []
        for t in tools:
            d = {"name": t.name, "description": t.description, "input_schema": t.input_schema}
            if t.strict:
                d["strict"] = True
            defs.append(d)
        if web_search:
            defs.append({"type": "web_search_20260209", "name": "web_search", "max_uses": 5})

        messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        result = ToolLoopResult(final_text="")
        for turn in range(max_turns):
            result.turns = turn + 1
            with span("llm.tool_turn", provider="anthropic", purpose=purpose, turn=turn):
                response = await self._call(
                    self.client.beta.messages.create,
                    purpose,
                    max_tokens=max_tokens,
                    messages=messages,
                    tools=defs,
                    **self._common_kwargs(model, system, effort),
                )
            # Pass content back unchanged (keeps thinking / server-tool blocks valid).
            messages.append({"role": "assistant", "content": response.content})
            result.web_sources += _claude_web_citations(response.content)
            if response.stop_reason == "pause_turn":
                continue
            tool_uses = [b for b in response.content if b.type == "tool_use"]
            if response.stop_reason != "tool_use" or not tool_uses:
                result.final_text = "".join(b.text for b in response.content if b.type == "text")
                return result

            async def _run(block: Any) -> dict[str, Any]:
                args = block.input if isinstance(block.input, dict) else json.loads(block.input)
                output, is_error = await execute(block.name, args)
                res = {"type": "tool_result", "tool_use_id": block.id, "content": output}
                if is_error:
                    res["is_error"] = True
                return res

            # All results for parallel calls go back in a single user message.
            results = await asyncio.gather(*(_run(b) for b in tool_uses))
            messages.append({"role": "user", "content": list(results)})
        log.warning("tool_loop_max_turns", purpose=purpose, provider="anthropic")
        return result


def _claude_web_citations(content: list[Any]) -> list[dict[str, str]]:
    found: list[dict[str, str]] = []
    for block in content:
        if getattr(block, "type", None) != "text":
            continue
        for c in getattr(block, "citations", None) or []:
            url = getattr(c, "url", None)
            if url:
                found.append(
                    {
                        "url": url,
                        "title": getattr(c, "title", None) or url,
                        "cited_text": getattr(c, "cited_text", "") or "",
                        "excerpt": "source_quote",
                    }
                )
    return found
