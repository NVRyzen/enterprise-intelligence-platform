"""OpenAI implementation of the ``LLM`` protocol.

* Structured outputs and plain text: Chat Completions
  (``chat.completions.parse(response_format=<Pydantic model>)``).
* Tool loop (research agent): the **Responses API**, so OpenAI's hosted ``web_search`` tool
  can run alongside our function tools. Function tools still execute in *our* process
  (permission checks, injection screening, audit); web search runs on OpenAI's side and
  its sources come back as ``url_citation`` annotations.
  Calls are stateless (``store=False``); reasoning items are carried between turns as
  encrypted content, so no conversation state is kept server-side.
* Effort maps to ``reasoning_effort`` / ``reasoning.effort`` on reasoning models.
* Prompt caching is automatic on OpenAI; a stable ``prompt_cache_key`` per purpose improves
  cache routing, and cached prompt tokens are priced separately in the cost ledger.
* Each hosted web search is also recorded in the ledger as a per-call fee
  (``EIP_OPENAI_WEB_SEARCH_COST_PER_CALL``).
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Any

from eip.config import Settings, get_settings
from eip.llm.client import (
    Effort,
    LLMNotConfiguredError,
    LLMProviderError,
    LLMRateLimitError,
    LLMRefusalError,
    Tier,
    ToolLoopResult,
    record_fee,
    record_usage,
)
from eip.observability.tracing import log, span

_EFFORT_MAP = {"low": "low", "medium": "medium", "high": "high", "xhigh": "high", "max": "high"}


def _is_reasoning_model(model: str) -> bool:
    return model.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))


class OpenAILLM:
    def __init__(self, settings: Settings | None = None, client: Any | None = None) -> None:
        import openai

        self._openai = openai
        self.settings = settings or get_settings()
        self._client = client

    @property
    def client(self) -> Any:
        # Created lazily so the app (and seeding) can start without a key configured.
        if self._client is None:
            try:
                self._client = self._openai.AsyncOpenAI(
                    max_retries=self.settings.llm_max_retries,
                    timeout=self.settings.llm_timeout_seconds,
                )
            except self._openai.OpenAIError as exc:  # raised when OPENAI_API_KEY is missing
                raise LLMNotConfiguredError("Set OPENAI_API_KEY") from exc
        return self._client

    def model_for(self, tier: Tier) -> str:
        s = self.settings
        return {
            "primary": s.openai_model_primary,
            "balanced": s.openai_model_balanced,
            "fast": s.openai_model_fast,
        }[tier]

    def _kwargs(self, model: str, effort: Effort | None, max_tokens: int, purpose: str) -> dict:
        kwargs: dict[str, Any] = {
            "model": model,
            "max_completion_tokens": max_tokens,
            "prompt_cache_key": f"eip-{purpose}",
        }
        if effort and _is_reasoning_model(model):
            kwargs["reasoning_effort"] = _EFFORT_MAP[effort]
        return kwargs

    async def _invoke(self, fn, purpose: str, **kwargs: Any) -> Any:
        """Call the SDK and map provider errors to the platform's LLM errors."""
        o = self._openai
        try:
            return await fn(**kwargs)
        except o.LengthFinishReasonError as exc:
            raise LLMProviderError(f"Output truncated ({purpose}); raise max_tokens") from exc
        except o.ContentFilterFinishReasonError as exc:
            raise LLMRefusalError(f"Content filter triggered ({purpose})") from exc
        except o.AuthenticationError as exc:
            raise LLMNotConfiguredError(str(exc)) from exc
        except o.RateLimitError as exc:
            raise LLMRateLimitError(str(exc), exc.response.headers.get("retry-after")) from exc
        except o.APIError as exc:
            raise LLMProviderError(str(exc)) from exc

    async def _call(self, fn, purpose: str, **kwargs: Any) -> Any:
        """Chat Completions call with usage accounting and refusal checks."""
        started = time.perf_counter()
        response = await self._invoke(fn, purpose, **kwargs)
        u = response.usage
        cached = 0
        if u is not None and u.prompt_tokens_details is not None:
            cached = u.prompt_tokens_details.cached_tokens or 0
        record_usage(
            purpose,
            response.model,
            (u.prompt_tokens - cached) if u else 0,
            u.completion_tokens if u else 0,
            0,
            cached,
            started,
            getattr(response, "_request_id", None),
        )
        choice = response.choices[0]
        if getattr(choice.message, "refusal", None):
            raise LLMRefusalError(f"Model declined ({purpose}): {choice.message.refusal}")
        if choice.finish_reason == "length":
            log.warning("llm_max_tokens", purpose=purpose)
        return response

    async def structured(
        self, *, tier, system, prompt, schema, purpose, effort=None, max_tokens=8000
    ):
        model = self.model_for(tier)
        with span("llm.structured", provider="openai", purpose=purpose, model=model):
            response = await self._call(
                self.client.chat.completions.parse,
                purpose,
                messages=[
                    {"role": "developer", "content": system},
                    {"role": "user", "content": prompt},
                ],
                response_format=schema,
                **self._kwargs(model, effort, max_tokens, purpose),
            )
            parsed = response.choices[0].message.parsed
            if parsed is None:
                raise LLMProviderError(f"No structured output returned for {purpose}")
            return parsed

    async def text(self, *, tier, system, prompt, purpose, effort=None, max_tokens=8000) -> str:
        model = self.model_for(tier)
        with span("llm.text", provider="openai", purpose=purpose, model=model):
            response = await self._call(
                self.client.chat.completions.create,
                purpose,
                messages=[
                    {"role": "developer", "content": system},
                    {"role": "user", "content": prompt},
                ],
                **self._kwargs(model, effort, max_tokens, purpose),
            )
            return response.choices[0].message.content or ""

    async def _respond(self, purpose: str, **kwargs: Any) -> Any:
        """Responses API call with usage accounting and refusal checks."""
        started = time.perf_counter()
        response = await self._invoke(self.client.responses.create, purpose, **kwargs)
        u = response.usage
        cached = 0
        if u is not None and u.input_tokens_details is not None:
            cached = u.input_tokens_details.cached_tokens or 0
        record_usage(
            purpose,
            response.model,
            (u.input_tokens - cached) if u else 0,
            u.output_tokens if u else 0,
            0,
            cached,
            started,
            getattr(response, "_request_id", None),
        )
        for item in response.output:
            if item.type == "message":
                for part in item.content:
                    if part.type == "refusal":
                        raise LLMRefusalError(f"Model declined ({purpose}): {part.refusal}")
        if response.status == "incomplete":
            reason = getattr(response.incomplete_details, "reason", None)
            log.warning("llm_incomplete", purpose=purpose, reason=reason)
        return response

    def _web_search_tool(self) -> dict[str, Any]:
        tool: dict[str, Any] = {"type": "web_search"}
        if self.settings.research_web_allowed_domains:
            tool["filters"] = {"allowed_domains": list(self.settings.research_web_allowed_domains)}
        return tool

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
        defs: list[dict[str, Any]] = [
            {
                "type": "function",
                "name": t.name,
                "description": t.description,
                "parameters": t.input_schema,
                "strict": t.strict,
            }
            for t in tools
        ]
        if web_search:
            defs.append(self._web_search_tool())

        kwargs: dict[str, Any] = {
            "model": model,
            "instructions": system,
            "tools": defs,
            "max_output_tokens": max_tokens,
            "prompt_cache_key": f"eip-{purpose}",
            "store": False,
        }
        if _is_reasoning_model(model):
            kwargs["include"] = ["reasoning.encrypted_content"]
            if effort:
                kwargs["reasoning"] = {"effort": _EFFORT_MAP[effort]}

        conversation: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        result = ToolLoopResult(final_text="")
        for turn in range(max_turns):
            result.turns = turn + 1
            with span("llm.tool_turn", provider="openai", purpose=purpose, turn=turn):
                response = await self._respond(purpose, input=conversation, **kwargs)

            searches = sum(1 for item in response.output if item.type == "web_search_call")
            if searches:
                record_fee(
                    "web_search",
                    "openai-web-search",
                    searches * self.settings.openai_web_search_cost_per_call,
                )
            result.web_sources += _url_citations(response.output)

            calls = [item for item in response.output if item.type == "function_call"]
            if not calls:
                result.final_text = response.output_text or ""
                return result

            # Carry every output item (reasoning, web searches, calls) into the next turn.
            conversation += [item.model_dump(exclude_none=True) for item in response.output]

            async def _run(call: Any) -> dict[str, Any]:
                try:
                    args = json.loads(call.arguments or "{}")
                except json.JSONDecodeError as exc:
                    output = f"Error: invalid JSON arguments ({exc})"
                else:
                    output, is_error = await execute(call.name, args)
                    if is_error and not output.startswith("Error"):
                        output = f"Error: {output}"
                return {"type": "function_call_output", "call_id": call.call_id, "output": output}

            conversation += await asyncio.gather(*(_run(c) for c in calls))
        log.warning("tool_loop_max_turns", purpose=purpose, provider="openai")
        return result


_PAREN_LINK = re.compile(r"\s*\(\[[^\]]*\]\([^)]*\)\)")
_MD_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
MAX_EXCERPT_CHARS = 1500


def _cited_passage(text: str, start: int, end: int) -> str:
    """The line/paragraph a citation supports, with link markup removed.

    OpenAI's ``url_citation`` indices point at the inline link itself (e.g.
    ``([site.com](https://...))``), so the claim is the surrounding line, not the span.
    """
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", end)
    line = text[line_start : line_end if line_end != -1 else len(text)]
    line = _MD_LINK.sub(r"\1", _PAREN_LINK.sub("", line))
    return line.strip(" -*\t")


def _url_citations(output: list[Any]) -> list[dict[str, str]]:
    """One entry per cited URL, carrying every passage of the answer that cites it."""
    by_url: dict[str, dict[str, Any]] = {}
    for item in output:
        if item.type != "message":
            continue
        for part in item.content:
            if part.type != "output_text":
                continue
            for ann in part.annotations or []:
                if ann.type != "url_citation":
                    continue
                title = " ".join((ann.title or ann.url).replace("#", " ").split())[:200]
                entry = by_url.setdefault(ann.url, {"title": title, "passages": []})
                passage = _cited_passage(part.text, ann.start_index, ann.end_index)
                if passage and passage not in entry["passages"]:
                    entry["passages"].append(passage)
    return [
        {
            "url": url,
            "title": e["title"],
            "cited_text": "\n".join(e["passages"])[:MAX_EXCERPT_CHARS],
            # OpenAI returns URLs + the model's own cited statements, not page text.
            "excerpt": "model_summary",
        }
        for url, e in by_url.items()
        if e["passages"]
    ]
