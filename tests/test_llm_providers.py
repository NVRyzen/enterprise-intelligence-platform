"""Provider clients exercised against mocked HTTP (no network, no API spend)."""

import json

import httpx2 as httpx
import pytest
from openai import AsyncOpenAI, DefaultAsyncHttpxClient

from eip.agents.research_agent import run_research_agent
from eip.llm.client import LLMNotConfiguredError, ToolSpec, build_llm
from eip.llm.openai_client import OpenAILLM
from eip.llm.pricing import cost_usd
from eip.observability.costs import CostLedger, bind_ledger, reset_ledger
from eip.retrieval.rewrite import QueryRewrite


def _completion(message: dict, finish: str = "stop", cached: int = 0) -> dict:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-5-mini-2025-08-07",
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {
            "prompt_tokens": 1000,
            "completion_tokens": 100,
            "total_tokens": 1100,
            "prompt_tokens_details": {"cached_tokens": cached},
        },
    }


def _llm(settings, responses: list[dict], seen: list[dict]) -> OpenAILLM:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=responses[len(seen) - 1])

    client = AsyncOpenAI(
        api_key="test", http_client=DefaultAsyncHttpxClient(transport=httpx.MockTransport(handler))
    )
    return OpenAILLM(settings.model_copy(update={"llm_provider": "openai"}), client=client)


async def test_openai_structured_output_and_cost(settings):
    seen: list[dict] = []
    payload = {"rewritten": "password length", "sub_queries": [], "keywords": ["password"]}
    llm = _llm(
        settings,
        [_completion({"role": "assistant", "content": json.dumps(payload)}, cached=400)],
        seen,
    )
    ledger = CostLedger()
    token = bind_ledger(ledger)
    try:
        out = await llm.structured(
            tier="fast", system="sys", prompt="q", schema=QueryRewrite, purpose="t", effort="low"
        )
    finally:
        reset_ledger(token)
    assert out.rewritten == "password length"
    body = seen[0]
    assert body["model"] == "gpt-5-nano" and body["reasoning_effort"] == "low"
    assert body["response_format"]["type"] == "json_schema"
    assert body["messages"][0]["role"] == "developer"
    entry = ledger.entries[0]
    assert entry.input_tokens == 600 and entry.cache_read_tokens == 400
    # dated snapshot priced as gpt-5-mini: 600*0.25 + 400*0.025 + 100*2.0 per 1M
    assert entry.cost_usd == pytest.approx((600 * 0.25 + 400 * 0.025 + 100 * 2.0) / 1e6)


def _response(output: list[dict], text: str = "") -> dict:
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 0,
        "model": "gpt-5-mini-2025-08-07",
        "status": "completed",
        "output": output,
        "output_text": text,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": {
            "input_tokens": 1000,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 100,
            "output_tokens_details": {"reasoning_tokens": 50},
            "total_tokens": 1100,
        },
    }


async def test_openai_tool_loop_with_web_search(settings):
    seen: list[dict] = []
    turn1 = _response(
        [
            {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc"},
            {
                "type": "web_search_call",
                "id": "ws_1",
                "status": "completed",
                "action": {"type": "search", "query": "atlas news"},
            },
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "c1",
                "name": "a",
                "arguments": '{"x": 1}',
                "status": "completed",
            },
            {
                "type": "function_call",
                "id": "fc_2",
                "call_id": "c2",
                "name": "b",
                "arguments": "{}",
                "status": "completed",
            },
        ]
    )
    claim = "Atlas launched a new connector."
    link = " ([news.example.com](https://news.example.com/a))"
    answer = f"Intro line.\n- {claim}{link}\n- Unrelated line."
    turn2 = _response(
        [
            {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "content": [
                    {
                        "type": "output_text",
                        "text": answer,
                        "annotations": [
                            {
                                "type": "url_citation",
                                "url": "https://news.example.com/a",
                                "title": "Atlas news",
                                # OpenAI's indices cover the inline link, not the claim
                                "start_index": answer.index(link) + 1,
                                "end_index": answer.index(link) + len(link),
                            }
                        ],
                    }
                ],
            }
        ],
        text=answer,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/responses")
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=[turn1, turn2][len(seen) - 1])

    client = AsyncOpenAI(
        api_key="test", http_client=DefaultAsyncHttpxClient(transport=httpx.MockTransport(handler))
    )
    s = settings.model_copy(
        update={"llm_provider": "openai", "research_web_allowed_domains": ["example.com"]}
    )
    llm = OpenAILLM(s, client=client)
    executed = []

    async def execute(name, args):
        executed.append((name, args))
        return (f"out-{name}", name == "b")

    ledger = CostLedger()
    token = bind_ledger(ledger)
    try:
        res = await llm.tool_loop(
            tier="balanced",
            system="s",
            prompt="p",
            purpose="research",
            effort="medium",
            tools=[ToolSpec("a", "A", {"type": "object", "properties": {}}, strict=True)],
            execute=execute,
            web_search=True,
        )
    finally:
        reset_ledger(token)

    assert res.final_text == answer and res.turns == 2
    assert sorted(executed) == [("a", {"x": 1}), ("b", {})]
    first = seen[0]
    assert first["store"] is False and first["include"] == ["reasoning.encrypted_content"]
    assert first["reasoning"] == {"effort": "medium"}
    assert {"type": "web_search", "filters": {"allowed_domains": ["example.com"]}} in first["tools"]
    assert first["tools"][0]["strict"] is True
    # turn 2 carries reasoning + web search + calls forward, plus one output per call
    types = [item.get("type") for item in seen[1]["input"]]
    assert types.count("reasoning") == 1 and types.count("web_search_call") == 1
    outputs = {
        i["call_id"]: i["output"]
        for i in seen[1]["input"]
        if i.get("type") == "function_call_output"
    }
    assert outputs["c1"] == "out-a" and outputs["c2"].startswith("Error")
    assert res.web_sources == [
        {
            "url": "https://news.example.com/a",
            "title": "Atlas news",
            "cited_text": claim,
            "excerpt": "model_summary",
        }
    ]
    fees = [e for e in ledger.entries if e.purpose == "web_search"]
    assert len(fees) == 1 and fees[0].cost_usd == pytest.approx(0.01)


async def test_openai_missing_key_maps_to_not_configured(settings, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    llm = build_llm(settings.model_copy(update={"llm_provider": "openai"}))
    with pytest.raises(LLMNotConfiguredError):
        await llm.text(tier="fast", system="s", prompt="p", purpose="t")


async def test_research_agent_executes_permitted_tools(services, fake_llm, admin):
    fake_llm.tool_calls = [("search_knowledge_base", {"query": "Atlas uptime", "top_k": 3})]
    out = await run_research_agent(
        fake_llm, services.settings, services.tools, admin, "What uptime does Atlas offer?"
    )
    assert out["error"] is None
    assert out["evidence"] and "99.95" in out["evidence"][0]["text"]
    assert out["data"]["tool_calls"][0]["ok"] is True


async def test_research_agent_tool_permission_denied(services, fake_llm):
    from eip.security.principal import Clearance
    from tests.conftest import make_principal

    viewer = make_principal(roles=["viewer"], clearance=Clearance.INTERNAL)
    fake_llm.tool_calls = [("run_analytics_sql", {"sql": "SELECT 1"})]
    out = await run_research_agent(fake_llm, services.settings, services.tools, viewer, "q")
    assert out["evidence"] == [] and out["data"]["tool_calls"][0]["ok"] is False


def test_unknown_model_uses_conservative_price():
    assert cost_usd("some-new-model", 1_000_000, 0) == 5.0
