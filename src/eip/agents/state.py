"""Shared state flowing through the LangGraph supervisor graph."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class Evidence(TypedDict):
    source_id: str  # e.g. D1, Q1, R1 — what the synthesiser cites
    kind: str  # document | sql | research | tool
    title: str
    text: str
    ref: dict[str, Any]  # chunk/document ids, SQL, URL...


class AgentOutput(TypedDict, total=False):
    agent: str
    summary: str
    evidence: list[Evidence]
    data: dict[str, Any]
    error: str | None
    pending_action: dict[str, Any] | None  # an action that needs human approval first


class GraphState(TypedDict, total=False):
    request_id: str
    query: str
    principal: dict[str, Any]
    filters: dict[str, Any] | None

    blocked: dict[str, Any] | None
    plan: dict[str, Any]
    agent_outputs: Annotated[list[AgentOutput], operator.add]
    action_decisions: list[dict[str, Any]]

    attempts: int
    feedback: str | None
    draft: dict[str, Any]
    verification: dict[str, Any]
    answer_review: dict[str, Any] | None
    final: dict[str, Any]
