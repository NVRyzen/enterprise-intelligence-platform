"""Permission-aware tool registry for dynamic tool calling.

Tools come from two places:

* **Built-in tools** (knowledge search, analytics SQL, document catalogue) registered in
  ``builtin_tools.py``; the same tools are exposed to external clients by the MCP server.
* **External MCP servers** (``EIP_MCP_SERVERS_CONFIG``), discovered at startup via the
  MCP client and registered with the permission declared in config.

For each request the agent receives only ``registry.for_principal(principal)`` – the
tools the caller is entitled to – so the model cannot even see tools it may not use.
Every invocation is re-authorised, injection-scanned, and audited.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from eip.observability.tracing import log, span
from eip.security import injection
from eip.security.principal import Principal
from eip.security.rbac import Permission, has_permission

ToolHandler = Callable[[Principal, dict[str, Any]], Awaitable[str]]


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    handler: ToolHandler
    permission: Permission
    requires_approval: bool = False
    source: str = "builtin"

    def to_claude(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }


class ToolPermissionError(PermissionError):
    pass


@dataclass
class ToolCallRecord:
    name: str
    arguments: dict[str, Any]
    ok: bool
    injection_flagged: bool
    output_preview: str


@dataclass
class ToolRegistry:
    tools: dict[str, Tool] = field(default_factory=dict)

    def register(self, tool: Tool) -> None:
        if tool.name in self.tools:
            raise ValueError(f"Duplicate tool name: {tool.name}")
        self.tools[tool.name] = tool

    def for_principal(
        self, principal: Principal, *, include_approval_required: bool = False
    ) -> list[Tool]:
        return [
            t
            for t in self.tools.values()
            if has_permission(principal, t.permission)
            and (include_approval_required or not t.requires_approval)
        ]

    async def call(
        self, principal: Principal, name: str, arguments: dict[str, Any]
    ) -> tuple[str, ToolCallRecord]:
        tool = self.tools.get(name)
        if tool is None:
            raise KeyError(f"Unknown tool: {name}")
        if not has_permission(principal, tool.permission):
            raise ToolPermissionError(f"Not permitted to call {name}")
        if tool.requires_approval:
            raise ToolPermissionError(f"{name} requires human approval and cannot be auto-invoked")
        with span("tool.call", tool=name, source=tool.source, tenant=principal.tenant_id):
            output = await tool.handler(principal, arguments)
        scan = injection.scan(output)
        if scan.blocked:
            log.warning("tool_output_injection_blocked", tool=name, rules=scan.rules)
            output = "[Tool output withheld: possible prompt injection detected]"
        record = ToolCallRecord(
            name=name,
            arguments=arguments,
            ok=True,
            injection_flagged=scan.flagged,
            output_preview=output[:300],
        )
        return injection.wrap_untrusted(output, f"tool:{name}"), record


# --------------------------------------------------------------------------- external MCP


async def register_external_mcp_servers(registry: ToolRegistry, config_path: Path) -> list[str]:
    """Discover tools on external MCP servers and register proxies for them.

    Config format::

        {"servers": [
            {"name": "crm", "url": "http://crm-mcp:8080/mcp", "permission": "tools:external",
             "headers": {"Authorization": "Bearer ..."}, "requires_approval": false},
            {"name": "files", "command": "npx", "args": ["-y", "some-mcp-server"],
             "permission": "tools:external"}
        ]}
    """
    from mcp.client import Client
    from mcp.client.stdio import StdioServerParameters

    config = json.loads(config_path.read_text())
    registered: list[str] = []
    for server in config.get("servers", []):
        target: Any = (
            server["url"]
            if "url" in server
            else StdioServerParameters(command=server["command"], args=server.get("args", []))
        )
        permission = Permission(server.get("permission", Permission.TOOLS_EXTERNAL.value))
        try:
            async with Client(target) as client:
                listed = await client.list_tools()
        except Exception as exc:
            log.error("mcp_server_unavailable", server=server.get("name"), error=str(exc))
            continue
        for t in listed.tools:
            proxy_name = f"{server['name']}__{t.name}"[:64]

            def _make_handler(tool_name: str, tgt: Any) -> ToolHandler:
                async def handler(principal: Principal, args: dict[str, Any]) -> str:
                    async with Client(tgt) as c:
                        result = await c.call_tool(tool_name, args)
                    parts = [getattr(b, "text", "") for b in result.content]
                    text = "\n".join(p for p in parts if p)
                    if result.is_error:
                        raise RuntimeError(text or f"{tool_name} failed")
                    return text

                return handler

            registry.register(
                Tool(
                    name=proxy_name,
                    description=(t.description or t.name)[:1024],
                    input_schema=t.input_schema or {"type": "object", "properties": {}},
                    handler=_make_handler(t.name, target),
                    permission=permission,
                    requires_approval=bool(server.get("requires_approval", False)),
                    source=f"mcp:{server['name']}",
                )
            )
            registered.append(proxy_name)
    log.info("external_mcp_tools_registered", count=len(registered))
    return registered
