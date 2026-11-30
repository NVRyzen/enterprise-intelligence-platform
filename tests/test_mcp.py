"""MCP server tests using the in-memory MCP client transport."""

from mcp.client import Client

from eip.mcp_integration.server import create_mcp_server
from eip.security.auth import create_access_token
from eip.security.principal import Clearance
from tests.conftest import make_principal


def _text(result) -> str:
    return "\n".join(getattr(b, "text", "") for b in result.content)


async def test_mcp_tools_are_permission_aware(services, settings, monkeypatch):
    server = create_mcp_server(settings, services=services)

    viewer = make_principal(user_id="carol", roles=["viewer"], clearance=Clearance.INTERNAL)
    monkeypatch.setenv("EIP_MCP_TOKEN", create_access_token(viewer, settings))
    async with Client(server) as client:
        names = {t.name for t in (await client.list_tools()).tools}
        assert {"search_knowledge_base", "run_analytics_sql"} <= names

        found = _text(
            await client.call_tool("search_knowledge_base", {"query": "Atlas uptime SLA"})
        )
        assert "99.95" in found and "untrusted_content" in found

        denied = _text(await client.call_tool("run_analytics_sql", {"sql": "SELECT * FROM sales"}))
        assert "Permission denied" in denied

    analyst = make_principal(
        user_id="bob", roles=["analyst"], department="finance", clearance=Clearance.CONFIDENTIAL
    )
    monkeypatch.setenv("EIP_MCP_TOKEN", create_access_token(analyst, settings))
    async with Client(server) as client:
        ok = _text(
            await client.call_tool("run_analytics_sql", {"sql": "SELECT COUNT(*) AS n FROM sales"})
        )
        assert "| 27 |" in ok
        sensitive = _text(
            await client.call_tool("run_analytics_sql", {"sql": "SELECT * FROM salaries"})
        )
        assert "require human approval" in sensitive
        unsafe = _text(await client.call_tool("run_analytics_sql", {"sql": "DROP TABLE sales"}))
        assert "rejected" in unsafe
