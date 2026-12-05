"""MCP server: same token and validator as the harness. Skipped if the mcp extra isn't installed."""
import asyncio
import json

import pytest

pytest.importorskip("mcp")
from harness.tools.mcp_server import build_server  # noqa: E402


def _text(result) -> dict:
    content = result.content if hasattr(result, "content") else result[0] if isinstance(result, tuple) else result
    return json.loads(content[0].text)


def test_mcp_lists_read_tools_only(rt):
    tools = asyncio.run(build_server(rt, "alice-dev-key").list_tools())
    assert {t.name for t in tools} == {"crm_get_account", "email_search"}


def test_mcp_uses_the_callers_token(rt):
    alice = build_server(rt, "alice-dev-key")
    bob = build_server(rt, "bob-dev-key")
    assert _text(asyncio.run(alice.call_tool("crm_get_account", {"account": "acme"})))["version"] == 3
    assert "no access" in _text(asyncio.run(bob.call_tool("crm_get_account", {"account": "acme"})))["error"]


def test_mcp_needs_a_valid_key(rt):
    from harness.gateway import GatewayError
    with pytest.raises(GatewayError):
        build_server(rt, "wrong")
