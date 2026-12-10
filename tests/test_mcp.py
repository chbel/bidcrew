import asyncio

from fastapi.testclient import TestClient
from mcp import Client

from bidcrew.agents.retriever import run_retriever
from bidcrew.api import create_app
from bidcrew.mcp_server import build_mcp_server
from bidcrew.rag.search import McpDocSearch
from bidcrew.schemas import Requirement

from .helpers import fake_runtime


def test_mcp_server_lists_and_runs_search_tool():
    server = build_mcp_server(fake_runtime().search)

    async def go():
        async with Client(server) as c:
            tools = {t.name for t in (await c.list_tools()).tools}
            res = await c.call_tool("search_company_docs", {"query": "ISO/IEC 27001 certification", "k": 2})
            chunk = await c.call_tool("get_chunk", {"chunk_id": "service_levels#c1"})
            return tools, res, chunk

    tools, res, chunk = asyncio.run(go())
    assert tools == {"search_company_docs", "get_chunk"}
    hits = res.structured_content["result"]
    assert len(hits) == 2 and hits[0]["id"] == "security_and_certifications#c1"
    assert "99.9%" in chunk.structured_content["result"]["text"]


def test_retriever_can_use_the_mcp_server_as_its_search_backend():
    rt = fake_runtime()
    search = McpDocSearch(build_mcp_server(rt.search))
    req = Requirement(
        id="R-01", text="The tenderer must hold professional indemnity insurance of at least EUR 5 million."
    )
    evidence, _, _ = run_retriever(rt, [req], search=search)
    assert evidence["R-01"][0].doc == "insurance_and_finance"


def test_mcp_is_served_over_http_by_the_api():
    with TestClient(create_app(fake_runtime(), background=False)) as c:
        headers = {"Accept": "application/json, text/event-stream"}
        res = c.post(
            "/mcp/",
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "search_company_docs",
                    "arguments": {"query": "WCAG accessibility", "k": 1},
                },
            },
        )
    assert res.status_code == 200
    assert "accessibility#c" in res.text
