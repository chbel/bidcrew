"""MCP server exposing the company document search.

Run over stdio:            bidcrew-mcp            (or: python -m bidcrew.mcp_server)
Over HTTP (with the API):  POST https://<your-app>/mcp/   (Authorization: Bearer <APP_ACCESS_TOKEN>)
"""

from __future__ import annotations

from typing import Any

from mcp.server.mcpserver import MCPServer

from .rag.search import DocSearch

MAX_QUERY_CHARS = 500


def build_mcp_server(search: DocSearch) -> MCPServer:
    server = MCPServer(
        "bidcrew-company-docs",
        instructions="Search the company's knowledge base. Every result has an id usable as a citation.",
    )

    @server.tool()
    def search_company_docs(query: str, k: int = 5) -> list[dict[str, Any]]:
        """Search the company documents; returns passages with citation ids (<doc>#c<n>) and scores."""
        hits = search.search(query[:MAX_QUERY_CHARS], max(1, min(k, 10)))
        return [h.model_dump() for h in hits]

    @server.tool()
    def get_chunk(chunk_id: str) -> dict[str, Any] | None:
        """Return the full passage for a citation id such as 'service_levels#c1'."""
        chunk = search.get(chunk_id[:120])
        return chunk.model_dump() if chunk else None

    return server


def main() -> None:
    from .config import get_settings
    from .runtime import build_search

    build_mcp_server(build_search(get_settings())).run("stdio")


if __name__ == "__main__":
    main()
