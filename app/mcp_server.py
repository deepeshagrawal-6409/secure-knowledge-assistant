"""MCP Server exposing search_knowledge, get_document_section, and list_sources."""

import os
import tempfile
import time
from contextvars import ContextVar
from typing import Any, Optional

from mcp.server.fastmcp import FastMCP

from app.audit import log_audit_event
from app.auth import AuthError, authenticate_api_key
from app.config import Settings, get_settings
from app.retrieval import KnowledgeStore

# Populated by HTTP/SSE transport middleware from request headers
current_api_key_ctx: ContextVar[Optional[str]] = ContextVar("current_api_key_ctx", default=None)


class MCPToolService:
    """Server-side RBAC-enforced implementation of the three MCP tools."""

    def __init__(self, store: KnowledgeStore, settings: Optional[Settings] = None) -> None:
        self.store = store
        self.settings = settings or get_settings()

    def _resolve_key(self, api_key: Optional[str]) -> str:
        return api_key if api_key is not None else (current_api_key_ctx.get() or "")

    def search_knowledge(
        self,
        query: str,
        api_key: Optional[str] = None,
    ) -> dict[str, Any]:
        """Search documents allowed for the caller's API-key-resolved team."""
        try:
            auth = authenticate_api_key(self._resolve_key(api_key))
        except AuthError as exc:
            log_audit_event(
                team="anonymous",
                tool="search_knowledge",
                query=query,
                outcome="unauthorized_401",
            )
            raise exc

        chunks = self.store.search(query=query, allowed_teams=auth.allowed_teams)
        if not chunks:
            log_audit_event(
                team=auth.team,
                tool="search_knowledge",
                query=query,
                outcome="not_found",
            )
            return {"status": "not_found", "message": self.settings.standard_not_found, "results": []}

        log_audit_event(
            team=auth.team,
            tool="search_knowledge",
            query=query,
            outcome=f"found_{len(chunks)}",
        )
        return {
            "status": "ok",
            "results": [
                {
                    "doc_id": c.doc_id,
                    "title": c.title,
                    "section": c.section,
                    "chapter": c.chapter,
                    "version": c.version,
                    "date": c.date,
                    "content": c.raw_text,
                    "score": round(c.score, 4),
                }
                for c in chunks
            ],
        }

    def get_document_section(
        self,
        doc_id: str,
        section: str,
        api_key: Optional[str] = None,
    ) -> dict[str, Any]:
        """Fetch a specific document section with uniform not-found behavior and timing."""
        start = time.perf_counter()
        try:
            auth = authenticate_api_key(self._resolve_key(api_key))
        except AuthError as exc:
            log_audit_event(
                team="anonymous",
                tool="get_document_section",
                query=f"{doc_id}/{section}",
                outcome="unauthorized_401",
            )
            raise exc

        chunk = self.store.get_document_section(
            doc_id=doc_id,
            section=section,
            allowed_teams=auth.allowed_teams,
        )

        # Normalize minimum response time (~10ms) so restricted vs non-existent IDs have similar timing
        elapsed = time.perf_counter() - start
        if elapsed < 0.01:
            time.sleep(0.01 - elapsed)

        if chunk is None:
            log_audit_event(
                team=auth.team,
                tool="get_document_section",
                query=f"{doc_id}/{section}",
                outcome="not_found",
            )
            return {
                "status": "not_found",
                "message": self.settings.standard_not_found,
            }

        log_audit_event(
            team=auth.team,
            tool="get_document_section",
            query=f"{doc_id}/{section}",
            outcome="found",
        )
        return {
            "status": "ok",
            "doc_id": chunk.doc_id,
            "title": chunk.title,
            "section": chunk.section,
            "chapter": chunk.chapter,
            "version": chunk.version,
            "content": chunk.raw_text,
        }

    def list_sources(self, api_key: Optional[str] = None) -> dict[str, Any]:
        """List active documents visible to the caller's team."""
        try:
            auth = authenticate_api_key(self._resolve_key(api_key))
        except AuthError as exc:
            log_audit_event(
                team="anonymous",
                tool="list_sources",
                query="*",
                outcome="unauthorized_401",
            )
            raise exc

        sources = self.store.list_sources(allowed_teams=auth.allowed_teams)
        log_audit_event(
            team=auth.team,
            tool="list_sources",
            query="*",
            outcome=f"listed_{len(sources)}",
        )
        return {
            "status": "ok",
            "sources": [
                {
                    "doc_id": s.doc_id,
                    "title": s.title,
                    "team": s.team,
                    "version": s.version,
                    "date": s.date,
                }
                for s in sources
            ],
        }


def create_mcp_server(service: MCPToolService) -> FastMCP:
    """Bind MCPToolService methods onto a FastMCP server instance."""
    mcp = FastMCP("SecureKnowledgeAssistant")

    @mcp.tool()
    def search_knowledge(query: str) -> dict[str, Any]:
        """Search company knowledge base documents allowed for your API key's team."""
        return service.search_knowledge(query=query)

    @mcp.tool()
    def get_document_section(doc_id: str, section: str) -> dict[str, Any]:
        """Retrieve a specific section from a company document by doc_id and section name."""
        return service.get_document_section(doc_id=doc_id, section=section)

    @mcp.tool()
    def list_sources() -> dict[str, Any]:
        """List all company documents accessible to your API key's team."""
        return service.list_sources()

    return mcp


def run_stdio_server() -> None:
    """Run the MCP server over stdio using MCP_API_KEY for server-side RBAC."""
    api_key = os.getenv("MCP_API_KEY", "").strip()
    if api_key:
        current_api_key_ctx.set(api_key)

    base_settings = get_settings()
    with tempfile.TemporaryDirectory(prefix="chroma_mcp_") as tmp_chroma:
        settings = base_settings.model_copy(update={"chroma_dir": tmp_chroma})
        store = KnowledgeStore(settings=settings)
        service = MCPToolService(store=store, settings=settings)
        mcp = create_mcp_server(service)
        mcp.run(transport="stdio")


if __name__ == "__main__":
    run_stdio_server()
