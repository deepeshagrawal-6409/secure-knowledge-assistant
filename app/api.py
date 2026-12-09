"""FastAPI application exposing POST /ask and authenticated MCP endpoints."""

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from app.agent import KnowledgeAgent
from app.audit import log_audit_event
from app.auth import AuthContext, AuthError, authenticate_api_key
from app.config import get_settings
from app.mcp_server import MCPToolService, create_mcp_server, current_api_key_ctx
from app.retrieval import KnowledgeStore


class AskRequest(BaseModel):
    """Request body for POST /ask."""

    question: str = Field(..., min_length=1, max_length=2000)


class AskResponse(BaseModel):
    """Response body for POST /ask."""

    answer: str
    citations: list[dict[str, str]]
    outcome: str


class SearchToolRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)


class SectionToolRequest(BaseModel):
    doc_id: str = Field(..., min_length=1, max_length=200)
    section: str = Field(..., min_length=1, max_length=200)


def _extract_api_key(
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
) -> Optional[str]:
    return x_api_key or authorization


def require_auth(
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
) -> AuthContext:
    """FastAPI dependency that enforces server-side API key authentication."""
    raw_key = _extract_api_key(x_api_key=x_api_key, authorization=authorization)
    try:
        return authenticate_api_key(raw_key)
    except AuthError as exc:
        log_audit_event(
            team="anonymous",
            tool="auth",
            query="",
            outcome="unauthorized_401",
        )
        raise HTTPException(status_code=401, detail=exc.detail) from exc


def create_app(
    store: Optional[KnowledgeStore] = None,
    agent: Optional[KnowledgeAgent] = None,
) -> FastAPI:
    """Application factory so tests and production share identical wiring."""
    settings = get_settings()
    knowledge_store = store or KnowledgeStore(settings=settings)
    knowledge_agent = agent or KnowledgeAgent(store=knowledge_store, settings=settings)
    mcp_service = MCPToolService(store=knowledge_store, settings=settings)
    mcp_server = create_mcp_server(mcp_service)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield

    app = FastAPI(
        title="Secure Knowledge Assistant",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.store = knowledge_store
    app.state.agent = knowledge_agent
    app.state.mcp_service = mcp_service

    @app.middleware("http")
    async def mcp_auth_middleware(request: Request, call_next):
        """Enforce API key auth on mounted /mcp SSE transport."""
        if request.url.path.startswith("/mcp"):
            raw_key = request.headers.get("X-API-Key") or request.headers.get("Authorization")
            try:
                authenticate_api_key(raw_key)
            except AuthError as exc:
                log_audit_event(
                    team="anonymous",
                    tool="mcp_transport",
                    query=request.url.path,
                    outcome="unauthorized_401",
                )
                return JSONResponse(status_code=401, content={"detail": exc.detail})
            token = current_api_key_ctx.set(raw_key)
            try:
                return await call_next(request)
            finally:
                current_api_key_ctx.reset(token)
        return await call_next(request)

    @app.get("/", response_class=HTMLResponse)
    def root() -> HTMLResponse:
        ui_path = Path(__file__).resolve().parent / "ui.html"
        return HTMLResponse(content=ui_path.read_text(encoding="utf-8"))

    @app.get("/audit-preview")
    def audit_preview() -> dict[str, Any]:
        log_path = Path(settings.audit_log_path)
        if not log_path.exists():
            return {"entries": []}
        lines = log_path.read_text(encoding="utf-8").splitlines()[-15:]
        entries = [json.loads(line) for line in lines if line.strip()]
        return {"entries": list(reversed(entries))}

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "documents_indexed": len(knowledge_store.corpus.documents),
            "chunks_indexed": len(knowledge_store.corpus.chunks),
            "chunk_mode": knowledge_store.chunk_mode,
        }

    @app.post("/ask", response_model=AskResponse)
    def ask(
        payload: AskRequest,
        auth: AuthContext = Depends(require_auth),
    ) -> AskResponse:
        result = knowledge_agent.ask(question=payload.question, auth=auth)
        log_audit_event(
            team=auth.team,
            tool="post_ask",
            query=payload.question,
            outcome=result["outcome"],
        )
        return AskResponse(
            answer=result["answer"],
            citations=result["citations"],
            outcome=result["outcome"],
        )

    @app.post("/tools/search_knowledge")
    def tool_search_knowledge(
        payload: SearchToolRequest,
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
        authorization: Optional[str] = Header(default=None, alias="Authorization"),
    ) -> dict[str, Any]:
        raw_key = _extract_api_key(x_api_key=x_api_key, authorization=authorization)
        try:
            return mcp_service.search_knowledge(query=payload.query, api_key=raw_key or "")
        except AuthError as exc:
            raise HTTPException(status_code=401, detail=exc.detail) from exc

    @app.post("/tools/get_document_section")
    def tool_get_document_section(
        payload: SectionToolRequest,
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
        authorization: Optional[str] = Header(default=None, alias="Authorization"),
    ) -> dict[str, Any]:
        raw_key = _extract_api_key(x_api_key=x_api_key, authorization=authorization)
        try:
            return mcp_service.get_document_section(
                doc_id=payload.doc_id,
                section=payload.section,
                api_key=raw_key or "",
            )
        except AuthError as exc:
            raise HTTPException(status_code=401, detail=exc.detail) from exc

    @app.get("/tools/list_sources")
    def tool_list_sources(
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
        authorization: Optional[str] = Header(default=None, alias="Authorization"),
    ) -> dict[str, Any]:
        raw_key = _extract_api_key(x_api_key=x_api_key, authorization=authorization)
        try:
            return mcp_service.list_sources(api_key=raw_key or "")
        except AuthError as exc:
            raise HTTPException(status_code=401, detail=exc.detail) from exc

    # Mount MCP SSE app for Claude / MCP clients
    try:
        app.mount("/mcp", mcp_server.sse_app())
    except Exception:
        pass

    return app


app = create_app()
