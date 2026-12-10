"""FastAPI application: web UI, REST API and the MCP endpoint."""

from __future__ import annotations

import contextlib
import hmac
import logging
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel
from starlette.types import ASGIApp, Receive, Scope, Send

from . import __version__
from .config import DATA_DIR
from .mcp_server import build_mcp_server
from .pdf import MAX_PDF_BYTES, PdfError
from .runtime import Runtime, build_runtime
from .service import InvalidRunState, RunManager, RunNotFound

log = logging.getLogger(__name__)
WEB_DIR = Path(__file__).parent / "web"
SAMPLE_TENDER = DATA_DIR / "sample_tender" / "northbridge_rft_2026_014.pdf"


class Decision(BaseModel):
    approved: bool
    reviewer: str = ""
    comment: str = ""


def _token_ok(expected: str | None, given: str | None) -> bool:
    return not expected or (given is not None and hmac.compare_digest(expected, given))


class BearerGuard:
    """ASGI wrapper requiring 'Authorization: Bearer <APP_ACCESS_TOKEN>' (used for /mcp)."""

    def __init__(self, app: ASGIApp, token: str | None) -> None:
        self.app, self.token = app, token

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and self.token:
            headers = dict(scope.get("headers") or [])
            auth = headers.get(b"authorization", b"").decode()
            if not _token_ok(self.token, auth.removeprefix("Bearer ").strip() or None):
                await send(
                    {
                        "type": "http.response.start",
                        "status": 401,
                        "headers": [(b"content-type", b"text/plain")],
                    }
                )
                await send({"type": "http.response.body", "body": b"unauthorized"})
                return
        await self.app(scope, receive, send)


def create_app(rt: Runtime | None = None, *, background: bool = True) -> FastAPI:
    rt = rt or build_runtime()
    manager = RunManager(rt)
    mcp_app = build_mcp_server(rt.search).streamable_http_app(
        streamable_http_path="/", stateless_http=True, json_response=True, host="0.0.0.0"
    )

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        async with mcp_app.router.lifespan_context(mcp_app):
            yield

    app = FastAPI(title="BidCrew", version=__version__, lifespan=lifespan)
    app.state.manager = manager
    app.mount("/mcp", BearerGuard(mcp_app, rt.settings.access_token))

    def auth(x_access_token: str | None = Header(default=None)) -> None:
        if not _token_ok(rt.settings.access_token, x_access_token):
            raise HTTPException(401, "missing or invalid X-Access-Token")

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok", "version": __version__}

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/api/config", dependencies=[Depends(auth)])
    def config() -> dict:
        return {
            "llm_provider": rt.settings.llm_provider,
            "models": rt.models.fallback_chain,
            "vector_store": rt.settings.vector_store,
            "embedder": rt.settings.embedder,
            "tracing": rt.tracer.enabled,
            "usage": rt.usage(),
            "auth_required": bool(rt.settings.access_token),
        }

    @app.post("/api/runs", dependencies=[Depends(auth)], status_code=202)
    async def create_run(
        file: UploadFile | None = File(default=None), use_sample: bool = Form(default=False)
    ) -> dict:
        if use_sample or file is None:
            data, name = SAMPLE_TENDER.read_bytes(), SAMPLE_TENDER.name
        else:
            data = await file.read(MAX_PDF_BYTES + 1)
            name = (file.filename or "tender.pdf")[:120]
        try:
            run_id = manager.start(data, name, background=background)
        except PdfError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"run_id": run_id}

    @app.get("/api/runs/{run_id}", dependencies=[Depends(auth)])
    def get_run(run_id: str) -> dict:
        try:
            return manager.view(run_id)
        except RunNotFound as exc:
            raise HTTPException(404, "run not found") from exc

    @app.post("/api/runs/{run_id}/decision", dependencies=[Depends(auth)], status_code=202)
    def decide(run_id: str, decision: Decision) -> dict:
        try:
            manager.decide(
                run_id, decision.approved, decision.reviewer, decision.comment, background=background
            )
        except RunNotFound as exc:
            raise HTTPException(404, "run not found") from exc
        except InvalidRunState as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"run_id": run_id, "status": manager.view(run_id)["status"]}

    @app.get("/api/runs/{run_id}/export", dependencies=[Depends(auth)], response_class=PlainTextResponse)
    def export(run_id: str) -> PlainTextResponse:
        try:
            markdown = manager.export(run_id)
        except RunNotFound as exc:
            raise HTTPException(404, "run not found") from exc
        except InvalidRunState as exc:
            raise HTTPException(409, str(exc)) from exc
        return PlainTextResponse(
            markdown,
            media_type="text/markdown",
            headers={"Content-Disposition": f'attachment; filename="bidcrew-{run_id}.md"'},
        )

    @app.get("/api/search", dependencies=[Depends(auth)])
    def search(q: str, k: int = 5) -> list[dict]:
        return [c.model_dump() for c in rt.search.search(q[:500], max(1, min(k, 10)))]

    return app


def __getattr__(name: str):  # lazily build the ASGI app for `uvicorn bidcrew.api:app`
    if name == "app":
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)
