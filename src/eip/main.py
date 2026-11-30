"""FastAPI application factory and entrypoint."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from eip.api.routes import router
from eip.config import Settings, get_settings
from eip.governance.lifecycle import enforce_retention
from eip.llm.client import (
    LLMNotConfiguredError,
    LLMProviderError,
    LLMRateLimitError,
    LLMRefusalError,
)
from eip.observability.tracing import configure_observability, log
from eip.services import QueryService, build_services


def create_app(settings: Settings | None = None, **service_overrides) -> FastAPI:
    settings = settings or get_settings()
    configure_observability(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        svc = await build_services(settings, **service_overrides)
        if settings.seed_on_startup:
            from eip.seed import seed_into

            await seed_into(svc, settings, verbose=False)
            log.info("demo_data_ready")
        app.state.services = svc
        app.state.query_service = QueryService(svc)

        async def retention_loop() -> None:
            while True:
                await asyncio.sleep(3600)
                try:
                    purged = await enforce_retention(svc.db, svc.index)
                    if purged:
                        log.info("retention_purged", documents=purged)
                except Exception as exc:
                    log.error("retention_failed", error=str(exc))

        retention_task = asyncio.create_task(retention_loop())
        log.info("startup_complete", env=settings.env)
        try:
            yield
        finally:
            retention_task.cancel()
            await svc.ingestion.stop()
            await svc.db.dispose()

    app = FastAPI(
        title="Enterprise Intelligence Platform",
        version="0.1.0",
        description="Multi-tenant agentic RAG: hybrid retrieval, multi-agent orchestration, "
        "MCP tools, and enterprise governance.",
        lifespan=lifespan,
    )
    app.include_router(router)

    # Web chat UI (static, no build step)
    web_dir = Path(__file__).parent / "web"
    app.mount("/static", StaticFiles(directory=web_dir), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(web_dir / "index.html")

    @app.exception_handler(LLMRefusalError)
    async def _refusal(_: Request, exc: LLMRefusalError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": "The model declined this request."})

    @app.exception_handler(LLMNotConfiguredError)
    async def _llm_missing(_: Request, exc: LLMNotConfiguredError) -> JSONResponse:
        log.error("llm_not_configured", provider=settings.llm_provider, error=str(exc))
        key = "OPENAI_API_KEY" if settings.llm_provider == "openai" else "ANTHROPIC_API_KEY"
        return JSONResponse(
            status_code=503,
            content={"detail": f"LLM not configured: set a valid {key} in .env and restart."},
        )

    @app.exception_handler(LLMRateLimitError)
    async def _llm_rate(_: Request, exc: LLMRateLimitError) -> JSONResponse:
        return JSONResponse(
            status_code=429,
            content={"detail": "LLM provider rate limit reached; retry later."},
            headers={"Retry-After": exc.retry_after or "30"},
        )

    @app.exception_handler(LLMProviderError)
    async def _llm_error(_: Request, exc: LLMProviderError) -> JSONResponse:
        log.error("llm_provider_error", error=str(exc))
        return JSONResponse(status_code=502, content={"detail": "LLM provider error."})

    try:
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

        FastAPIInstrumentor.instrument_app(app)
    except Exception:  # instrumentation is optional
        pass
    return app


def run() -> None:
    import uvicorn

    uvicorn.run("eip.main:create_app", factory=True, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    run()
