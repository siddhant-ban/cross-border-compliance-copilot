"""Stateless FastAPI application factory, lifespan wiring, UPL middleware, and health probes."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, cast

from fastapi import FastAPI, Request, Response, status
from fastapi.responses import JSONResponse
from fastapi.templating import Jinja2Templates
from qdrant_client import AsyncQdrantClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from compliance_copilot.adapters.bge_http_adapter import HttpBgeM3Adapter
from compliance_copilot.adapters.cohere_adapters import CohereRetrievalAdapter
from compliance_copilot.adapters.s3_object_store import S3ObjectStore
from compliance_copilot.adapters.vllm_adapter import resolve_llm_port
from compliance_copilot.api.routes_audits import router as audits_router
from compliance_copilot.api.routes_evals import router as evals_router
from compliance_copilot.audit.auditor import PacketAuditor
from compliance_copilot.audit.qa import ScopedQaEngine
from compliance_copilot.audit.session_manager import SessionManager
from compliance_copilot.config import UPL_DISCLAIMER_TEXT, Settings
from compliance_copilot.db.jobs import PostgresJobQueue
from compliance_copilot.db.session import create_async_engine_from_url, create_session_factory
from compliance_copilot.domain.models import RetrievalProfile
from compliance_copilot.observability import configure_logging, init_tracing
from compliance_copilot.ports.llm import LlmPort
from compliance_copilot.ports.object_store import ObjectStore
from compliance_copilot.ports.retrieval_models import EmbeddingRerankPort
from compliance_copilot.retrieval.retriever import HybridRetriever

_TEMPLATES_DIR = Path(__file__).resolve().parents[1] / "web" / "templates"
UPL_DISCLAIMER_HEADER = (
    UPL_DISCLAIMER_TEXT.replace("\u2014", "-")
    .encode("latin-1", errors="replace")
    .decode("latin-1")
)


def _bind_runtime_state(
    application: FastAPI,
    *,
    settings: Settings,
    session_factory: async_sessionmaker[AsyncSession],
    object_store: ObjectStore,
    qdrant: AsyncQdrantClient,
    model_port: EmbeddingRerankPort,
    llm_port: LlmPort,
    ready_checker: Callable[[], Awaitable[dict[str, bool]]] | None,
) -> None:
    retriever = HybridRetriever(
        qdrant=qdrant,
        model_port=model_port,
        session_factory=session_factory,
    )
    application.state.settings = settings
    application.state.session_factory = session_factory
    application.state.object_store = object_store
    application.state.qdrant = qdrant
    application.state.model_port = model_port
    application.state.llm_port = llm_port
    application.state.job_queue = PostgresJobQueue(session_factory)
    application.state.session_manager = SessionManager(
        session_factory=session_factory,
        object_store=object_store,
    )
    application.state.auditor = PacketAuditor(
        session_factory=session_factory,
        object_store=object_store,
        retriever=retriever,
        llm_port=llm_port,
        playbook_version=settings.playbook_version,
    )
    application.state.qa_engine = ScopedQaEngine(
        session_factory=session_factory,
        object_store=object_store,
        retriever=retriever,
        llm_port=llm_port,
    )
    application.state.ready_checker = ready_checker


async def _default_readiness_checks(application: FastAPI) -> dict[str, bool]:
    sf = cast(async_sessionmaker[AsyncSession], application.state.session_factory)
    qdrant = cast(AsyncQdrantClient, application.state.qdrant)
    object_store = cast(ObjectStore, application.state.object_store)
    model_port = cast(EmbeddingRerankPort, application.state.model_port)

    postgres_ok = False
    try:
        async with sf() as session:
            await session.execute(text("SELECT 1"))
        postgres_ok = True
    except Exception:
        postgres_ok = False

    qdrant_ok = False
    try:
        await qdrant.get_collections()
        qdrant_ok = True
    except Exception:
        qdrant_ok = False

    try:
        object_store_ok = bool(await object_store.healthcheck())
    except Exception:
        object_store_ok = False

    try:
        model_service_ok = bool(await model_port.healthcheck())
    except Exception:
        model_service_ok = False

    return {
        "postgres": postgres_ok,
        "qdrant": qdrant_ok,
        "object_store": object_store_ok,
        "model_service": model_service_ok,
    }


def create_app(
    settings: Settings | None = None,
    *,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    object_store: ObjectStore | None = None,
    qdrant: AsyncQdrantClient | None = None,
    model_port: EmbeddingRerankPort | None = None,
    llm_port: LlmPort | None = None,
    ready_checker: Callable[[], Awaitable[dict[str, bool]]] | None = None,
) -> FastAPI:
    """Create the stateless FastAPI service without opening network connections at import time."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        active_settings = settings or Settings()
        active_settings.enforce_sovereign_env()
        configure_logging(active_settings.log_level)
        init_tracing(
            "compliance-copilot-web",
            active_settings.otlp_endpoint,
            sovereign_mode=active_settings.sovereign_mode,
        )

        owned_engine: AsyncEngine | None = None
        if session_factory is not None:
            active_sf = session_factory
        else:
            owned_engine = create_async_engine_from_url(active_settings.database_url)
            active_sf = create_session_factory(owned_engine)

        active_store: ObjectStore
        if object_store is not None:
            active_store = object_store
        else:
            active_store = S3ObjectStore(
                endpoint_url=active_settings.s3_endpoint_url,
                access_key=active_settings.s3_access_key,
                secret_key=active_settings.s3_secret_key,
                bucket=active_settings.s3_bucket,
                region=active_settings.s3_region,
            )

        owns_qdrant = False
        if qdrant is not None:
            active_qdrant = qdrant
        else:
            active_qdrant = AsyncQdrantClient(
                url=active_settings.qdrant_url,
                api_key=active_settings.qdrant_api_key,
            )
            owns_qdrant = True

        active_model_port: EmbeddingRerankPort
        if model_port is not None:
            active_model_port = model_port
        elif active_settings.default_retrieval_profile == RetrievalProfile.COHERE_V3:
            active_model_port = CohereRetrievalAdapter(active_settings)
        else:
            active_model_port = HttpBgeM3Adapter(
                base_url=active_settings.model_service_url, settings=active_settings
            )

        active_llm_port = (
            llm_port if llm_port is not None else await resolve_llm_port(active_settings)
        )

        _bind_runtime_state(
            application,
            settings=active_settings,
            session_factory=active_sf,
            object_store=active_store,
            qdrant=active_qdrant,
            model_port=active_model_port,
            llm_port=active_llm_port,
            ready_checker=ready_checker,
        )
        try:
            yield
        finally:
            if owns_qdrant:
                await active_qdrant.close()
            if owned_engine is not None:
                await owned_engine.dispose()

    application = FastAPI(
        title="Sovereign Canadian Cross-Border Compliance Copilot",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.state.templates = Jinja2Templates(directory=str(_TEMPLATES_DIR))
    application.state.ready_checker = ready_checker

    # When all test doubles are explicitly injected, bind immediately so ASGI transport calls
    # work with or without explicit lifespan context management.
    if (
        session_factory is not None
        and object_store is not None
        and qdrant is not None
        and model_port is not None
        and llm_port is not None
    ):
        active_settings = settings or Settings(_env_file=None)
        active_settings.enforce_sovereign_env()
        _bind_runtime_state(
            application,
            settings=active_settings,
            session_factory=session_factory,
            object_store=object_store,
            qdrant=qdrant,
            model_port=model_port,
            llm_port=llm_port,
            ready_checker=ready_checker,
        )

    @application.middleware("http")
    async def attach_upl_disclaimer(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        response = await call_next(request)
        response.headers["X-Compliance-Disclaimer"] = UPL_DISCLAIMER_HEADER
        return response

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        _ = request
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": f"Internal server error: {type(exc).__name__}"},
            headers={"X-Compliance-Disclaimer": UPL_DISCLAIMER_HEADER},
        )

    @application.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @application.get("/readyz")
    async def readyz(request: Request) -> JSONResponse:
        checker = cast(
            Callable[[], Awaitable[dict[str, bool]]] | None,
            getattr(request.app.state, "ready_checker", None),
        )
        checks: dict[str, Any] = (
            await checker()
            if checker is not None
            else await _default_readiness_checks(request.app)
        )
        all_ok = bool(checks) and all(bool(v) for v in checks.values())
        return JSONResponse(
            status_code=(
                status.HTTP_200_OK if all_ok else status.HTTP_503_SERVICE_UNAVAILABLE
            ),
            content={
                "status": "ready" if all_ok else "degraded",
                "checks": checks,
            },
        )

    application.include_router(audits_router)
    application.include_router(evals_router)
    return application


app = create_app()
