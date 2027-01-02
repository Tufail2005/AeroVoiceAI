"""FastAPI application foundation for AeroVoiceAI cloud backend."""

import json
import logging
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import httpx
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from app.api.analytics import router as analytics_router
from app.api.documents import router as documents_router
from app.api.platform import router as platform_router
from app.api.sessions import router as sessions_router
from app.api.tools import router as tools_router
from app.api.voice import router as voice_router
from app.auth import JWTVerifier
from app.config import Settings, get_settings
from app.db.session import DatabaseManager
from app.rag.embeddings import CloudflareEmbeddingClient, build_embedding_client
from app.rag.ingestion import DocumentIngestionCoordinator
from app.rag.retrieval import HybridRetriever
from app.rag.storage import SupabaseStorageClient
from app.rate_limit import SlidingWindowLimiter
from app.session_manager import SessionManager
from app.voice.telemetry import TelemetryTaskTracker

logger = logging.getLogger(__name__)

_STANDARD_LOG_ATTRS = frozenset(logging.LogRecord("", 0, "", 0, "", (), None).__dict__)
_JSON_HANDLER_MARKER = "_aerovoice_json_handler"
_NOISY_THIRD_PARTY_LOGGERS = (
    "httpx",
    "httpcore",
    "websockets",
    "openai",
    "groq",
    "deepgram",
    "urllib3",
)


class _JsonFormatter(logging.Formatter):
    """Minimal structured JSON log formatter with UTC timestamps."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _STANDARD_LOG_ATTRS and key != "message":
                payload[key] = value
        if record.exc_info and record.exc_info[0] is not None:
            payload["exception_type"] = record.exc_info[0].__name__
        return json.dumps(payload, default=str)


def configure_logging(level: str, *, diagnostic_logs: bool = False) -> None:
    """Attach structured JSON logging and silence third-party content dumps by default.

    Pipecat uses ``loguru`` (which defaults to DEBUG on stderr and logs full
    conversation histories, transcripts, and TTS text). Keep it at WARNING unless
    ``diagnostic_logs=True`` (``ENABLE_DIAGNOSTIC_LOGS=true``).
    """
    root = logging.getLogger()
    root.setLevel(level)

    if not any(getattr(h, _JSON_HANDLER_MARKER, False) for h in root.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(_JsonFormatter())
        setattr(handler, _JSON_HANDLER_MARKER, True)
        root.addHandler(handler)

    third_party_level = logging.DEBUG if diagnostic_logs else logging.WARNING
    for name in _NOISY_THIRD_PARTY_LOGGERS:
        logging.getLogger(name).setLevel(third_party_level)

    try:
        from loguru import logger as loguru_logger

        loguru_logger.remove()
        loguru_logger.add(sys.stderr, level="DEBUG" if diagnostic_logs else "WARNING")
    except ImportError:
        pass


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create the FastAPI application with lifespan-managed session state."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level, diagnostic_logs=cfg.enable_diagnostic_logs)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        manager = SessionManager(
            max_sessions=cfg.max_concurrent_sessions,
            default_duration_seconds=cfg.max_session_duration_seconds,
        )
        db = DatabaseManager(cfg)
        jwt_verifier = JWTVerifier(cfg)
        storage = SupabaseStorageClient(cfg)
        embedding_http_client = (
            httpx.AsyncClient(
                limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
                timeout=httpx.Timeout(
                    connect=5.0,
                    read=cfg.gemini_embedding_timeout_seconds,
                    write=5.0,
                    pool=5.0,
                ),
            )
            if (cfg.embedding_provider == "cloudflare" and cfg.is_cloudflare_configured)
            or cfg.is_gemini_configured
            else None
        )
        embedder = build_embedding_client(cfg, http_client=embedding_http_client)
        active_embedding_provider = (
            "cloudflare"
            if isinstance(embedder, CloudflareEmbeddingClient)
            else "gemini"
            if embedder is not None
            else None
        )
        ingestion_coordinator = DocumentIngestionCoordinator(
            settings=cfg,
            db=db,
            storage=storage,
            embedder=embedder,
        )
        retriever = (
            HybridRetriever(
                db_manager=db,
                embedding_client=embedder,
                top_k_candidates=cfg.rag_top_k_candidates,
                final_k=cfg.rag_final_k,
                rrf_k=cfg.rag_rrf_k,
                timeout_seconds=cfg.rag_retrieval_timeout_seconds,
                adaptive_context_enabled=cfg.rag_adaptive_context_enabled,
                adaptive_target_k=cfg.rag_adaptive_target_k,
                adaptive_max_k=cfg.rag_adaptive_max_k,
            )
            if cfg.rag_enabled
            else None
        )
        application.state.settings = cfg
        application.state.session_manager = manager
        application.state.db = db
        application.state.jwt_verifier = jwt_verifier
        application.state.storage = storage
        application.state.embedder = embedder
        application.state.ingestion_coordinator = ingestion_coordinator
        application.state.retriever = retriever
        from app.tools.appointment_simulator import get_appointment_simulator

        application.state.appointment_simulator = get_appointment_simulator()
        telemetry_tracker = TelemetryTaskTracker(
            max_concurrent=cfg.telemetry_max_pending_finalizations,
        )
        application.state.telemetry_tracker = telemetry_tracker
        application.state.ws_rate_limiter = SlidingWindowLimiter(
            max_events=cfg.rate_limit_ws_per_minute,
            window_seconds=60.0,
        )
        application.state.auth_rate_limiter = SlidingWindowLimiter(
            max_events=cfg.rate_limit_auth_per_minute,
            window_seconds=60.0,
        )
        application.state.user_rate_limiter = SlidingWindowLimiter(
            max_events=cfg.rate_limit_user_per_minute,
            window_seconds=60.0,
            max_keys=4096,
        )
        application.state.upload_rate_limiter = SlidingWindowLimiter(
            max_events=cfg.rate_limit_uploads_per_hour,
            window_seconds=3600.0,
        )
        application.state.daily_voice_limiter = SlidingWindowLimiter(
            max_events=cfg.effective_daily_voice_limit,
            window_seconds=86400.0,
            max_keys=4096,
        )
        prod_issues = cfg.validate_production_config()
        if prod_issues:
            logger.warning(
                "production_config_warnings",
                extra={"count": len(prod_issues), "issues": prod_issues},
            )
        logger.info(
            "app_startup",
            extra={
                "app_env": cfg.app_env,
                "max_sessions": cfg.max_concurrent_sessions,
                "max_duration_seconds": cfg.max_session_duration_seconds,
                "enable_interruption": cfg.enable_interruption,
                "enable_vad": cfg.enable_vad,
                "enable_smart_turn": cfg.enable_smart_turn,
                "db_configured": db.is_configured,
                "auth_configured": cfg.is_auth_configured,
                "storage_configured": storage.is_configured,
                "gemini_configured": cfg.is_gemini_configured,
                "embedding_provider": active_embedding_provider,
                "embedding_model": embedder.model if embedder is not None else None,
                "rag_enabled": cfg.rag_enabled,
            },
        )
        try:
            yield
        finally:
            await ingestion_coordinator.shutdown()
            await manager.shutdown()
            await telemetry_tracker.wait_all(
                timeout_seconds=cfg.telemetry_write_timeout_seconds + 2.0,
            )
            if embedder is not None:
                await embedder.aclose()
            if embedding_http_client is not None:
                await embedding_http_client.aclose()
            await db.dispose()
            logger.info("app_shutdown")

    is_prod = cfg.app_env == "production"
    application = FastAPI(
        title="AeroVoiceAI Cloud Backend",
        version="0.2.0",
        lifespan=lifespan,
        docs_url=None if is_prod else "/docs",
        redoc_url=None if is_prod else "/redoc",
        openapi_url=None if is_prod else "/openapi.json",
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "Accept", "X-Request-ID"],
    )

    @application.exception_handler(SQLAlchemyError)
    async def _sqlalchemy_error_handler(
        _request: Request, exc: SQLAlchemyError
    ) -> JSONResponse:
        logger.error("database_error", extra={"exception_type": type(exc).__name__})
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "detail": {
                    "code": "database_unavailable",
                    "message": "Database request failed. Please try again.",
                }
            },
        )

    application.include_router(platform_router)
    application.include_router(documents_router)
    application.include_router(tools_router)
    application.include_router(sessions_router)
    application.include_router(analytics_router)
    application.include_router(voice_router)

    @application.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        manager: SessionManager = request.app.state.session_manager
        return {
            "status": "ok",
            "active_sessions": manager.active_sessions,
            "max_sessions": manager.max_sessions,
        }

    @application.get("/ready")
    async def ready(request: Request) -> JSONResponse:
        db: DatabaseManager = request.app.state.db
        if not db.is_configured:
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={"status": "not_ready", "database": "unconfigured"},
            )
        db_ok = await db.check_ready()
        if not db_ok:
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={"status": "not_ready", "database": "unavailable"},
            )
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={"status": "ready", "database": "ok"},
        )

    return application


app = create_app()
