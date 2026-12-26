"""FastAPI application foundation for AeroVoiceAI cloud backend."""

import json
import logging
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.api.voice import router as voice_router
from app.config import Settings, get_settings
from app.session_manager import SessionManager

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
        application.state.settings = cfg
        application.state.session_manager = manager
        logger.info(
            "app_startup",
            extra={
                "app_env": cfg.app_env,
                "max_sessions": cfg.max_concurrent_sessions,
                "max_duration_seconds": cfg.max_session_duration_seconds,
                "enable_interruption": cfg.enable_interruption,
                "enable_vad": cfg.enable_vad,
                "enable_smart_turn": cfg.enable_smart_turn,
            },
        )
        try:
            yield
        finally:
            await manager.shutdown()
            logger.info("app_shutdown")

    application = FastAPI(
        title="AeroVoiceAI Cloud Backend",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    application.include_router(voice_router)

    @application.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        manager: SessionManager = request.app.state.session_manager
        return {
            "status": "ok",
            "active_sessions": manager.active_sessions,
            "max_sessions": manager.max_sessions,
        }

    return application


app = create_app()
