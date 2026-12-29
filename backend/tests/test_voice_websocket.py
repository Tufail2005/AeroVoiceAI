"""Offline WebSocket integration tests for WS /ws."""

import asyncio
import json
import time
import uuid
from types import SimpleNamespace
from typing import Any

import jwt
import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.config import Settings
from app.main import create_app
from app.voice.pipeline import AgentConfig

_TEST_JWT_SECRET = "ws-unit-test-hs256-secret-32-bytes!"
_TEST_SUPABASE_URL = "https://example.supabase.co"
_TEST_USER_ID = uuid.uuid4()
_TEST_AGENT_ID = uuid.uuid4()


def _auth_frame() -> str:
    now = int(time.time())
    token = jwt.encode(
        {
            "sub": str(_TEST_USER_ID),
            "aud": "authenticated",
            "iss": f"{_TEST_SUPABASE_URL}/auth/v1",
            "iat": now - 5,
            "exp": now + 3600,
        },
        _TEST_JWT_SECRET,
        algorithm="HS256",
    )
    return json.dumps(
        {
            "type": "authenticate",
            "access_token": token,
            "agent_id": str(_TEST_AGENT_ID),
        }
    )


async def _test_agent_loader(_db: Any, _user: Any, _agent_id: uuid.UUID):
    return (
        AgentConfig(
            agent_id=str(_TEST_AGENT_ID),
            organization_id=str(uuid.uuid4()),
            name="Test Agent",
            system_prompt="You are a test agent.",
            greeting_message=None,
            voice_id="aura-asteria-en",
        ),
        None,
    )


class _StubTask:
    def __init__(self) -> None:
        self.cancelled = False
        self.queued: list[Any] = []
        self._done = asyncio.Event()

    async def queue_frame(self, frame: Any) -> None:
        self.queued.append(frame)

    async def cancel(self) -> None:
        self.cancelled = True
        self._done.set()


class _StubRunner:
    def __init__(self, *, mode: str = "wait", delay: float = 0.0) -> None:
        self.mode = mode
        self.delay = delay

    async def run(self, task: _StubTask) -> None:
        if self.mode == "error":
            raise RuntimeError("SECRET_KEY=should_never_leak Authorization: Bearer xyz")
        if self.mode == "sleep":
            await asyncio.sleep(self.delay)
            return
        await task._done.wait()


class _StubTransport:
    def __init__(self) -> None:
        self.handlers: dict[str, Any] = {}

    def event_handler(self, name: str) -> Any:
        def decorator(fn: Any) -> Any:
            self.handlers[name] = fn
            return fn

        return decorator


class _StubContext:
    def __init__(self) -> None:
        self.messages: list[dict[str, str]] = [{"role": "system", "content": "sys"}]

    def set_messages(self, messages: list[dict[str, str]]) -> None:
        self.messages = list(messages)


class _ClosableService:
    def __init__(self) -> None:
        self.closed = False

    async def close(self) -> None:
        self.closed = True


def _make_bundle(
    session_id: str,
    *,
    mode: str = "wait",
    delay: float = 0.0,
) -> SimpleNamespace:
    stt = _ClosableService()
    llm = _ClosableService()
    tts = _ClosableService()
    return SimpleNamespace(
        session_id=session_id,
        task=_StubTask(),
        runner=_StubRunner(mode=mode, delay=delay),
        transport=_StubTransport(),
        context=_StubContext(),
        stt=stt,
        llm=llm,
        tts=tts,
    )


def _settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "frontend_url": "http://localhost:3000",
        "deepgram_api_key": "dg-test",
        "groq_api_key": "groq-test",
        "supabase_url": _TEST_SUPABASE_URL,
        "supabase_jwt_secret": _TEST_JWT_SECRET,
        "max_concurrent_sessions": 1,
        "max_session_duration_seconds": 5,
    }
    base.update(overrides)
    return Settings(_env_file=None, **base)


def _configure_app(app: Any, factory: Any | None = None) -> None:
    app.state.agent_loader = _test_agent_loader
    if factory is not None:
        app.state.voice_pipeline_factory = factory


def test_invalid_and_missing_origin_rejected() -> None:
    app = create_app(_settings())
    with TestClient(app) as client:
        with pytest.raises(WebSocketDisconnect) as exc_missing:
            with client.websocket_connect("/ws"):
                pass
        assert exc_missing.value.code == 1008

        with pytest.raises(WebSocketDisconnect) as exc_bad:
            with client.websocket_connect("/ws", headers={"Origin": "https://evil.example.com"}):
                pass
        assert exc_bad.value.code == 1008


def test_missing_provider_credentials_returns_error() -> None:
    app = create_app(_settings(deepgram_api_key=None, groq_api_key=None))
    with TestClient(app) as client:
        _configure_app(app)
        with client.websocket_connect("/ws", headers={"Origin": "http://localhost:3000"}) as ws:
            ws.send_text(_auth_frame())
            msg = json.loads(ws.receive_text())
            assert msg["type"] == "error"
            assert msg["code"] == "provider_unavailable"
            with pytest.raises(WebSocketDisconnect) as exc:
                ws.receive_text()
            assert exc.value.code == 1011


def test_valid_origin_session_lifecycle_and_cleanup() -> None:
    created: list[SimpleNamespace] = []

    def factory(**kwargs: Any) -> SimpleNamespace:
        bundle = _make_bundle(kwargs["session_id"], mode="sleep", delay=0.05)
        created.append(bundle)
        return bundle

    app = create_app(_settings())
    with TestClient(app) as client:
        _configure_app(app, factory)
        with client.websocket_connect("/ws", headers={"Origin": "http://localhost:3000"}) as ws:
            ws.send_text(_auth_frame())
            msg = json.loads(ws.receive_text())
            assert msg["type"] == "session_end"
            assert msg["reason"] == "completed"

        assert client.get("/health").json()["active_sessions"] == 0
        assert len(created) == 1
        assert created[0].stt.closed is True
        assert created[0].llm.closed is True
        assert created[0].tts.closed is True
        assert created[0].context.messages == []


def test_concurrent_session_rejected() -> None:
    app = create_app(_settings(max_concurrent_sessions=1))

    def factory(**kwargs: Any) -> SimpleNamespace:
        return _make_bundle(kwargs["session_id"], mode="wait")

    with TestClient(app) as client:
        _configure_app(app, factory)
        with client.websocket_connect("/ws", headers={"Origin": "http://localhost:3000"}) as ws1:
            ws1.send_text(_auth_frame())
            assert client.get("/health").json()["active_sessions"] == 1
            with client.websocket_connect("/ws", headers={"Origin": "http://localhost:3000"}) as ws2:
                ws2.send_text(_auth_frame())
                msg = json.loads(ws2.receive_text())
                assert msg["type"] == "error"
                assert msg["code"] == "server_busy"
                with pytest.raises(WebSocketDisconnect) as exc:
                    ws2.receive_text()
                assert exc.value.code == 1013
            ws1.close()

        assert client.get("/health").json()["active_sessions"] == 0


def test_session_timeout_emits_error_and_releases_slot() -> None:
    app = create_app(_settings(max_session_duration_seconds=1))

    def factory(**kwargs: Any) -> SimpleNamespace:
        return _make_bundle(kwargs["session_id"], mode="sleep", delay=5.0)

    with TestClient(app) as client:
        _configure_app(app, factory)
        with client.websocket_connect("/ws", headers={"Origin": "http://localhost:3000"}) as ws:
            ws.send_text(_auth_frame())
            err = json.loads(ws.receive_text())
            assert err["type"] == "error"
            assert err["code"] == "session_timeout"
            end = json.loads(ws.receive_text())
            assert end["type"] == "session_end"
            assert end["reason"] == "max_duration_reached"

        assert client.get("/health").json()["active_sessions"] == 0


def test_provider_init_failure_sanitizes_error_and_releases_slot() -> None:
    app = create_app(_settings())

    def failing_factory(**kwargs: Any) -> SimpleNamespace:
        raise RuntimeError("Invalid API key sk-secret-12345")

    with TestClient(app) as client:
        _configure_app(app, failing_factory)
        with client.websocket_connect("/ws", headers={"Origin": "http://localhost:3000"}) as ws:
            ws.send_text(_auth_frame())
            err = json.loads(ws.receive_text())
            assert err["type"] == "error"
            assert err["code"] == "provider_authentication_failed"
            assert err["retryable"] is False
            assert "sk-secret-12345" not in err["message"]
            end = json.loads(ws.receive_text())
            assert end["type"] == "session_end"
            assert end["reason"] == "error"

        assert client.get("/health").json()["active_sessions"] == 0


def test_mid_session_provider_failure_sanitizes_error_and_cleans_up() -> None:
    created: list[SimpleNamespace] = []

    def factory(**kwargs: Any) -> SimpleNamespace:
        bundle = _make_bundle(kwargs["session_id"], mode="error")
        created.append(bundle)
        return bundle

    app = create_app(_settings())
    with TestClient(app) as client:
        _configure_app(app, factory)
        with client.websocket_connect("/ws", headers={"Origin": "http://localhost:3000"}) as ws:
            ws.send_text(_auth_frame())
            err = json.loads(ws.receive_text())
            assert err["type"] == "error"
            assert err["code"] == "pipeline_error"
            assert "SECRET_KEY" not in err["message"]
            assert "Bearer" not in err["message"]
            end = json.loads(ws.receive_text())
            assert end["type"] == "session_end"
            assert end["reason"] == "error"

        assert created[0].task.cancelled is True
        assert created[0].stt.closed is True
        assert client.get("/health").json()["active_sessions"] == 0
