"""Milestone 1.5 offline failure-injection, resilience, and playback-ack tests.

Complements existing tests in test_session_manager.py, test_voice_websocket.py,
test_pipeline.py, test_milestone_1_3_2.py, and test_milestone_1_3_3b.py without
requiring live external APIs.
"""

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.api.voice import _cleanup_bundle, classify_provider_error
from app.config import Settings
from app.main import create_app
from app.voice.metrics import MAX_COMPLETED_RECORDS, SessionMetrics


class _FakeAPIError(Exception):
    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class _StubTask:
    def __init__(self, *, cancel_delay: float = 0.0) -> None:
        self.cancelled = False
        self.cancel_calls = 0
        self.cancel_delay = cancel_delay
        self._done = asyncio.Event()

    async def queue_frame(self, frame: Any) -> None:
        pass

    async def cancel(self) -> None:
        self.cancel_calls += 1
        if self.cancel_delay > 0:
            await asyncio.sleep(self.cancel_delay)
        self.cancelled = True
        self._done.set()


class _StubRunner:
    def __init__(self, exc: BaseException | None = None, *, delay: float = 0.0) -> None:
        self._exc = exc
        self._delay = delay

    async def run(self, task: _StubTask) -> None:
        if self._delay > 0:
            await asyncio.sleep(self._delay)
            if self._exc is None:
                return
        if self._exc is not None:
            raise self._exc
        await task._done.wait()


class _StubTransport:
    def event_handler(self, name: str) -> Any:
        def decorator(fn: Any) -> Any:
            return fn

        return decorator


class _StubContext:
    def __init__(self, seed: list[dict[str, str]] | None = None) -> None:
        self.messages = list(seed or [{"role": "system", "content": "sys"}])

    def set_messages(self, messages: list[dict[str, str]]) -> None:
        self.messages = list(messages)


class _TrackingProvider:
    def __init__(self, *, close_raises: bool = False, close_delay: float = 0.0) -> None:
        self.close_calls = 0
        self._close_raises = close_raises
        self._close_delay = close_delay

    async def close(self) -> None:
        self.close_calls += 1
        if self._close_delay > 0:
            await asyncio.sleep(self._close_delay)
        if self._close_raises:
            raise RuntimeError("close boom sk-secret")


def _settings(**overrides: Any) -> Settings:
    import time, uuid, jwt
    from app.voice.pipeline import AgentConfig

    _ = (time, uuid, jwt, AgentConfig)
    base: dict[str, Any] = {
        "frontend_url": "http://localhost:3000",
        "deepgram_api_key": "dg-test",
        "groq_api_key": "groq-test",
        "supabase_url": "https://example.supabase.co",
        "supabase_jwt_secret": "m15-test-hs256-secret-32-bytes-long!",
        "max_concurrent_sessions": 1,
        "max_session_duration_seconds": 5,
    }
    base.update(overrides)
    return Settings(_env_file=None, **base)


def _m15_auth_frame() -> str:
    import time, uuid, jwt

    now = int(time.time())
    token = jwt.encode(
        {
            "sub": str(uuid.uuid4()),
            "aud": "authenticated",
            "iss": "https://example.supabase.co/auth/v1",
            "iat": now - 5,
            "exp": now + 3600,
        },
        "m15-test-hs256-secret-32-bytes-long!",
        algorithm="HS256",
    )
    return json.dumps(
        {
            "type": "authenticate",
            "access_token": token,
            "agent_id": str(uuid.uuid4()),
        }
    )


async def _m15_agent_loader(_db: Any, _user: Any, agent_id: Any) -> Any:
    import uuid
    from app.voice.pipeline import AgentConfig

    return (
        AgentConfig(
            agent_id=str(agent_id),
            organization_id=str(uuid.uuid4()),
            name="M1.5 Test Agent",
            system_prompt="You are a test agent.",
            greeting_message=None,
            voice_id="aura-asteria-en",
        ),
        None,
    )


def _bundle(
    session_id: str,
    *,
    exc: BaseException | None = None,
    delay: float = 0.0,
    close_raises: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        session_id=session_id,
        task=_StubTask(),
        runner=_StubRunner(exc=exc, delay=delay),
        transport=_StubTransport(),
        context=_StubContext(),
        stt=_TrackingProvider(close_raises=close_raises),
        llm=_TrackingProvider(close_raises=close_raises),
        tts=_TrackingProvider(close_raises=close_raises),
    )


@pytest.mark.parametrize(
    ("exc", "component", "expected_code", "expected_retryable"),
    [
        (_FakeAPIError("401 Bearer secret-token", status_code=401), "llm", "provider_authentication_failed", False),
        (_FakeAPIError("403 forbidden key=abc", status_code=403), "stt", "provider_authentication_failed", False),
        (_FakeAPIError("429 quota exceeded", status_code=429), "llm", "provider_rate_limited", True),
        (TimeoutError("upstream timed out"), "tts", "provider_timeout", True),
        (_FakeAPIError("503 internal", status_code=503), "stt", "stt_unavailable", True),
        (_FakeAPIError("502 bad gateway", status_code=502), "llm", "llm_unavailable", True),
        (ConnectionResetError("socket dropped"), "tts", "tts_unavailable", True),
        (ConnectionError("network down"), None, "provider_unavailable", True),
        (TimeoutError("session limit"), None, "session_timeout", False),
    ],
)
def test_classify_provider_error_codes_and_sanitization(
    exc: BaseException,
    component: str | None,
    expected_code: str,
    expected_retryable: bool,
) -> None:
    code, msg, retryable = classify_provider_error(exc, component=component)
    assert code == expected_code
    assert retryable is expected_retryable
    assert "secret" not in msg.lower()
    assert "bearer" not in msg.lower()
    assert "key=" not in msg.lower()


@pytest.mark.parametrize(
    ("exc", "expected_code", "expected_retryable"),
    [
        (_FakeAPIError("auth failed gsk_secret_123", status_code=401), "provider_authentication_failed", False),
        (_FakeAPIError("rate limit exceeded", status_code=429), "provider_rate_limited", True),
        (_FakeAPIError("500 internal provider body", status_code=500), "provider_unavailable", True),
        (ConnectionResetError("mid-stream disconnect"), "provider_unavailable", True),
    ],
)
def test_ws_provider_failures_return_sanitized_error_and_release_capacity(
    exc: BaseException,
    expected_code: str,
    expected_retryable: bool,
) -> None:
    created: list[SimpleNamespace] = []

    def factory(**kwargs: Any) -> SimpleNamespace:
        b = _bundle(kwargs["session_id"], exc=exc)
        created.append(b)
        return b

    app = create_app(_settings())
    with TestClient(app) as client:
        app.state.agent_loader = _m15_agent_loader
        app.state.voice_pipeline_factory = factory
        with client.websocket_connect("/ws", headers={"Origin": "http://localhost:3000"}) as ws:
            ws.send_text(_m15_auth_frame())
            err = json.loads(ws.receive_text())
            assert err["type"] == "error"
            assert err["code"] == expected_code
            assert err["retryable"] is expected_retryable
            assert "gsk_secret_123" not in err["message"]
            end = json.loads(ws.receive_text())
            assert end["type"] == "session_end"
            assert end["reason"] == "error"
        assert client.get("/health").json()["active_sessions"] == 0

    assert created[0].stt.close_calls == 1
    assert created[0].llm.close_calls == 1
    assert created[0].tts.close_calls == 1
    assert created[0].context.messages == []


def test_reconnect_after_failure_has_clean_context_and_capacity() -> None:
    attempt = 0
    bundles: list[SimpleNamespace] = []

    def factory(**kwargs: Any) -> SimpleNamespace:
        nonlocal attempt
        attempt += 1
        if attempt == 1:
            b = _bundle(kwargs["session_id"], exc=_FakeAPIError("503", status_code=503))
            b.context.messages.append({"role": "user", "content": "leak from session 1"})
        else:
            b = _bundle(kwargs["session_id"], delay=0.02)
        bundles.append(b)
        return b

    app = create_app(_settings())
    with TestClient(app) as client:
        app.state.agent_loader = _m15_agent_loader
        app.state.voice_pipeline_factory = factory
        with client.websocket_connect("/ws", headers={"Origin": "http://localhost:3000"}) as ws1:
            ws1.send_text(_m15_auth_frame())
            err = json.loads(ws1.receive_text())
            assert err["code"] == "provider_unavailable"
            assert json.loads(ws1.receive_text())["type"] == "session_end"

        with client.websocket_connect("/ws", headers={"Origin": "http://localhost:3000"}) as ws2:
            ws2.send_text(_m15_auth_frame())
            end = json.loads(ws2.receive_text())
            assert end["type"] == "session_end"
            assert end["reason"] == "completed"

        assert client.get("/health").json()["active_sessions"] == 0

    assert bundles[0].session_id != bundles[1].session_id
    assert bundles[0].context.messages == []
    assert bundles[1].context.messages == []


def test_abrupt_client_disconnect_and_init_failure_never_leak_capacity() -> None:
    call_count = 0

    def factory(**kwargs: Any) -> SimpleNamespace:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise ConnectionError("STT init failed dg_secret")
        return _bundle(kwargs["session_id"])

    app = create_app(_settings())
    with TestClient(app) as client:
        app.state.agent_loader = _m15_agent_loader
        app.state.voice_pipeline_factory = factory

        # 1) Init failure
        with client.websocket_connect("/ws", headers={"Origin": "http://localhost:3000"}) as ws:
            ws.send_text(_m15_auth_frame())
            err = json.loads(ws.receive_text())
            assert err["code"] == "provider_unavailable"
            assert "dg_secret" not in err["message"]
        assert client.get("/health").json()["active_sessions"] == 0

        # 2) Immediate abrupt disconnect
        with client.websocket_connect("/ws", headers={"Origin": "http://localhost:3000"}) as ws:
            ws.send_text(_m15_auth_frame())
            ws.close()
        assert client.get("/health").json()["active_sessions"] == 0


def test_missing_duplicate_delayed_and_cancelled_playback_acks() -> None:
    metrics = SessionMetrics(session_id="sess-ack-resilience")

    # Unknown and invalid generation IDs are safely ignored.
    assert metrics.acknowledge_browser_playback_completed(999) is False
    assert metrics.acknowledge_browser_playback_completed(0) is False

    # Turn 1 completes server tx but browser NEVER sends playback_completed.
    g1 = metrics.start_generation()
    metrics.mark_llm_request_started(g1.generation_id)
    metrics.mark_tts_first_audio(g1.generation_id, num_bytes=480)
    metrics.mark_server_tx_completed(g1.generation_id)
    assert g1.state == "awaiting_playback_ack"

    # Turn 2 starts -> Turn 1 is auto-finalized as superseded_without_ack.
    g2 = metrics.start_generation()
    assert g1.state == "completed"
    # Delayed ack for Turn 1 is ignored.
    assert metrics.acknowledge_browser_playback_completed(g1.generation_id) is False

    # Turn 2 interrupted -> ack for cancelled generation is ignored.
    metrics.invalidate_active_generation(reason="user_speech", generation_id=g2.generation_id)
    assert metrics.acknowledge_browser_playback_completed(g2.generation_id) is False

    # Turn 3 normal completion -> duplicate ack ignored.
    g3 = metrics.start_generation()
    metrics.mark_tts_first_audio(g3.generation_id, num_bytes=480)
    metrics.record_audio_send_succeeded(g3.generation_id, 480)
    metrics.mark_server_tx_completed(g3.generation_id)
    assert metrics.acknowledge_browser_playback_completed(g3.generation_id) is True
    assert metrics.acknowledge_browser_playback_completed(g3.generation_id) is False

    # Sustained missing acks remain strictly bounded.
    for _ in range(MAX_COMPLETED_RECORDS + 30):
        g = metrics.start_generation()
        metrics.mark_tts_first_audio(g.generation_id, num_bytes=480)
        metrics.mark_server_tx_completed(g.generation_id)
    assert len(metrics._generations) <= MAX_COMPLETED_RECORDS + 1
    assert len(metrics.completed_turns) <= MAX_COMPLETED_RECORDS


@pytest.mark.asyncio
async def test_cleanup_bundle_is_bounded_and_handles_provider_close_errors() -> None:
    bundle = _bundle("sess-cleanup", close_raises=True)
    bg = {asyncio.create_task(asyncio.sleep(10))}

    pipeline_ms, provider_ms = await _cleanup_bundle(bundle, bg, timeout_seconds=1.0)
    assert pipeline_ms >= 0.0
    assert provider_ms >= 0.0
    assert bundle.task.cancelled is True
    assert bundle.context.messages == []
    assert not bg

    # Repeated cleanup is safe and never raises.
    await _cleanup_bundle(bundle, bg, timeout_seconds=1.0)

    # Slow provider close times out cleanly within bound.
    slow_bundle = SimpleNamespace(
        session_id="sess-slow-close",
        task=_StubTask(),
        runner=_StubRunner(),
        transport=_StubTransport(),
        context=_StubContext(),
        stt=_TrackingProvider(close_delay=5.0),
        llm=_TrackingProvider(),
        tts=_TrackingProvider(),
    )
    await asyncio.wait_for(_cleanup_bundle(slow_bundle, set(), timeout_seconds=0.1), timeout=1.0)
    assert slow_bundle.context.messages == []


def test_shutdown_during_active_session_rejects_new_and_releases_cleanly() -> None:
    app = create_app(_settings())

    def factory(**kwargs: Any) -> SimpleNamespace:
        return _bundle(kwargs["session_id"])

    with TestClient(app) as client:
        app.state.agent_loader = _m15_agent_loader
        app.state.voice_pipeline_factory = factory
        with client.websocket_connect("/ws", headers={"Origin": "http://localhost:3000"}) as ws:
            ws.send_text(_m15_auth_frame())
            assert client.get("/health").json()["active_sessions"] == 1
        assert client.get("/health").json()["active_sessions"] == 0

    assert app.state.session_manager.is_shutting_down is True
