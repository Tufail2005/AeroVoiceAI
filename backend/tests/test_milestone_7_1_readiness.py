"""Milestone 7.1 production readiness, decoupled session_end, security, and rate-limit tests."""

import asyncio
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.auth import AuthenticatedUser
from app.config import Settings
from app.main import create_app
from app.rate_limit import SlidingWindowLimiter, client_ip_key
from app.voice.agent_config import AgentConfig
from app.voice.serializer import PCMWebSocketSerializer
from app.voice.telemetry import TelemetryTaskTracker


class _FakeJWTVerifier:
    def __init__(self, user_id: uuid.UUID) -> None:
        self._user_id = user_id

    async def verify_token(self, token: str) -> AuthenticatedUser:
        return AuthenticatedUser(user_id=self._user_id, email="test@example.com")


class _FakeTask:
    def __init__(self) -> None:
        self.cancelled = False

    async def cancel(self) -> None:
        self.cancelled = True

    async def queue_frame(self, frame: Any) -> None:
        pass


class _FakeTransport:
    def event_handler(self, _name: str):
        def _decorator(fn: Any) -> Any:
            return fn

        return _decorator


class _FakeRunner:
    def __init__(self) -> None:
        self.done = asyncio.Event()

    async def run(self, _task: Any) -> None:
        await self.done.wait()


class _FakeContext:
    def set_messages(self, _msgs: list[Any]) -> None:
        pass


@dataclass
class _FakeBundle:
    session_id: str
    task: _FakeTask = field(default_factory=_FakeTask)
    transport: _FakeTransport = field(default_factory=_FakeTransport)
    runner: _FakeRunner = field(default_factory=_FakeRunner)
    context: _FakeContext = field(default_factory=_FakeContext)
    stt: Any = None
    llm: Any = None
    tts: Any = None


def _make_settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "app_env": "test",
        "frontend_url": "http://localhost:3000",
        "deepgram_api_key": "test-dg",
        "groq_api_key": "test-groq",
        "database_url": "postgresql+asyncpg://user:pass@localhost:5432/testdb",
        "enable_session_history": True,
        "telemetry_write_timeout_seconds": 10.0,
        "max_concurrent_sessions": 1,
        "max_session_duration_seconds": 180,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def test_validate_production_config_catches_unsafe_values() -> None:
    cfg = _make_settings(
        app_env="production",
        frontend_url="http://localhost:3000",
        enable_demo_seed=True,
        enable_smart_turn=True,
        migration_database_url="postgresql://admin:pw@db/prod",
        supabase_url="http://insecure.supabase.co",
    )
    issues = cfg.validate_production_config()
    assert len(issues) == 5
    assert any("FRONTEND_URL" in i for i in issues)
    assert any("ENABLE_DEMO_SEED" in i for i in issues)
    assert any("ENABLE_SMART_TURN" in i for i in issues)
    assert any("MIGRATION_DATABASE_URL" in i for i in issues)
    assert any("SUPABASE_URL" in i for i in issues)


def test_validate_production_config_passes_safe_values() -> None:
    cfg = _make_settings(
        app_env="production",
        frontend_url="https://aerovoice.example.com",
        enable_demo_seed=False,
        enable_smart_turn=False,
        migration_database_url=None,
        supabase_url="https://proj.supabase.co",
    )
    assert cfg.validate_production_config() == []


def test_production_disables_interactive_docs() -> None:
    cfg = _make_settings(
        app_env="production",
        frontend_url="https://aerovoice.example.com",
        enable_demo_seed=False,
    )
    app = create_app(cfg)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/docs").status_code == 404
        assert client.get("/redoc").status_code == 404
        assert client.get("/openapi.json").status_code == 404


def test_sliding_window_limiter_enforces_expiry_and_bound() -> None:
    lim = SlidingWindowLimiter(max_events=2, window_seconds=10.0, max_keys=3)
    assert lim.allow("a", now=1.0) == (True, 0)
    assert lim.allow("a", now=2.0) == (True, 0)
    allowed, retry = lim.allow("a", now=3.0)
    assert allowed is False
    assert retry >= 8
    # Window expiry allows again.
    assert lim.allow("a", now=11.5) == (True, 0)

    # Key bound prevents unbounded memory growth.
    for i in range(10):
        lim.allow(f"ip-{i}", now=20.0 + i * 0.01)
    assert lim.tracked_keys() <= 3


def test_client_ip_key_uses_peer_host_only() -> None:
    class _Peer:
        host = "203.0.113.5"

    assert client_ip_key(_Peer()) == "203.0.113.5"
    assert client_ip_key(None) == "unknown"


@pytest.mark.asyncio
async def test_serializer_audio_rate_cap_preserves_normal_stream() -> None:
    ser = PCMWebSocketSerializer(
        session_id="s1",
        max_inbound_audio_bytes_per_sec=64_000,
    )
    # Normal 16 kHz PCM16: 50 frames x 640 bytes = 32,000 B/s (all accepted).
    normal = b"\x01\x00" * 320
    accepted = 0
    for _ in range(50):
        frames = await ser.deserialize(normal)
        accepted += len(frames)
    assert accepted == 50

    # Flood exceeding 64,000 B/s in the same 1s window is dropped safely.
    flood = b"\x01\x00" * 20_000  # 40,000 bytes (> 64k - 32k remaining)
    dropped = await ser.deserialize(flood)
    assert dropped == []


@pytest.mark.asyncio
async def test_telemetry_task_tracker_decouples_and_shuts_down() -> None:
    tracker = TelemetryTaskTracker(max_concurrent=2)
    finished = asyncio.Event()

    class _SlowTelemetry:
        _active = True

        def __init__(self) -> None:
            self.stats = type("Stats", (), {"incomplete_sessions": 0})()

        async def finalize(self, *, end_reason: str, metrics: Any | None = None) -> None:
            await asyncio.sleep(0.15)
            finished.set()

    t0 = time.perf_counter()
    task = tracker.schedule(
        session_id="abc",
        telemetry=_SlowTelemetry(),  # type: ignore[arg-type]
        end_reason="client_ended",
        timeout_seconds=2.0,
    )
    schedule_ms = (time.perf_counter() - t0) * 1000.0
    assert task is not None
    assert schedule_ms < 20.0
    assert tracker.pending_count == 1

    ok = await tracker.wait_all(timeout_seconds=2.0)
    assert ok is True
    assert finished.is_set()
    assert tracker.pending_count == 0


def test_session_end_does_not_wait_for_slow_telemetry_and_allows_reconnect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user_id = uuid.uuid4()
    agent_id = uuid.uuid4()
    org_id = uuid.uuid4()
    cfg = _make_settings(enable_session_history=True)
    app = create_app(cfg)

    async def _slow_finalize(self: Any, *, end_reason: str, metrics: Any | None = None) -> None:
        await asyncio.sleep(0.6)

    monkeypatch.setattr(
        "app.voice.telemetry.SessionTelemetryCollector.finalize",
        _slow_finalize,
    )
    monkeypatch.setattr(
        "app.voice.telemetry.SessionTelemetryCollector.start",
        lambda self: None,
    )

    async def _fake_loader(_db: Any, _user: AuthenticatedUser, _aid: uuid.UUID):
        return (
            AgentConfig(
                agent_id=str(agent_id),
                organization_id=str(org_id),
                name="Test Agent",
                system_prompt="Be concise.",
                greeting_message=None,
                voice_id="aura-asteria-en",
            ),
            None,
        )

    def _fake_pipeline_factory(**kwargs: Any) -> _FakeBundle:
        bundle = _FakeBundle(session_id=kwargs["session_id"])
        # Immediately complete the session loop to simulate clean client disconnect.
        bundle.runner.done.set()
        return bundle

    with TestClient(app) as client:
        app.state.jwt_verifier = _FakeJWTVerifier(user_id)
        app.state.agent_loader = _fake_loader
        app.state.voice_pipeline_factory = _fake_pipeline_factory

        # First session: session_end must arrive well before the 600ms slow telemetry finalize.
        t0 = time.perf_counter()
        with client.websocket_connect(
            "/ws", headers={"Origin": "http://localhost:3000"}
        ) as ws:
            ws.send_text(
                json.dumps(
                    {
                        "type": "authenticate",
                        "access_token": "tok",
                        "agent_id": str(agent_id),
                    }
                )
            )
            end_msg = json.loads(ws.receive_text())
        first_end_ms = (time.perf_counter() - t0) * 1000.0
        assert end_msg["type"] == "session_end"
        assert end_msg["history_status"] == "pending"
        assert first_end_ms < 400.0

        # Immediate reconnect succeeds even while the first telemetry flush is still running.
        with client.websocket_connect(
            "/ws", headers={"Origin": "http://localhost:3000"}
        ) as ws2:
            ws2.send_text(
                json.dumps(
                    {
                        "type": "authenticate",
                        "access_token": "tok",
                        "agent_id": str(agent_id),
                    }
                )
            )
            end_msg2 = json.loads(ws2.receive_text())
        assert end_msg2["type"] == "session_end"
        assert end_msg2["history_status"] == "pending"
        assert app.state.session_manager.active_sessions == 0


def test_session_end_reports_disabled_when_history_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user_id = uuid.uuid4()
    agent_id = uuid.uuid4()
    org_id = uuid.uuid4()
    cfg = _make_settings(enable_session_history=False)
    app = create_app(cfg)

    async def _fake_loader(_db: Any, _user: AuthenticatedUser, _aid: uuid.UUID):
        return (
            AgentConfig(
                agent_id=str(agent_id),
                organization_id=str(org_id),
                name="Test Agent",
                system_prompt="Be concise.",
                greeting_message=None,
                voice_id="aura-asteria-en",
            ),
            None,
        )

    def _fake_pipeline_factory(**kwargs: Any) -> _FakeBundle:
        bundle = _FakeBundle(session_id=kwargs["session_id"])
        bundle.runner.done.set()
        return bundle

    with TestClient(app) as client:
        app.state.jwt_verifier = _FakeJWTVerifier(user_id)
        app.state.agent_loader = _fake_loader
        app.state.voice_pipeline_factory = _fake_pipeline_factory

        with client.websocket_connect(
            "/ws", headers={"Origin": "http://localhost:3000"}
        ) as ws:
            ws.send_text(
                json.dumps(
                    {
                        "type": "authenticate",
                        "access_token": "tok",
                        "agent_id": str(agent_id),
                    }
                )
            )
            end_msg = json.loads(ws.receive_text())
        assert end_msg["type"] == "session_end"
        assert end_msg["history_status"] == "disabled"


# ---------------------------------------------------------------------------
# Idle session timeout tests (all 10 scenarios)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_idle_tracker_silent_user_and_silent_pcm_and_muted_expire() -> None:
    from app.voice.idle import IdleSessionTracker

    now = [100.0]
    tracker = IdleSessionTracker(45.0, clock=lambda: now[0])

    # 1. Completely silent user expires at 45s.
    assert tracker.remaining_seconds() == 45.0
    now[0] = 144.9
    assert tracker.remaining_seconds() == pytest.approx(0.1)
    now[0] = 145.0
    assert tracker.remaining_seconds() == 0.0

    # 2. Continuous silent PCM / 7. Microphone muted never call record_user_activity().
    # Verify wait_until_idle fires promptly once remaining reaches 0.
    short = IdleSessionTracker(0.05)
    t0 = time.monotonic()
    await short.wait_until_idle()
    assert short.expired is True
    assert (time.monotonic() - t0) < 0.5


@pytest.mark.asyncio
async def test_idle_tracker_user_speech_resets_deadline() -> None:
    from app.voice.idle import IdleSessionTracker

    now = [0.0]
    tracker = IdleSessionTracker(45.0, clock=lambda: now[0])

    now[0] = 40.0
    assert tracker.remaining_seconds() == pytest.approx(5.0)
    # 3. User speech before timeout resets the full 45s window.
    tracker.record_user_activity()
    assert tracker.remaining_seconds() == pytest.approx(45.0)
    now[0] = 84.0
    assert tracker.remaining_seconds() == pytest.approx(1.0)
    now[0] = 85.0
    assert tracker.remaining_seconds() == 0.0


@pytest.mark.asyncio
async def test_idle_tracker_holds_prevent_expiry_for_tts_rag_llm_tool() -> None:
    from app.voice.idle import IdleSessionTracker

    now = [0.0]
    tracker = IdleSessionTracker(45.0, clock=lambda: now[0])

    # 4. Assistant speaking beyond idle deadline.
    tracker.begin_hold("tts")
    now[0] = 90.0
    assert tracker.remaining_seconds() is None
    tracker.end_hold("tts")
    # Once speaking finishes, user gets a fresh full 45s window.
    assert tracker.remaining_seconds() == pytest.approx(45.0)

    # 5. Active RAG retrieval holds off expiration.
    now[0] = 130.0
    assert tracker.remaining_seconds() == pytest.approx(5.0)
    with tracker.hold("rag"):
        now[0] = 200.0
        assert tracker.remaining_seconds() is None
    assert tracker.remaining_seconds() == pytest.approx(45.0)

    # Nested / concurrent holds (LLM + tool): releasing one keeps hold active.
    tracker.begin_hold("llm")
    tracker.begin_hold("tool")
    tracker.end_hold("tool")
    now[0] = 260.0
    assert tracker.remaining_seconds() is None
    tracker.clear_hold("llm")
    assert tracker.remaining_seconds() == pytest.approx(45.0)


def test_ws_idle_timeout_pending_confirmation_and_reconnect() -> None:
    from app.voice.telemetry import map_end_reason_to_status

    assert map_end_reason_to_status("idle_timeout") == "timed_out"

    user_id = uuid.uuid4()
    agent_id = uuid.uuid4()
    org_id = uuid.uuid4()
    # Very short timeout to test end-to-end WS idle expiration & reconnect.
    cfg = _make_settings(
        enable_session_history=False,
        idle_session_timeout_seconds=1,
        max_session_duration_seconds=30,
    )
    app = create_app(cfg)
    cleaned_memories: list[bool] = []

    class _FakeToolMemory:
        def clear(self) -> None:
            cleaned_memories.append(True)

    @dataclass
    class _IdleBundle(_FakeBundle):
        tool_memory: _FakeToolMemory = field(default_factory=_FakeToolMemory)

    async def _fake_loader(_db: Any, _user: AuthenticatedUser, _aid: uuid.UUID):
        return (
            AgentConfig(
                agent_id=str(agent_id),
                organization_id=str(org_id),
                name="Dental Agent",
                system_prompt="Be concise.",
                greeting_message=None,
                voice_id="aura-asteria-en",
            ),
            None,
        )

    def _make_bundle(**kwargs: Any) -> _IdleBundle:
        bundle = _IdleBundle(session_id=kwargs["session_id"])

        async def _cancel_and_stop() -> None:
            bundle.task.cancelled = True
            bundle.runner.done.set()

        bundle.task.cancel = _cancel_and_stop  # type: ignore[method-assign]
        return bundle

    with TestClient(app) as client:
        app.state.jwt_verifier = _FakeJWTVerifier(user_id)
        app.state.agent_loader = _fake_loader
        app.state.voice_pipeline_factory = _make_bundle

        # 6. Pending appointment confirmation still expires on idle and clears tool memory.
        with client.websocket_connect(
            "/ws", headers={"Origin": "http://localhost:3000"}
        ) as ws:
            ws.send_text(
                json.dumps(
                    {
                        "type": "authenticate",
                        "access_token": "tok",
                        "agent_id": str(agent_id),
                    }
                )
            )
            err_msg = json.loads(ws.receive_text())
            end_msg = json.loads(ws.receive_text())
        assert err_msg["type"] == "error"
        assert err_msg["code"] == "idle_timeout"
        assert end_msg["type"] == "session_end"
        assert end_msg["reason"] == "idle_timeout"
        assert cleaned_memories == [True]
        assert app.state.session_manager.active_sessions == 0

        # 9. Immediate reconnect after idle timeout succeeds.
        with client.websocket_connect(
            "/ws", headers={"Origin": "http://localhost:3000"}
        ) as ws2:
            ws2.send_text(
                json.dumps(
                    {
                        "type": "authenticate",
                        "access_token": "tok",
                        "agent_id": str(agent_id),
                    }
                )
            )
            err_msg2 = json.loads(ws2.receive_text())
            end_msg2 = json.loads(ws2.receive_text())
        assert err_msg2["code"] == "idle_timeout"
        assert end_msg2["reason"] == "idle_timeout"
        assert app.state.session_manager.active_sessions == 0


def test_ws_absolute_duration_overrides_idle_timeout() -> None:
    user_id = uuid.uuid4()
    agent_id = uuid.uuid4()
    org_id = uuid.uuid4()
    # 10. Absolute max duration (1s) overrides a longer idle timeout (45s).
    cfg = _make_settings(
        enable_session_history=False,
        idle_session_timeout_seconds=45,
        max_session_duration_seconds=1,
    )
    app = create_app(cfg)

    async def _fake_loader(_db: Any, _user: AuthenticatedUser, _aid: uuid.UUID):
        return (
            AgentConfig(
                agent_id=str(agent_id),
                organization_id=str(org_id),
                name="Test Agent",
                system_prompt="Be concise.",
                greeting_message=None,
                voice_id="aura-asteria-en",
            ),
            None,
        )

    with TestClient(app) as client:
        app.state.jwt_verifier = _FakeJWTVerifier(user_id)
        app.state.agent_loader = _fake_loader
        app.state.voice_pipeline_factory = lambda **kw: _FakeBundle(session_id=kw["session_id"])

        with client.websocket_connect(
            "/ws", headers={"Origin": "http://localhost:3000"}
        ) as ws:
            ws.send_text(
                json.dumps(
                    {
                        "type": "authenticate",
                        "access_token": "tok",
                        "agent_id": str(agent_id),
                    }
                )
            )
            err_msg = json.loads(ws.receive_text())
            end_msg = json.loads(ws.receive_text())
        assert err_msg["code"] == "session_timeout"
        assert end_msg["reason"] == "max_duration_reached"
        assert app.state.session_manager.active_sessions == 0


# ---------------------------------------------------------------------------
# Proxy trust, per-user rate limiting, and daily quota accounting tests
# ---------------------------------------------------------------------------


def test_client_ip_key_respects_explicit_proxy_trust_and_resists_spoofing() -> None:
    class _Proxy:
        host = "10.0.0.1"

    spoofed_headers = {
        "cf-connecting-ip": "198.51.100.7",
        "true-client-ip": "198.51.100.8",
        "x-forwarded-for": "1.2.3.4, 203.0.113.9",
    }
    # Default: trust_proxy_headers=False ignores ALL forwarding headers.
    assert client_ip_key(_Proxy(), headers=spoofed_headers, trust_proxy_headers=False) == "10.0.0.1"

    # Enabled: prefers CF-Connecting-IP over X-Forwarded-For.
    assert client_ip_key(_Proxy(), headers=spoofed_headers, trust_proxy_headers=True) == "198.51.100.7"

    # X-Forwarded-For only: takes rightmost valid IP (resists client-prepended spoofing).
    assert (
        client_ip_key(
            _Proxy(),
            headers={"x-forwarded-for": "1.2.3.4, 203.0.113.9"},
            trust_proxy_headers=True,
        )
        == "203.0.113.9"
    )
    # Invalid IP in header falls back safely to peer host.
    assert (
        client_ip_key(
            _Proxy(),
            headers={"cf-connecting-ip": "not-an-ip"},
            trust_proxy_headers=True,
        )
        == "10.0.0.1"
    )


def test_authenticated_users_do_not_share_ip_rate_limit_bucket() -> None:
    from app.auth import AuthError

    user_a = uuid.uuid4()
    user_b = uuid.uuid4()
    cfg = _make_settings(
        database_url=None,
        rate_limit_auth_per_minute=2,
        rate_limit_user_per_minute=3,
    )
    app = create_app(cfg)

    class _MultiUserVerifier:
        async def verify_token(self, token: str) -> AuthenticatedUser:
            if token == "token-a":
                return AuthenticatedUser(user_id=user_a, email="a@example.com")
            if token == "token-b":
                return AuthenticatedUser(user_id=user_b, email="b@example.com")
            raise AuthError("invalid_token", "Invalid access token.")

    with TestClient(app) as client:
        app.state.jwt_verifier = _MultiUserVerifier()

        # Exhaust user A's per-user bucket (3 reqs) from shared peer IP.
        for _ in range(3):
            r = client.get("/api/me", headers={"Authorization": "Bearer token-a"})
            assert r.status_code != 429
        r_a4 = client.get("/api/me", headers={"Authorization": "Bearer token-a"})
        assert r_a4.status_code == 429

        # User B on the exact same peer IP is completely unaffected!
        r_b1 = client.get("/api/me", headers={"Authorization": "Bearer token-b"})
        assert r_b1.status_code != 429

        # Invalid tokens still hit the tight IP-level auth_rate_limiter (2/min).
        assert client.get("/api/me", headers={"Authorization": "Bearer bad"}).status_code == 401
        assert client.get("/api/me", headers={"Authorization": "Bearer bad"}).status_code == 401
        assert client.get("/api/me", headers={"Authorization": "Bearer bad"}).status_code == 429


def test_daily_voice_quota_not_consumed_by_failed_initialization() -> None:
    user_id = uuid.uuid4()
    agent_id = uuid.uuid4()
    org_id = uuid.uuid4()
    cfg = _make_settings(
        enable_session_history=False,
        daily_voice_sessions_per_user=1,
    )
    app = create_app(cfg)

    async def _fake_loader(_db: Any, _user: AuthenticatedUser, _aid: uuid.UUID):
        return (
            AgentConfig(
                agent_id=str(agent_id),
                organization_id=str(org_id),
                name="Test Agent",
                system_prompt="Be concise.",
                greeting_message=None,
                voice_id="aura-asteria-en",
            ),
            None,
        )

    attempts = [0]

    def _flaky_factory(**kwargs: Any) -> _FakeBundle:
        attempts[0] += 1
        if attempts[0] == 1:
            raise RuntimeError("transient init failure")
        b = _FakeBundle(session_id=kwargs["session_id"])
        b.runner.done.set()
        return b

    with TestClient(app) as client:
        app.state.jwt_verifier = _FakeJWTVerifier(user_id)
        app.state.agent_loader = _fake_loader
        app.state.voice_pipeline_factory = _flaky_factory

        # First attempt fails during pipeline build -> must NOT consume daily quota.
        with client.websocket_connect(
            "/ws", headers={"Origin": "http://localhost:3000"}
        ) as ws:
            ws.send_text(
                json.dumps(
                    {
                        "type": "authenticate",
                        "access_token": "tok",
                        "agent_id": str(agent_id),
                    }
                )
            )
            err = json.loads(ws.receive_text())
            _end = json.loads(ws.receive_text())
        assert err["type"] == "error"

        # Second attempt succeeds (consumes the 1 allowed session).
        with client.websocket_connect(
            "/ws", headers={"Origin": "http://localhost:3000"}
        ) as ws2:
            ws2.send_text(
                json.dumps(
                    {
                        "type": "authenticate",
                        "access_token": "tok",
                        "agent_id": str(agent_id),
                    }
                )
            )
            end2 = json.loads(ws2.receive_text())
        assert end2["type"] == "session_end"

        # Third attempt is cleanly rejected with daily_quota_exceeded.
        with client.websocket_connect(
            "/ws", headers={"Origin": "http://localhost:3000"}
        ) as ws3:
            ws3.send_text(
                json.dumps(
                    {
                        "type": "authenticate",
                        "access_token": "tok",
                        "agent_id": str(agent_id),
                    }
                )
            )
            err3 = json.loads(ws3.receive_text())
        assert err3["code"] == "daily_quota_exceeded"


@pytest.mark.asyncio
async def test_telemetry_finalize_never_drops_inflight_tool_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.db.session import DatabaseManager
    from app.voice.telemetry import SessionTelemetryCollector

    cfg = _make_settings()
    db = DatabaseManager(cfg)
    tel = SessionTelemetryCollector(
        session_id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        agent_id=uuid.uuid4(),
        user_id=uuid.uuid4(),
        agent_name_snapshot="Test",
        voice_id_snapshot="aura-asteria-en",
        db=db,
        flush_interval_seconds=0.05,
        write_timeout_seconds=2.0,
    )
    persisted_exec_ids: list[str] = []
    entered_persist = asyncio.Event()

    async def _slow_persist(self: Any, snapshot: Any, events: list[Any]) -> None:
        entered_persist.set()
        await asyncio.sleep(0.15)
        for ev in events:
            if ev.kind == "tool":
                persisted_exec_ids.append(ev.payload["execution_id"])

    monkeypatch.setattr(SessionTelemetryCollector, "_persist_batch", _slow_persist)
    tel.start()
    tel.record_tool_event(
        execution_id="fc_test_check_property_availability",
        tool_name="check_property_availability",
        execution_status="completed",
        turn_id=3,
        generation_id=4,
    )
    await asyncio.wait_for(entered_persist.wait(), timeout=1.0)
    # Finalize while flush_once() is mid-flight inside _persist_batch.
    await tel.finalize(end_reason="client_ended")
    assert tel.tool_execution_count == 1
    assert persisted_exec_ids == ["fc_test_check_property_availability"]
