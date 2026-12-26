"""Offline tests for authenticated WS /ws, dynamic AgentConfig, and static greeting."""

import asyncio
import json
import time
import uuid
from types import SimpleNamespace
from typing import Any

import jwt
from starlette.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.voice.metrics import SessionMetrics
from app.voice.pipeline import AgentConfig, compose_system_prompt, queue_greeting_speech

_JWT_SECRET = "ws-test-hs256-secret-32-bytes-long!"
_SUPABASE_URL = "https://example.supabase.co"


def _make_token(user_id: uuid.UUID, *, expired: bool = False) -> str:
    now = int(time.time())
    return jwt.encode(
        {
            "sub": str(user_id),
            "aud": "authenticated",
            "iss": f"{_SUPABASE_URL}/auth/v1",
            "iat": now - 10,
            "exp": now - 1 if expired else now + 3600,
        },
        _JWT_SECRET,
        algorithm="HS256",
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
    async def run(self, task: _StubTask) -> None:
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
    def __init__(self, system_prompt: str = "sys") -> None:
        self.messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]

    def get_messages(self) -> list[dict[str, str]]:
        return list(self.messages)

    def set_messages(self, messages: list[dict[str, str]]) -> None:
        self.messages = list(messages)


class _ClosableService:
    async def close(self) -> None:
        pass


def _settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "frontend_url": "http://localhost:3000",
        "deepgram_api_key": "dg-test",
        "groq_api_key": "groq-test",
        "supabase_url": _SUPABASE_URL,
        "supabase_jwt_secret": _JWT_SECRET,
        "ws_auth_timeout_seconds": 0.5,
        "max_concurrent_sessions": 1,
        "max_session_duration_seconds": 10,
    }
    base.update(overrides)
    return Settings(_env_file=None, **base)


def test_compose_system_prompt_includes_agent_and_platform_rules() -> None:
    cfg = AgentConfig(
        agent_id=str(uuid.uuid4()),
        organization_id=str(uuid.uuid4()),
        name="Dental Desk",
        system_prompt="Help callers politely with general dental questions.",
        greeting_message="Hello!",
        voice_id="aura-luna-en",
    )
    composed = compose_system_prompt(cfg)
    assert "Dental Desk" in composed
    assert "general dental questions" in composed
    assert "Do not fabricate business availability" in composed


def test_ws_rejects_binary_audio_before_auth() -> None:
    app = create_app(_settings())
    called = False

    def factory(**_kwargs: Any) -> Any:
        nonlocal called
        called = True
        raise AssertionError("Provider pipeline must not be created")

    app.state.voice_pipeline_factory = factory
    with TestClient(app) as client:
        with client.websocket_connect("/ws", headers={"origin": "http://localhost:3000"}) as ws:
            ws.send_bytes(b"\x00\x00" * 160)
            err = json.loads(ws.receive_text())
            assert err["type"] == "error"
            assert err["code"] == "auth_required"
    assert called is False


def test_ws_rejects_invalid_and_expired_tokens_without_provider_init() -> None:
    user_id = uuid.uuid4()
    app = create_app(_settings())
    called = False

    def factory(**_kwargs: Any) -> Any:
        nonlocal called
        called = True
        raise AssertionError("Provider pipeline must not be created")

    app.state.voice_pipeline_factory = factory
    with TestClient(app) as client:
        for token, expected in (("bad.jwt.value", "invalid_token"), (_make_token(user_id, expired=True), "token_expired")):
            with client.websocket_connect("/ws", headers={"origin": "http://localhost:3000"}) as ws:
                ws.send_text(
                    json.dumps(
                        {
                            "type": "authenticate",
                            "access_token": token,
                            "agent_id": str(uuid.uuid4()),
                        }
                    )
                )
                err = json.loads(ws.receive_text())
                assert err["code"] == expected
    assert called is False


def test_ws_auth_timeout() -> None:
    app = create_app(_settings(ws_auth_timeout_seconds=0.1))
    with TestClient(app) as client:
        with client.websocket_connect("/ws", headers={"origin": "http://localhost:3000"}) as ws:
            err = json.loads(ws.receive_text())
            assert err["code"] == "auth_timeout"


def test_ws_rejects_unauthorized_and_inactive_agent() -> None:
    owner_a = uuid.uuid4()
    owner_b = uuid.uuid4()
    agent_a = uuid.uuid4()
    inactive_agent = uuid.uuid4()
    app = create_app(_settings())

    async def loader(_db: Any, user: Any, agent_id: uuid.UUID):
        if agent_id == agent_a and user.user_id == owner_a:
            return (
                AgentConfig(
                    agent_id=str(agent_a),
                    organization_id=str(uuid.uuid4()),
                    name="Agent A",
                    system_prompt="Prompt A",
                    greeting_message=None,
                    voice_id="aura-luna-en",
                ),
                None,
            )
        if agent_id == inactive_agent and user.user_id == owner_a:
            return None, "agent_inactive"
        return None, "agent_not_found"

    app.state.agent_loader = loader
    with TestClient(app) as client:
        # Owner B tries Owner A's agent -> denied
        with client.websocket_connect("/ws", headers={"origin": "http://localhost:3000"}) as ws:
            ws.send_text(
                json.dumps(
                    {
                        "type": "authenticate",
                        "access_token": _make_token(owner_b),
                        "agent_id": str(agent_a),
                    }
                )
            )
            err = json.loads(ws.receive_text())
            assert err["code"] == "agent_not_found"

        # Owner A tries inactive agent -> denied
        with client.websocket_connect("/ws", headers={"origin": "http://localhost:3000"}) as ws:
            ws.send_text(
                json.dumps(
                    {
                        "type": "authenticate",
                        "access_token": _make_token(owner_a),
                        "agent_id": str(inactive_agent),
                    }
                )
            )
            err = json.loads(ws.receive_text())
            assert err["code"] == "agent_inactive"


def test_ws_authenticated_session_passes_agent_config_and_greeting() -> None:
    owner_a = uuid.uuid4()
    agent_a = uuid.uuid4()
    captured: dict[str, Any] = {}
    app = create_app(_settings())

    async def loader(_db: Any, user: Any, agent_id: uuid.UUID):
        assert user.user_id == owner_a
        assert agent_id == agent_a
        return (
            AgentConfig(
                agent_id=str(agent_a),
                organization_id=str(uuid.uuid4()),
                name="SmileCare Receptionist",
                system_prompt="Be warm and concise.",
                greeting_message="Hello, welcome to SmileCare.",
                voice_id="aura-luna-en",
            ),
            None,
        )

    def factory(**kwargs: Any) -> Any:
        cfg: AgentConfig = kwargs["agent_config"]
        captured["agent_config"] = cfg
        task = _StubTask()
        metrics = kwargs["metrics"]
        bundle = SimpleNamespace(
            session_id=kwargs["session_id"],
            task=task,
            runner=_StubRunner(),
            transport=_StubTransport(),
            context=_StubContext(compose_system_prompt(cfg)),
            metrics=metrics,
            stt=_ClosableService(),
            llm=_ClosableService(),
            tts=_ClosableService(),
        )
        captured["bundle"] = bundle
        return bundle

    app.state.agent_loader = loader
    app.state.voice_pipeline_factory = factory

    with TestClient(app) as client:
        with client.websocket_connect("/ws", headers={"origin": "http://localhost:3000"}) as ws:
            ws.send_text(
                json.dumps(
                    {
                        "type": "authenticate",
                        "access_token": _make_token(owner_a),
                        "agent_id": str(agent_a),
                    }
                )
            )
            # Trigger disconnect once pipeline starts.
            ws.send_text(json.dumps({"type": "end_session"}))
            msgs = []
            try:
                while True:
                    msgs.append(json.loads(ws.receive_text()))
            except Exception:
                pass

    cfg = captured["agent_config"]
    assert cfg.voice_id == "aura-luna-en"
    assert cfg.name == "SmileCare Receptionist"

    bundle = captured["bundle"]
    queued = bundle.task.queued
    ready = queued[0].message
    assert ready["type"] == "session_ready"
    assert ready["agent_id"] == str(agent_a)
    assert ready["voice_id"] == "aura-luna-en"
    # Greeting transcript + TTSSpeakFrame queued exactly once without invoking LLM.
    assert queued[1].message["type"] == "transcript"
    assert queued[1].message["role"] == "assistant"
    assert queued[1].message["text"] == "Hello, welcome to SmileCare."
    assert queued[2].text == "Hello, welcome to SmileCare."
    assert queued[2].append_to_context is False


async def test_greeting_interruption_invalidates_generation() -> None:
    metrics = SessionMetrics(session_id="s-greet")
    bundle = SimpleNamespace(
        session_id="s-greet",
        metrics=metrics,
        context=_StubContext(),
        task=_StubTask(),
    )
    gen_id = await queue_greeting_speech(bundle, "Hello there!")
    assert gen_id == 1
    assert metrics.is_generation_valid(gen_id) is True

    invalidated = metrics.invalidate_active_generation(reason="user_speech", generation_id=gen_id)
    assert invalidated is not None
    assert invalidated.generation_id == gen_id
    assert metrics.is_generation_allowed_for_audio(gen_id) is False
