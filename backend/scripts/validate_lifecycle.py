"""Repeated mocked session lifecycle validation script for Milestone 1.5.

Exercises 12 sequential connect/disconnect cycles including normal closures,
abrupt disconnects, failures during generation, session timeouts, immediate
reconnects, and concurrent second-client rejections.

Usage:
    uv run python scripts/validate_lifecycle.py
"""

import asyncio
import json
import os
import time
import tracemalloc
import uuid
from types import SimpleNamespace
from typing import Any

import jwt
from starlette.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.voice.pipeline import AgentConfig

_TEST_JWT_SECRET = "lifecycle-validation-hs256-secret-32b!"
_TEST_SUPABASE_URL = "https://example.supabase.co"
_TEST_AGENT_ID = uuid.uuid4()


def _make_auth_frame() -> str:
    now = int(time.time())
    token = jwt.encode(
        {
            "sub": str(uuid.uuid4()),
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


async def _mock_agent_loader(_db: Any, _user: Any, agent_id: uuid.UUID) -> Any:
    return (
        AgentConfig(
            agent_id=str(agent_id),
            organization_id=str(uuid.uuid4()),
            name="Lifecycle Test Agent",
            system_prompt="You are a concise voice assistant.",
            greeting_message=None,
            voice_id="aura-asteria-en",
        ),
        None,
    )


class _StubTask:
    def __init__(self) -> None:
        self.cancelled = False
        self._done = asyncio.Event()

    async def queue_frame(self, frame: Any) -> None:
        pass

    async def cancel(self) -> None:
        self.cancelled = True
        self._done.set()


class _StubRunner:
    def __init__(self, *, mode: str = "wait", delay: float = 0.0) -> None:
        self.mode = mode
        self.delay = delay

    async def run(self, task: _StubTask) -> None:
        if self.mode == "fail":
            await asyncio.sleep(0.01)
            raise ConnectionResetError("simulated mid-generation failure")
        if self.mode == "sleep":
            await asyncio.sleep(self.delay)
            return
        await task._done.wait()


class _StubTransport:
    def event_handler(self, name: str) -> Any:
        def decorator(fn: Any) -> Any:
            return fn

        return decorator


class _StubContext:
    def __init__(self) -> None:
        self.messages: list[dict[str, str]] = [{"role": "system", "content": "sys"}]

    def set_messages(self, messages: list[dict[str, str]]) -> None:
        self.messages = list(messages)


class _TrackedProvider:
    def __init__(self, counter: dict[str, int]) -> None:
        self._counter = counter
        self._closed = False
        self._counter["open"] += 1

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._counter["open"] -= 1


def _rss_mb() -> float | None:
    try:
        import psutil  # type: ignore[import-untyped]

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)
    except Exception:
        return None


def main() -> None:
    tracemalloc.start()
    settings = Settings(
        _env_file=None,
        frontend_url="http://localhost:3000",
        deepgram_api_key="dg-mock",
        groq_api_key="groq-mock",
        supabase_url=_TEST_SUPABASE_URL,
        supabase_jwt_secret=_TEST_JWT_SECRET,
        max_concurrent_sessions=1,
        max_session_duration_seconds=1,
    )
    app = create_app(settings)
    provider_counts = {"open": 0}
    seen_ids: list[str] = []
    scenarios = [
        "normal",
        "abrupt",
        "fail_generation",
        "timeout",
        "concurrent_reject",
        "normal",
        "abrupt",
        "fail_generation",
        "normal",
        "concurrent_reject",
        "abrupt",
        "normal",
    ]
    current_scenario = "normal"

    def factory(**kwargs: Any) -> SimpleNamespace:
        sid = kwargs["session_id"]
        seen_ids.append(sid)
        if current_scenario == "fail_generation":
            runner = _StubRunner(mode="fail")
        elif current_scenario == "timeout":
            runner = _StubRunner(mode="sleep", delay=3.0)
        elif current_scenario == "normal":
            runner = _StubRunner(mode="sleep", delay=0.02)
        else:
            runner = _StubRunner(mode="wait")
        return SimpleNamespace(
            session_id=sid,
            task=_StubTask(),
            runner=runner,
            transport=_StubTransport(),
            context=_StubContext(),
            stt=_TrackedProvider(provider_counts),
            llm=_TrackedProvider(provider_counts),
            tts=_TrackedProvider(provider_counts),
        )

    headers = {"Origin": "http://localhost:3000"}
    mem_before_kb, _ = tracemalloc.get_traced_memory()
    print(f"Starting 12-cycle validation (traced_mem={mem_before_kb / 1024:.1f} KiB, rss_mb={_rss_mb()})")

    with TestClient(app) as client:
        app.state.agent_loader = _mock_agent_loader
        app.state.voice_pipeline_factory = factory
        for idx, scenario in enumerate(scenarios, start=1):
            current_scenario = scenario
            t0 = time.perf_counter()
            if scenario == "concurrent_reject":
                with client.websocket_connect("/ws", headers=headers) as ws1:
                    ws1.send_text(_make_auth_frame())
                    init_ms = (time.perf_counter() - t0) * 1000.0
                    with client.websocket_connect("/ws", headers=headers) as ws2:
                        ws2.send_text(_make_auth_frame())
                        msg = json.loads(ws2.receive_text())
                        assert msg["code"] == "server_busy", msg
                    ws1.close()
                disc_ms = (time.perf_counter() - t0) * 1000.0
            elif scenario == "abrupt":
                with client.websocket_connect("/ws", headers=headers) as ws:
                    ws.send_text(_make_auth_frame())
                    init_ms = (time.perf_counter() - t0) * 1000.0
                    t_disc = time.perf_counter()
                    ws.close()
                disc_ms = (time.perf_counter() - t_disc) * 1000.0
            elif scenario == "fail_generation":
                with client.websocket_connect("/ws", headers=headers) as ws:
                    ws.send_text(_make_auth_frame())
                    init_ms = (time.perf_counter() - t0) * 1000.0
                    err = json.loads(ws.receive_text())
                    assert err["type"] == "error", err
                    _ = json.loads(ws.receive_text())
                disc_ms = (time.perf_counter() - t0) * 1000.0
            elif scenario == "timeout":
                with client.websocket_connect("/ws", headers=headers) as ws:
                    ws.send_text(_make_auth_frame())
                    init_ms = (time.perf_counter() - t0) * 1000.0
                    err = json.loads(ws.receive_text())
                    assert err["code"] == "session_timeout", err
                    _ = json.loads(ws.receive_text())
                disc_ms = (time.perf_counter() - t0) * 1000.0
            else:
                with client.websocket_connect("/ws", headers=headers) as ws:
                    ws.send_text(_make_auth_frame())
                    init_ms = (time.perf_counter() - t0) * 1000.0
                    end = json.loads(ws.receive_text())
                    assert end["reason"] == "completed", end
                disc_ms = (time.perf_counter() - t0) * 1000.0

            active = client.get("/health").json()["active_sessions"]
            cur_kb, peak_kb = tracemalloc.get_traced_memory()
            print(
                f"cycle={idx:02d} scenario={scenario:<17} sid={seen_ids[-1][:10]} "
                f"init_ms={init_ms:6.2f} close_ms={disc_ms:6.2f} "
                f"active={active} open_providers={provider_counts['open']} "
                f"traced_kib={cur_kb / 1024:.1f} peak_kib={peak_kb / 1024:.1f}"
            )
            assert active == 0, f"Active sessions did not return to 0: {active}"
            assert provider_counts["open"] == 0, f"Leaked providers: {provider_counts['open']}"

    assert len(set(seen_ids)) == len(seen_ids), "Duplicate session IDs detected!"
    mem_after_kb, peak_after_kb = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(
        f"PASS: {len(seen_ids)} unique sessions, 0 active, 0 open providers, "
        f"traced_end_kib={mem_after_kb / 1024:.1f}, peak_kib={peak_after_kb / 1024:.1f}, rss_mb={_rss_mb()}"
    )


if __name__ == "__main__":
    main()
