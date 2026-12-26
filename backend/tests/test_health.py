"""Tests for FastAPI health endpoint and lifespan."""

import httpx
import pytest

from app.config import Settings
from app.main import create_app


@pytest.mark.asyncio
async def test_health_endpoint_response() -> None:
    settings = Settings(_env_file=None, max_concurrent_sessions=1)
    app = create_app(settings)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "active_sessions": 0,
        "max_sessions": 1,
    }


@pytest.mark.asyncio
async def test_health_endpoint_works_without_provider_keys() -> None:
    settings = Settings(_env_file=None, deepgram_api_key=None, groq_api_key=None)
    app = create_app(settings)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


@pytest.mark.asyncio
async def test_cors_restricted_to_configured_origins() -> None:
    settings = Settings(_env_file=None, frontend_url="https://app.example.com")
    app = create_app(settings)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            allowed = await client.get("/health", headers={"Origin": "https://app.example.com"})
            blocked = await client.get("/health", headers={"Origin": "https://evil.example.com"})

    assert allowed.headers.get("access-control-allow-origin") == "https://app.example.com"
    assert "access-control-allow-origin" not in blocked.headers
