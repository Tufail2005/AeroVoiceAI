"""Supabase JWT verification and FastAPI auth/tenant-DB dependencies.

Prefers asymmetric JWT verification via Supabase's JWKS endpoint (ES256/RS256/EdDSA)
with bounded timeouts, TTL caching, and single refresh on key rotation.
Supports legacy HS256 only when ``SUPABASE_JWT_SECRET`` is explicitly configured.
"""

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import httpx
import jwt
from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.db.session import DatabaseManager, set_transaction_identity
from app.rate_limit import SlidingWindowLimiter, client_ip_key

logger = logging.getLogger(__name__)

_ASYMMETRIC_ALGS = frozenset({"ES256", "RS256", "EdDSA"})
_SYMMETRIC_ALGS = frozenset({"HS256"})
_EXPECTED_AUDIENCE = "authenticated"


@dataclass(frozen=True, slots=True)
class AuthenticatedUser:
    """Verified Supabase user identity derived strictly from a validated JWT."""

    user_id: uuid.UUID
    email: str | None = None
    role: str | None = None


class AuthError(Exception):
    """Sanitized authentication failure raised during HTTP or WebSocket auth."""

    def __init__(self, code: str, message: str, *, status_code: int = 401) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


class AuthUnavailableError(AuthError):
    """Raised when auth verification cannot proceed due to missing config or JWKS outage."""

    def __init__(self, message: str = "Authentication service is temporarily unavailable.") -> None:
        super().__init__("auth_unavailable", message, status_code=503)


def extract_bearer_token(authorization: str | None) -> str:
    """Extract a non-empty Bearer token from an Authorization header."""
    if not authorization:
        raise AuthError("missing_token", "Authentication required.")
    parts = authorization.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise AuthError("invalid_token", "Invalid authorization header.")
    token = parts[1].strip()
    if not token:
        raise AuthError("missing_token", "Authentication required.")
    return token


class JWTVerifier:
    """Verifies Supabase access tokens with safe JWKS caching and rotation."""

    def __init__(
        self,
        settings: Settings,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._settings = settings
        self._external_client = http_client
        self._jwks_cache: dict[str, Any] = {}
        self._jwks_fetched_at: float = 0.0
        self._jwks_lock = asyncio.Lock()

    def _is_cache_fresh(self) -> bool:
        if not self._jwks_cache:
            return False
        return (time.monotonic() - self._jwks_fetched_at) < self._settings.jwt_jwks_cache_ttl_seconds

    async def _fetch_jwks(self, *, force_refresh: bool = False) -> dict[str, Any]:
        if not force_refresh and self._is_cache_fresh():
            return self._jwks_cache

        jwks_url = self._settings.supabase_jwks_url
        if not jwks_url:
            raise AuthUnavailableError("Authentication provider is not configured.")

        async with self._jwks_lock:
            if not force_refresh and self._is_cache_fresh():
                return self._jwks_cache

            try:
                timeout = self._settings.jwt_jwks_timeout_seconds
                if self._external_client is not None:
                    resp = await self._external_client.get(jwks_url, timeout=timeout)
                else:
                    async with httpx.AsyncClient(timeout=timeout) as client:
                        resp = await client.get(jwks_url)
                resp.raise_for_status()
                body = resp.json()
            except Exception as exc:
                logger.warning(
                    "jwks_fetch_failed",
                    extra={"exception_type": type(exc).__name__},
                )
                # Fall back to cached keys if still present during a transient outage.
                if self._jwks_cache and not force_refresh:
                    return self._jwks_cache
                raise AuthUnavailableError() from None

            keys = body.get("keys") if isinstance(body, dict) else None
            if not isinstance(keys, list) or not keys:
                logger.warning("jwks_empty_or_invalid")
                raise AuthUnavailableError()

            key_map: dict[str, Any] = {}
            for jwk_dict in keys:
                if not isinstance(jwk_dict, dict):
                    continue
                kid = jwk_dict.get("kid")
                if isinstance(kid, str) and kid:
                    key_map[kid] = jwk_dict

            if not key_map:
                raise AuthUnavailableError()

            self._jwks_cache = key_map
            self._jwks_fetched_at = time.monotonic()
            return key_map

    def _build_public_key(self, jwk_dict: dict[str, Any], alg: str) -> Any:
        if alg == "ES256":
            return jwt.algorithms.ECAlgorithm.from_jwk(jwk_dict)
        if alg == "RS256":
            return jwt.algorithms.RSAAlgorithm.from_jwk(jwk_dict)
        if alg == "EdDSA":
            return jwt.algorithms.OKPAlgorithm.from_jwk(jwk_dict)
        raise AuthError("invalid_token", "Unsupported signing algorithm.")

    async def verify_token(self, token: str) -> AuthenticatedUser:
        """Validate JWT signature, algorithm, issuer, audience, exp, and UUID sub."""
        if not token or not isinstance(token, str):
            raise AuthError("missing_token", "Authentication required.")

        if not self._settings.is_auth_configured:
            raise AuthUnavailableError("Authentication is not configured.")

        try:
            header = jwt.get_unverified_header(token)
        except jwt.PyJWTError:
            raise AuthError("invalid_token", "Invalid access token.") from None

        alg = header.get("alg")
        if not isinstance(alg, str) or alg.lower() == "none":
            raise AuthError("invalid_token", "Invalid access token.")

        issuer = self._settings.supabase_issuer

        if alg in _ASYMMETRIC_ALGS:
            kid = header.get("kid")
            if not isinstance(kid, str) or not kid:
                raise AuthError("invalid_token", "Invalid access token.")
            jwks = await self._fetch_jwks(force_refresh=False)
            jwk_dict = jwks.get(kid)
            if jwk_dict is None:
                # Single refresh on unknown kid to handle key rotation cleanly.
                jwks = await self._fetch_jwks(force_refresh=True)
                jwk_dict = jwks.get(kid)
            if jwk_dict is None:
                raise AuthError("invalid_token", "Invalid access token.")
            try:
                key = self._build_public_key(jwk_dict, alg)
            except Exception:
                raise AuthError("invalid_token", "Invalid access token.") from None
            allowed_algs = [alg]
        elif alg in _SYMMETRIC_ALGS:
            secret = self._settings.supabase_jwt_secret
            if secret is None or not secret.get_secret_value().strip():
                raise AuthError("invalid_token", "Invalid access token.")
            key = secret.get_secret_value()
            allowed_algs = ["HS256"]
        else:
            raise AuthError("invalid_token", "Invalid access token.")

        decode_kwargs: dict[str, Any] = {
            "algorithms": allowed_algs,
            "audience": _EXPECTED_AUDIENCE,
            "options": {"require": ["exp", "sub", "aud"]},
        }
        if issuer:
            decode_kwargs["issuer"] = issuer
            decode_kwargs["options"]["require"].append("iss")

        try:
            claims = jwt.decode(token, key=key, **decode_kwargs)
        except jwt.ExpiredSignatureError:
            raise AuthError("token_expired", "Access token has expired.") from None
        except jwt.PyJWTError:
            raise AuthError("invalid_token", "Invalid access token.") from None

        sub = claims.get("sub")
        if not isinstance(sub, str) or not sub:
            raise AuthError("invalid_token", "Invalid access token.")
        try:
            user_id = uuid.UUID(sub)
        except ValueError:
            raise AuthError("invalid_token", "Invalid access token.") from None

        email = claims.get("email") if isinstance(claims.get("email"), str) else None
        role = claims.get("role") if isinstance(claims.get("role"), str) else None
        return AuthenticatedUser(user_id=user_id, email=email, role=role)


async def get_current_user(request: Request) -> AuthenticatedUser:
    """FastAPI dependency returning the verified Supabase user for this request.

    - Unauthenticated / invalid-token failures are charged to the per-IP
      ``auth_rate_limiter`` (prevents brute-force/DoS without penalizing legitimate
      authenticated users who share a NAT or reverse proxy peer IP).
    - Verified users are rate-limited individually by ``user_rate_limiter`` keyed
      by verified ``user_id`` so normal dashboard navigation and history polling
      never collide across users.
    """
    settings: Settings | None = getattr(request.app.state, "settings", None)
    trust_proxy = bool(getattr(settings, "trust_proxy_headers", False))
    ip_key = client_ip_key(
        request.client,
        headers=request.headers,
        trust_proxy_headers=trust_proxy,
    )
    auth_limiter: SlidingWindowLimiter | None = getattr(
        request.app.state, "auth_rate_limiter", None
    )
    if auth_limiter is not None:
        allowed, retry_after = auth_limiter.check(ip_key)
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail={
                    "code": "rate_limited",
                    "message": "Too many authentication requests. Please try again shortly.",
                },
                headers={"Retry-After": str(retry_after)},
            )
    verifier: JWTVerifier = request.app.state.jwt_verifier
    try:
        token = extract_bearer_token(request.headers.get("authorization"))
        user = await verifier.verify_token(token)
    except AuthError as exc:
        if auth_limiter is not None:
            allowed, retry_after = auth_limiter.allow(ip_key)
            if not allowed:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail={
                        "code": "rate_limited",
                        "message": "Too many authentication requests. Please try again shortly.",
                    },
                    headers={"Retry-After": str(retry_after)},
                ) from None
        raise HTTPException(
            status_code=exc.status_code,
            detail={"code": exc.code, "message": exc.message},
            headers={"WWW-Authenticate": "Bearer"} if exc.status_code == 401 else None,
        ) from None

    user_limiter: SlidingWindowLimiter | None = getattr(
        request.app.state, "user_rate_limiter", None
    )
    if user_limiter is not None:
        allowed, retry_after = user_limiter.allow(f"user:{user.user_id}")
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail={
                    "code": "rate_limited",
                    "message": "Too many requests. Please slow down and try again shortly.",
                },
                headers={"Retry-After": str(retry_after)},
            )
    return user


async def get_tenant_db(
    request: Request,
    user: AuthenticatedUser = Depends(get_current_user),
) -> AsyncIterator[AsyncSession]:
    """Yield a transaction-scoped DB session bound to the verified user's UUID for RLS."""
    db: DatabaseManager = request.app.state.db
    if not db.is_configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "database_unavailable", "message": "Database is not configured."},
        )

    session_factory = db.session_factory()
    async with session_factory() as session:
        async with session.begin():
            await set_transaction_identity(session, user.user_id)
            yield session
