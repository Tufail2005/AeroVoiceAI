"""Offline unit tests for Supabase JWT verification (JWKS asymmetric + HS256 fallback)."""

import json
import time
import uuid

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec

from app.auth import AuthError, AuthUnavailableError, JWTVerifier, extract_bearer_token
from app.config import Settings

_SUPABASE_URL = "https://example.supabase.co"
_ISSUER = f"{_SUPABASE_URL}/auth/v1"


def _make_es256_keypair(kid: str = "kid-1"):
    private_key = ec.generate_private_key(ec.SECP256R1())
    public_jwk = json.loads(jwt.algorithms.ECAlgorithm.to_jwk(private_key.public_key()))
    public_jwk["kid"] = kid
    public_jwk["use"] = "sig"
    public_jwk["alg"] = "ES256"
    return private_key, public_jwk


def _sign_es256(private_key, claims: dict, kid: str = "kid-1") -> str:
    return jwt.encode(claims, private_key, algorithm="ES256", headers={"kid": kid})


def _valid_claims(sub: str | None = None, **overrides):
    now = int(time.time())
    claims = {
        "sub": str(uuid.uuid4()) if sub is None else sub,
        "aud": "authenticated",
        "iss": _ISSUER,
        "iat": now,
        "exp": now + 3600,
        "email": "user@example.com",
        "role": "authenticated",
    }
    claims.update(overrides)
    return claims


def test_extract_bearer_token() -> None:
    assert extract_bearer_token("Bearer abc.def.ghi") == "abc.def.ghi"
    assert extract_bearer_token("bearer token123") == "token123"
    for bad in (None, "", "Basic abc", "Bearer   ", "abc"):
        with pytest.raises(AuthError):
            extract_bearer_token(bad)


async def test_es256_jwks_valid_and_cached() -> None:
    priv, pub_jwk = _make_es256_keypair("k1")
    user_id = uuid.uuid4()
    token = _sign_es256(priv, _valid_claims(sub=str(user_id)), kid="k1")
    fetch_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal fetch_count
        fetch_count += 1
        assert str(request.url) == f"{_SUPABASE_URL}/auth/v1/.well-known/jwks.json"
        return httpx.Response(200, json={"keys": [pub_jwk]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        verifier = JWTVerifier(
            Settings(_env_file=None, supabase_url=_SUPABASE_URL),
            http_client=client,
        )
        u1 = await verifier.verify_token(token)
        u2 = await verifier.verify_token(token)
        assert u1.user_id == user_id
        assert u1.email == "user@example.com"
        assert u2.user_id == user_id
        assert fetch_count == 1  # cached!


async def test_es256_jwks_key_rotation_refreshes_once() -> None:
    priv1, pub1 = _make_es256_keypair("old-kid")
    priv2, pub2 = _make_es256_keypair("new-kid")
    token1 = _sign_es256(priv1, _valid_claims(), kid="old-kid")
    token2 = _sign_es256(priv2, _valid_claims(), kid="new-kid")
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        keys = [pub1] if calls == 1 else [pub1, pub2]
        return httpx.Response(200, json={"keys": keys})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        verifier = JWTVerifier(
            Settings(_env_file=None, supabase_url=_SUPABASE_URL),
            http_client=client,
        )
        await verifier.verify_token(token1)
        await verifier.verify_token(token2)
        assert calls == 2


@pytest.mark.parametrize(
    "claim_override",
    [
        {"exp": int(time.time()) - 60},
        {"iss": "https://evil.supabase.co/auth/v1"},
        {"aud": "anon"},
        {"sub": "not-a-uuid"},
        {"sub": ""},
    ],
)
async def test_es256_rejects_invalid_claims(claim_override: dict) -> None:
    priv, pub_jwk = _make_es256_keypair("k1")
    token = _sign_es256(priv, _valid_claims(**claim_override), kid="k1")

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"keys": [pub_jwk]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        verifier = JWTVerifier(
            Settings(_env_file=None, supabase_url=_SUPABASE_URL),
            http_client=client,
        )
        with pytest.raises(AuthError) as exc:
            await verifier.verify_token(token)
        assert exc.value.status_code == 401


async def test_es256_rejects_bad_signature_and_malformed_token() -> None:
    priv_good, pub_good = _make_es256_keypair("k1")
    priv_bad, _ = _make_es256_keypair("k1")
    bad_sig_token = _sign_es256(priv_bad, _valid_claims(), kid="k1")
    _ = priv_good

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"keys": [pub_good]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        verifier = JWTVerifier(
            Settings(_env_file=None, supabase_url=_SUPABASE_URL),
            http_client=client,
        )
        for token in (bad_sig_token, "not.a.jwt", ""):
            with pytest.raises(AuthError) as exc:
                await verifier.verify_token(token)
            assert exc.value.status_code == 401


async def test_jwks_network_failure_returns_503() -> None:
    priv, _ = _make_es256_keypair("k1")
    token = _sign_es256(priv, _valid_claims(), kid="k1")

    def handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("network down")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        verifier = JWTVerifier(
            Settings(_env_file=None, supabase_url=_SUPABASE_URL),
            http_client=client,
        )
        with pytest.raises(AuthUnavailableError) as exc:
            await verifier.verify_token(token)
        assert exc.value.status_code == 503


async def test_hs256_fallback_and_unconfigured_fail_closed() -> None:
    secret = "test-legacy-hs256-secret-32-bytes-long!"
    user_id = uuid.uuid4()
    token = jwt.encode(_valid_claims(sub=str(user_id)), secret, algorithm="HS256")
    verifier = JWTVerifier(
        Settings(
            _env_file=None,
            supabase_url=_SUPABASE_URL,
            supabase_jwt_secret=secret,
        )
    )
    user = await verifier.verify_token(token)
    assert user.user_id == user_id

    unconfigured = JWTVerifier(Settings(_env_file=None))
    with pytest.raises(AuthUnavailableError):
        await unconfigured.verify_token(token)
