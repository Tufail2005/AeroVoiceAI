"""Configurable multi-provider LLM service with bounded failover and health tracking.

Supports Google Gemini (OpenAI-compatible endpoint) and Groq using the already
installed ``openai`` SDK (``max_retries=0``) with reused, bounded ``httpx``
connection pools and zero new runtime dependencies.

Preserves Pipecat 1.19.0 compatibility, generation ownership, interruption
safety, tool-call result continuation (including Gemini ``thought_signature``
isolation), and deterministic graceful degradation when all providers fail.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import re
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

import httpx
from openai import AsyncOpenAI

from pipecat.adapters.llm.services.open_ai_adapter import OpenAILLMAdapter
from pipecat.frames.frames import (
    Frame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    OutputTransportMessageUrgentFrame,
    TTSSpeakFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import FunctionCallFromLLM, LLMService
from pipecat.services.settings import LLMSettings

from pydantic import SecretStr

from app.config import Settings
from app.voice.protocol import make_control_event

logger = logging.getLogger(__name__)

CLOUDFLARE_OPENAI_BASE_URL_TEMPLATE = (
    "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1"
)
GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GROQ_OPENAI_BASE_URL = "https://api.groq.com/openai/v1"

DETERMINISTIC_UNAVAILABLE_MESSAGE = (
    "I'm sorry, I'm temporarily unable to respond. Please try again shortly."
)

# Minimum time between consecutive spoken fallback announcements in one session
# so repeated provider failures never spam TTS continuously.
FALLBACK_SPEECH_DEDUP_SECONDS = 20.0

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_thinking_tags(text: str) -> str:
    """Remove any accidental inline ``<think>...</think>`` blocks before TTS."""
    if "<think" not in text.lower():
        return text
    return _THINK_TAG_RE.sub("", text)


def parse_retry_after_seconds(exc: BaseException, *, max_seconds: float = 300.0) -> float | None:
    """Extract and clamp numeric ``Retry-After`` seconds from an HTTP error."""
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None)
    if not headers:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return None
    try:
        val = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    if val <= 0 or val != val:
        return None
    return min(val, max_seconds)


ErrorScope = Literal["model", "provider", "none"]


@dataclass(slots=True, frozen=True)
class ClassifiedLLMError:
    code: str
    retryable_failover: bool
    scope: ErrorScope
    cooldown_seconds: float | None = None
    status_code: int | None = None


def classify_llm_error(
    exc: BaseException,
    *,
    default_cooldown_seconds: float = 60.0,
    max_cooldown_seconds: float = 300.0,
) -> ClassifiedLLMError:
    """Classify an LLM provider exception safely without leaking secrets or bodies."""
    status = getattr(exc, "status_code", None)
    if status is None:
        resp = getattr(exc, "response", None)
        status = getattr(resp, "status_code", None)
    exc_name = type(exc).__name__.lower()
    raw_msg = str(exc).lower()

    if isinstance(exc, (TimeoutError, httpx.TimeoutException)) or "timeout" in exc_name or "timed out" in raw_msg:
        return ClassifiedLLMError(
            code="provider_timeout",
            retryable_failover=True,
            scope="model",
            cooldown_seconds=min(15.0, max_cooldown_seconds),
            status_code=status if isinstance(status, int) else None,
        )

    if status in (401, 403) or "authentication" in exc_name or "unauthorized" in raw_msg or "invalid api key" in raw_msg:
        return ClassifiedLLMError(
            code="provider_authentication_failed",
            retryable_failover=True,
            scope="provider",
            cooldown_seconds=max_cooldown_seconds,
            status_code=status if isinstance(status, int) else None,
        )

    if status == 404 or "not found" in raw_msg and "model" in raw_msg or "model_not_found" in raw_msg:
        return ClassifiedLLMError(
            code="invalid_model",
            retryable_failover=True,
            scope="model",
            cooldown_seconds=max_cooldown_seconds,
            status_code=status if isinstance(status, int) else 404,
        )

    if status == 429 or "ratelimit" in exc_name or "rate limit" in raw_msg or "quota" in raw_msg:
        retry_after = parse_retry_after_seconds(exc, max_seconds=max_cooldown_seconds)
        cooldown = retry_after if retry_after is not None else min(default_cooldown_seconds, max_cooldown_seconds)
        return ClassifiedLLMError(
            code="provider_rate_limited",
            retryable_failover=True,
            scope="model",
            cooldown_seconds=cooldown,
            status_code=429,
        )

    if isinstance(status, int) and status in (500, 502, 503, 504):
        retry_after = parse_retry_after_seconds(exc, max_seconds=max_cooldown_seconds)
        cooldown = retry_after if retry_after is not None else min(20.0, max_cooldown_seconds)
        return ClassifiedLLMError(
            code=f"provider_http_{status}",
            retryable_failover=True,
            scope="model",
            cooldown_seconds=cooldown,
            status_code=status,
        )

    if isinstance(exc, (ConnectionError, OSError, httpx.ConnectError, httpx.NetworkError)) or "connection" in exc_name:
        return ClassifiedLLMError(
            code="provider_connection_failed",
            retryable_failover=True,
            scope="provider",
            cooldown_seconds=min(30.0, max_cooldown_seconds),
            status_code=status if isinstance(status, int) else None,
        )

    if status == 400:
        return ClassifiedLLMError(
            code="provider_bad_request",
            retryable_failover=False,
            scope="none",
            cooldown_seconds=None,
            status_code=400,
        )

    return ClassifiedLLMError(
        code="provider_error",
        retryable_failover=True,
        scope="model",
        cooldown_seconds=min(15.0, max_cooldown_seconds),
        status_code=status if isinstance(status, int) else None,
    )


@dataclass(slots=True)
class _HealthEntry:
    cooldown_until: float = 0.0
    reason: str | None = None
    failure_count: int = 0
    probe_in_flight: bool = False
    recent_ttft_ms: list[float] = field(default_factory=list)


MAX_RECENT_LATENCY_SAMPLES = 5


class ProviderHealthRegistry:
    """Process-local bounded circuit breaker using monotonic clocks.

    Distinguishes provider-level cooldowns (e.g., auth/network failure) from
    model-level cooldowns (e.g., 429 quota or invalid model) and serializes
    half-open recovery probes so concurrent callers do not storm an endpoint.
    """

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        max_entries: int = 64,
    ) -> None:
        self._clock = clock
        self._max_entries = max(4, max_entries)
        self._providers: dict[str, _HealthEntry] = {}
        self._models: dict[tuple[str, str], _HealthEntry] = {}

    def _evict_if_needed(self, store: dict[Any, _HealthEntry]) -> None:
        if len(store) <= self._max_entries:
            return
        oldest_key = min(store, key=lambda k: store[k].cooldown_until)
        store.pop(oldest_key, None)

    def try_acquire(self, provider: str, model: str) -> tuple[bool, str | None]:
        """Return ``(allowed, skip_reason)`` for one request attempt."""
        now = self._clock()
        prov = self._providers.get(provider)
        if prov is not None:
            if prov.cooldown_until > now:
                return False, prov.reason or "provider_cooldown"
            if prov.probe_in_flight:
                return False, "provider_recovery_probe_in_flight"

        mod = self._models.get((provider, model))
        if mod is not None:
            if mod.cooldown_until > now:
                return False, mod.reason or "model_cooldown"
            if mod.probe_in_flight:
                return False, "model_recovery_probe_in_flight"

        # If either entry just exited cooldown, allow a single probe request.
        if prov is not None and prov.cooldown_until > 0:
            prov.probe_in_flight = True
        if mod is not None and mod.cooldown_until > 0:
            mod.probe_in_flight = True
        return True, None

    def record_success(self, provider: str, model: str, *, ttft_ms: float | None = None) -> None:
        self._providers.pop(provider, None)
        entry = self._models.get((provider, model))
        if entry is None:
            if ttft_ms is None:
                return
            entry = _HealthEntry()
            self._models[(provider, model)] = entry
            self._evict_if_needed(self._models)
        entry.cooldown_until = 0.0
        entry.reason = None
        entry.failure_count = 0
        entry.probe_in_flight = False
        if ttft_ms is not None and ttft_ms > 0:
            entry.recent_ttft_ms.append(float(ttft_ms))
            if len(entry.recent_ttft_ms) > MAX_RECENT_LATENCY_SAMPLES:
                entry.recent_ttft_ms = entry.recent_ttft_ms[-MAX_RECENT_LATENCY_SAMPLES:]

    def recent_latency_ms(self, provider: str, model: str) -> float | None:
        entry = self._models.get((provider, model))
        if entry is None or not entry.recent_ttft_ms:
            return None
        return round(sum(entry.recent_ttft_ms) / len(entry.recent_ttft_ms), 2)

    def is_cooling_down(self, provider: str, model: str) -> bool:
        now = self._clock()
        prov = self._providers.get(provider)
        if prov is not None and prov.cooldown_until > now:
            return True
        mod = self._models.get((provider, model))
        return mod is not None and mod.cooldown_until > now

    def record_failure(
        self,
        provider: str,
        model: str,
        *,
        scope: ErrorScope,
        reason: str,
        cooldown_seconds: float | None,
    ) -> None:
        now = self._clock()
        prov = self._providers.get(provider)
        if prov is not None:
            prov.probe_in_flight = False
        mod = self._models.get((provider, model))
        if mod is not None:
            mod.probe_in_flight = False

        if scope == "none" or not cooldown_seconds or cooldown_seconds <= 0:
            return

        if scope == "provider":
            entry = self._providers.setdefault(provider, _HealthEntry())
            self._evict_if_needed(self._providers)
        else:
            entry = self._models.setdefault((provider, model), _HealthEntry())
            self._evict_if_needed(self._models)

        entry.failure_count += 1
        entry.reason = reason
        entry.cooldown_until = max(entry.cooldown_until, now + cooldown_seconds)
        entry.probe_in_flight = False

    def release_probe(self, provider: str, model: str) -> None:
        """Clear half-open probe lock when a request is cancelled before completion."""
        prov = self._providers.get(provider)
        if prov is not None:
            prov.probe_in_flight = False
        mod = self._models.get((provider, model))
        if mod is not None:
            mod.probe_in_flight = False

    def snapshot(self) -> dict[str, Any]:
        now = self._clock()
        return {
            "providers": {
                p: {
                    "remaining_cooldown_s": round(max(0.0, e.cooldown_until - now), 2),
                    "reason": e.reason,
                    "failures": e.failure_count,
                }
                for p, e in self._providers.items()
                if e.cooldown_until > now or e.probe_in_flight
            },
            "models": {
                f"{p}:{m}": {
                    "remaining_cooldown_s": round(max(0.0, e.cooldown_until - now), 2),
                    "reason": e.reason,
                    "failures": e.failure_count,
                }
                for (p, m), e in self._models.items()
                if e.cooldown_until > now or e.probe_in_flight
            },
        }


# Process-local shared health registry (no Redis needed on single-worker Render Free).
DEFAULT_HEALTH_REGISTRY = ProviderHealthRegistry()


@dataclass(slots=True, frozen=True)
class LLMTarget:
    provider: Literal["cloudflare", "gemini", "groq"]
    model: str
    base_url: str
    api_key: SecretStr | str
    reasoning_effort: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.api_key, str):
            object.__setattr__(self, "api_key", SecretStr(self.api_key))

    @property
    def raw_api_key(self) -> str:
        if isinstance(self.api_key, SecretStr):
            return self.api_key.get_secret_value()
        return self.api_key


def build_llm_targets(settings: Settings) -> list[LLMTarget]:
    """Resolve configured ``(provider, model)`` chain into concrete ``LLMTarget`` objects.

    Skips targets whose provider credential is missing; raises ``ValueError``
    only if no eligible target has a configured key.
    """
    chain = settings.resolved_llm_chain()
    targets: list[LLMTarget] = []
    for provider, model in chain:
        if provider == "cloudflare":
            acct_obj = settings.cloudflare_account_id
            tok_obj = settings.cloudflare_api_token
            if (
                not acct_obj
                or not acct_obj.get_secret_value().strip()
                or not tok_obj
                or not tok_obj.get_secret_value().strip()
            ):
                continue
            acct_id = acct_obj.get_secret_value().strip()
            targets.append(
                LLMTarget(
                    provider="cloudflare",
                    model=model,
                    base_url=CLOUDFLARE_OPENAI_BASE_URL_TEMPLATE.format(account_id=acct_id),
                    api_key=SecretStr(tok_obj.get_secret_value().strip()),
                    reasoning_effort=None,
                )
            )
        elif provider == "gemini":
            key_obj = settings.gemini_api_key
            if not key_obj or not key_obj.get_secret_value().strip():
                continue
            targets.append(
                LLMTarget(
                    provider="gemini",
                    model=model,
                    base_url=GEMINI_OPENAI_BASE_URL,
                    api_key=SecretStr(key_obj.get_secret_value().strip()),
                    reasoning_effort=settings.llm_gemini_reasoning_effort,
                )
            )
        elif provider == "groq":
            key_obj = settings.groq_api_key
            if not key_obj or not key_obj.get_secret_value().strip():
                continue
            targets.append(
                LLMTarget(
                    provider="groq",
                    model=model,
                    base_url=GROQ_OPENAI_BASE_URL,
                    api_key=SecretStr(key_obj.get_secret_value().strip()),
                    reasoning_effort=settings.llm_groq_reasoning_effort,
                )
            )
    if not targets:
        raise ValueError("No LLM provider credentials configured for resolved LLM chain.")
    return targets


def _extract_thought_signature(tool_call_delta: Any) -> str | None:
    """Extract Gemini ``extra_content.google.thought_signature`` if present on a tool call."""
    extra = getattr(tool_call_delta, "extra_content", None)
    if extra is None:
        model_extra = getattr(tool_call_delta, "model_extra", None)
        if isinstance(model_extra, dict):
            extra = model_extra.get("extra_content")
    if isinstance(extra, dict):
        google = extra.get("google")
        if isinstance(google, dict):
            sig = google.get("thought_signature")
            if isinstance(sig, str) and sig:
                return sig
    return None


def _summarize_tool_exchange_as_text(
    assistant_msg: dict[str, Any],
    tool_msgs: list[dict[str, Any]],
) -> str:
    """Flatten an unsigned/incomplete tool exchange into safe plain assistant text.

    Used when sending history that originated on Groq (no Gemini ``thought_signature``)
    back to Gemini so Gemini never rejects the request with HTTP 400.
    """
    parts: list[str] = []
    content = assistant_msg.get("content")
    if isinstance(content, str) and content.strip():
        parts.append(content.strip())
    for tmsg in tool_msgs:
        t_content = tmsg.get("content")
        if isinstance(t_content, str) and t_content.strip():
            # Keep compact factual summary without raw JSON brackets.
            snippet = t_content.strip()
            if len(snippet) > 600:
                snippet = snippet[:597] + "..."
            parts.append(f"[Previous tool result] {snippet}")
    if not parts:
        parts.append("[Previous tool lookup completed]")
    return "\n".join(parts)


def describe_messages_structure(
    messages: list[dict[str, Any]],
    *,
    has_tools: bool = False,
    has_tool_choice: bool = False,
) -> dict[str, Any]:
    """Return sanitized structural metadata for an LLM request.

    Never includes transcripts, prompts, customer data, secrets, or raw tool arguments.
    """
    roles: list[str] = []
    tool_call_count = 0
    tool_result_count = 0
    thought_sig_count = 0
    empty_content_count = 0
    tc_ids: set[str] = set()
    tr_ids: set[str] = set()
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role", "unknown"))
        roles.append(role)
        content = m.get("content")
        if role in ("user", "assistant", "system") and (
            content is None or (isinstance(content, str) and not content.strip())
        ):
            if not m.get("tool_calls"):
                empty_content_count += 1
        tcs = m.get("tool_calls")
        if isinstance(tcs, list):
            for tc in tcs:
                if isinstance(tc, dict):
                    tool_call_count += 1
                    tid = tc.get("id")
                    if isinstance(tid, str) and tid:
                        tc_ids.add(tid)
                    extra = tc.get("extra_content")
                    if (
                        isinstance(extra, dict)
                        and isinstance(extra.get("google"), dict)
                        and isinstance(extra["google"].get("thought_signature"), str)
                        and extra["google"]["thought_signature"]
                    ):
                        thought_sig_count += 1
        if role == "tool":
            tool_result_count += 1
            tid = m.get("tool_call_id")
            if isinstance(tid, str) and tid:
                tr_ids.add(tid)
    return {
        "msg_count": len(messages),
        "roles": roles,
        "tool_call_count": tool_call_count,
        "tool_result_count": tool_result_count,
        "thought_sig_count": thought_sig_count,
        "empty_content_count": empty_content_count,
        "tool_call_ids_matched": tc_ids == tr_ids,
        "has_tools": has_tools,
        "has_tool_choice": has_tool_choice,
    }


def sanitize_messages_for_provider(
    messages: list[dict[str, Any]],
    *,
    provider: str,
    thought_signatures: dict[str, str],
    target_model: str | None = None,
    thought_signature_models: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Sanitize and adapt conversation history for ``provider``.

    Fixes cross-provider serialization issues that cause Gemini HTTP 400:
    - Attaches captured ``extra_content.google.thought_signature`` to Gemini ``tool_calls``.
    - Converts historical ``assistant`` + ``tool`` exchanges missing a Gemini
      ``thought_signature`` (e.g. produced during Gemini -> Groq failover) into
      plain-text assistant notes so Gemini never receives unsigned ``tool_calls``.
    - Drops orphaned ``tool`` messages lacking a matching preceding ``tool_call_id``.
    - Converts truncated/incomplete ``assistant`` ``tool_calls`` missing their
      corresponding ``tool`` results into plain-text notes.
    - Strips Gemini ``extra_content`` / ``thought_signature`` metadata for Groq.
    - Drops empty non-tool user/assistant messages.

    Returns ``(sanitized_messages, sanitized_diagnostics)``. Diagnostics NEVER
    include prompts, user transcripts, tool arguments, or credentials.
    """
    out: list[dict[str, Any]] = []
    stats: dict[str, Any] = {
        "provider": provider,
        "input_msg_count": len(messages),
        "unsigned_tc_converted": 0,
        "incomplete_tc_converted": 0,
        "orphan_tool_dropped": 0,
        "empty_msg_dropped": 0,
    }

    i = 0
    n = len(messages)
    while i < n:
        msg = messages[i]
        role = msg.get("role")

        # Orphaned tool message without a preceding assistant tool_calls block.
        if role == "tool":
            stats["orphan_tool_dropped"] += 1
            i += 1
            continue

        tool_calls = msg.get("tool_calls")
        if role == "assistant" and isinstance(tool_calls, list) and tool_calls:
            # Collect immediately following tool result messages matching these IDs.
            tc_ids: list[str] = []
            for tc in tool_calls:
                if isinstance(tc, dict) and isinstance(tc.get("id"), str) and tc["id"]:
                    tc_ids.append(tc["id"])
            tc_id_set = set(tc_ids)

            matched_tools: list[dict[str, Any]] = []
            j = i + 1
            while j < n and messages[j].get("role") == "tool":
                tmsg = messages[j]
                tid = tmsg.get("tool_call_id")
                if isinstance(tid, str) and tid in tc_id_set:
                    matched_tools.append(tmsg)
                else:
                    stats["orphan_tool_dropped"] += 1
                j += 1

            matched_ids = {t.get("tool_call_id") for t in matched_tools}
            is_complete = bool(tc_ids) and tc_id_set.issubset(matched_ids)

            if not is_complete:
                # Truncated/interrupted tool exchange -> flatten cleanly.
                stats["incomplete_tc_converted"] += 1
                out.append(
                    {
                        "role": "assistant",
                        "content": _summarize_tool_exchange_as_text(msg, matched_tools),
                    }
                )
                i = j
                continue

            # Prepare provider-specific tool_calls copy.
            new_tcs: list[dict[str, Any]] = []
            all_signed_for_gemini = True
            for tc in tool_calls:
                tc_copy = copy.deepcopy(tc) if isinstance(tc, dict) else tc
                if isinstance(tc_copy, dict):
                    if provider == "gemini":
                        tc_id = tc_copy.get("id")
                        sig = thought_signatures.get(tc_id) if isinstance(tc_id, str) else None
                        sig_model = (
                            thought_signature_models.get(tc_id)
                            if (thought_signature_models and isinstance(tc_id, str))
                            else None
                        )
                        existing_extra = tc_copy.get("extra_content")
                        existing_sig = (
                            existing_extra.get("google", {}).get("thought_signature")
                            if isinstance(existing_extra, dict)
                            and isinstance(existing_extra.get("google"), dict)
                            else None
                        )
                        final_sig = sig or (existing_sig if isinstance(existing_sig, str) and existing_sig else None)
                        # Gemini thought signatures are bound to the issuing model;
                        # flatten when failing over from e.g. gemini-3.5 to gemini-3.1.
                        model_mismatch = (
                            target_model is not None
                            and sig_model is not None
                            and sig_model != target_model
                        )
                        if final_sig and not model_mismatch:
                            extra = tc_copy.setdefault("extra_content", {})
                            if isinstance(extra, dict):
                                google = extra.setdefault("google", {})
                                if isinstance(google, dict):
                                    google["thought_signature"] = final_sig
                        else:
                            all_signed_for_gemini = False
                    else:
                        tc_copy.pop("extra_content", None)
                new_tcs.append(tc_copy)

            if provider == "gemini" and not all_signed_for_gemini:
                stats["unsigned_tc_converted"] += 1
                out.append(
                    {
                        "role": "assistant",
                        "content": _summarize_tool_exchange_as_text(msg, matched_tools),
                    }
                )
                i = j
                continue

            new_msg = {
                k: v
                for k, v in msg.items()
                if k not in ("reasoning_content", "reasoning")
            }
            new_msg["tool_calls"] = new_tcs
            # Omit empty string content on assistant tool_calls messages to avoid provider 400s.
            if isinstance(new_msg.get("content"), str) and not new_msg["content"].strip():
                new_msg.pop("content", None)
            out.append(new_msg)
            out.extend(matched_tools)
            i = j
            continue

        # Drop empty non-tool user/assistant messages that providers reject.
        content = msg.get("content")
        if role in ("user", "assistant") and (
            content is None or (isinstance(content, str) and not content.strip())
        ):
            stats["empty_msg_dropped"] += 1
            i += 1
            continue

        if role == "assistant" and ("reasoning_content" in msg or "reasoning" in msg):
            out.append(
                {
                    k: v
                    for k, v in msg.items()
                    if k not in ("reasoning_content", "reasoning")
                }
            )
        else:
            out.append(msg)
        i += 1

    stats["output_msg_count"] = len(out)
    stats["roles"] = [str(m.get("role")) for m in out]
    return out, stats


def prepare_messages_for_provider(
    messages: list[dict[str, Any]],
    *,
    provider: str,
    thought_signatures: dict[str, str],
) -> list[dict[str, Any]]:
    """Return a sanitized message list tailored to ``provider``."""
    sanitized, _ = sanitize_messages_for_provider(
        messages,
        provider=provider,
        thought_signatures=thought_signatures,
    )
    return sanitized


@dataclass
class _ProviderClientEntry:
    http_client: httpx.AsyncClient
    client: AsyncOpenAI


class ResilientLLMService(LLMService[OpenAILLMAdapter]):
    """Pipecat ``LLMService`` with ordered multi-provider failover and cooldowns."""

    Settings = LLMSettings
    adapter_class = OpenAILLMAdapter

    def __init__(
        self,
        *,
        targets: list[LLMTarget],
        session_id: str,
        session_metrics: Any,
        health_registry: ProviderHealthRegistry | None = None,
        request_timeout_seconds: float = 10.0,
        first_content_timeout_seconds: float = 2.2,
        total_first_content_budget_seconds: float = 3.8,
        failover_strategy: Literal["sequential", "budgeted_chain", "health_aware"] = "budgeted_chain",
        max_failover_duration_seconds: float = 12.0,
        turn_budget_seconds: float = 12.0,
        cooldown_default_seconds: float = 60.0,
        cooldown_max_seconds: float = 300.0,
        max_completion_tokens: int = 160,
        temperature: float = 0.4,
        client_factory: Callable[[LLMTarget], Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if not targets:
            raise ValueError("ResilientLLMService requires at least one LLMTarget.")
        super().__init__(
            settings=LLMSettings(
                model=targets[0].model,
                system_instruction=None,
                temperature=temperature,
                max_tokens=max_completion_tokens,
                top_p=None,
                top_k=None,
                frequency_penalty=None,
                presence_penalty=None,
                seed=None,
                filter_incomplete_user_turns=None,
                user_turn_completion_config=None,
                use_provider_thinking_default=False,
                extensions=[],
                extra={},
            ),
            **kwargs,
        )
        self._targets = list(targets)
        self._session_id = session_id
        self._session_metrics = session_metrics
        self._health = health_registry or DEFAULT_HEALTH_REGISTRY
        self._request_timeout_seconds = request_timeout_seconds
        self._first_content_timeout_seconds = first_content_timeout_seconds
        self._total_first_content_budget_seconds = total_first_content_budget_seconds
        self._failover_strategy = failover_strategy
        self._max_failover_duration_seconds = max_failover_duration_seconds
        self._turn_budget_seconds = turn_budget_seconds
        self._cooldown_default_seconds = cooldown_default_seconds
        self._cooldown_max_seconds = cooldown_max_seconds
        self._max_completion_tokens = max_completion_tokens
        self._temperature = temperature
        self._client_factory = client_factory

        # Lazily created per-provider clients; reused across turns in the session.
        self._clients: dict[str, _ProviderClientEntry] = {}
        self._raw_clients: dict[str, Any] = {}
        # Gemini thought signatures keyed by tool_call_id (bounded by session lifetime).
        self._thought_signatures: dict[str, str] = {}
        self._thought_signature_models: dict[str, str] = {}
        self._last_fallback_speech_at: float | None = None
        self._active_provider: str = targets[0].provider
        self._active_model: str = targets[0].model
        # Per-turn cumulative LLM waiting deadlines (bounded dict).
        self._turn_deadlines: dict[int, float] = {}
        # Tracks generations where the LLM already emitted spoken text alongside tool_calls
        # so the delayed tool acknowledgement never speaks a duplicate message.
        self._inline_ack_generations: set[int] = set()
        self._last_turn_id: int | None = None
        self._last_gen_id: int | None = None

    def has_inline_tool_ack(self, generation_id: int | None) -> bool:
        """Return True if this generation already emitted spoken text before calling a tool."""
        return generation_id is not None and generation_id in self._inline_ack_generations

    def _get_turn_deadline(self, turn_id: int | None, now: float) -> float:
        """Return the shared cumulative deadline for ``turn_id`` across tool passes."""
        base_deadline = now + self._max_failover_duration_seconds
        if turn_id is None or turn_id < 1:
            return base_deadline
        if turn_id not in self._turn_deadlines:
            if len(self._turn_deadlines) > 64:
                oldest = min(self._turn_deadlines)
                self._turn_deadlines.pop(oldest, None)
            self._turn_deadlines[turn_id] = now + self._turn_budget_seconds
        return min(base_deadline, self._turn_deadlines[turn_id])

    @property
    def active_provider(self) -> str:
        return self._active_provider

    @property
    def active_model(self) -> str:
        return self._active_model

    def _get_client(self, target: LLMTarget) -> Any:
        if self._client_factory is not None:
            if target.provider not in self._raw_clients:
                self._raw_clients[target.provider] = self._client_factory(target)
            return self._raw_clients[target.provider]

        entry = self._clients.get(target.provider)
        if entry is not None:
            return entry.client

        http_client = httpx.AsyncClient(
            limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
            timeout=httpx.Timeout(
                connect=5.0,
                read=self._request_timeout_seconds,
                write=5.0,
                pool=5.0,
            ),
        )
        client = AsyncOpenAI(
            api_key=target.raw_api_key,
            base_url=target.base_url,
            max_retries=0,
            http_client=http_client,
        )
        self._clients[target.provider] = _ProviderClientEntry(
            http_client=http_client,
            client=client,
        )
        return client

    async def close(self) -> None:
        """Close all lazily created provider clients and clear thought signatures."""
        self._thought_signatures.clear()
        self._thought_signature_models.clear()
        self._turn_deadlines.clear()
        self._inline_ack_generations.clear()
        entries = list(self._clients.values())
        self._clients.clear()
        for entry in entries:
            try:
                await entry.client.close()
            except Exception:
                pass
            try:
                await entry.http_client.aclose()
            except Exception:
                pass
        raw = list(self._raw_clients.values())
        self._raw_clients.clear()
        for client in raw:
            close_fn = getattr(client, "close", None)
            if callable(close_fn):
                try:
                    res = close_fn()
                    if asyncio.iscoroutine(res):
                        await res
                except Exception:
                    pass

    async def cleanup(self) -> None:
        await self.close()
        await super().cleanup()

    def _is_generation_cancelled(self, gen_id: int | None) -> bool:
        if gen_id is None or self._session_metrics is None:
            return False
        checker = getattr(self._session_metrics, "is_generation_terminal_or_stale", None)
        if callable(checker):
            return bool(checker(gen_id))
        return False

    def _build_params(
        self,
        target: LLMTarget,
        invocation_params: dict[str, Any],
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": target.model,
            "stream": True,
            "max_completion_tokens": self._max_completion_tokens,
            "temperature": self._temperature,
        }
        messages = invocation_params.get("messages")
        if isinstance(messages, list):
            sanitized_msgs, diag = sanitize_messages_for_provider(
                messages,
                provider=target.provider,
                thought_signatures=self._thought_signatures,
                target_model=target.model,
                thought_signature_models=self._thought_signature_models,
            )
            params["messages"] = sanitized_msgs
            if (
                diag["unsigned_tc_converted"]
                or diag["incomplete_tc_converted"]
                or diag["orphan_tool_dropped"]
                or diag["empty_msg_dropped"]
            ):
                logger.info(
                    "llm_history_sanitized",
                    extra={
                        "session_id": self._session_id,
                        **diag,
                    },
                )
        if invocation_params.get("tools"):
            params["tools"] = invocation_params["tools"]
        if invocation_params.get("tool_choice") is not None:
            params["tool_choice"] = invocation_params["tool_choice"]
        if target.reasoning_effort and target.provider != "cloudflare":
            params["reasoning_effort"] = target.reasoning_effort
        return params

    async def _emit_provider_status(
        self,
        *,
        status: str,
        provider: str,
        model: str,
        fallback_active: bool,
        reason: str | None = None,
        turn_id: int | None = None,
        generation_id: int | None = None,
    ) -> None:
        await self.push_frame(
            OutputTransportMessageUrgentFrame(
                message=make_control_event(
                    "provider_status",
                    session_id=self._session_id,
                    turn_id=turn_id,
                    generation_id=generation_id,
                    provider=provider,
                    model=model,
                    status=status,
                    fallback_active=fallback_active,
                    reason=reason,
                )
            )
        )

    async def _emit_deterministic_failure(
        self,
        *,
        turn_id: int | None,
        generation_id: int | None,
        reason: str,
        error_code: str,
    ) -> None:
        was_cancelled = self._is_generation_cancelled(generation_id)
        if self._session_metrics is not None and generation_id is not None:
            fail_fn = getattr(self._session_metrics, "mark_generation_failed", None)
            if callable(fail_fn):
                fail_fn(
                    generation_id,
                    error_code=error_code,
                    failure_status=reason,
                )

        # Sanitized recoverable error / status event for Playground UI.
        await self.push_frame(
            OutputTransportMessageUrgentFrame(
                message=make_control_event(
                    "provider_status",
                    session_id=self._session_id,
                    turn_id=turn_id,
                    generation_id=generation_id,
                    provider="none",
                    model="none",
                    status="unavailable",
                    fallback_active=True,
                    reason=error_code,
                    recoverable=True,
                )
            )
        )

        # Speak one deterministic apology via TTS without calling an LLM (deduplicated).
        # Allocate a dedicated announcement generation so the failed LLM generation stays
        # ``failed`` while Deepgram TTS audio has valid ownership and a pending FIFO slot.
        now = time.monotonic()
        should_speak = (
            self._last_fallback_speech_at is None
            or (now - self._last_fallback_speech_at) >= FALLBACK_SPEECH_DEDUP_SECONDS
        )
        if should_speak and not was_cancelled:
            self._last_fallback_speech_at = now
            ann_gen_id = generation_id
            ann_turn_id = turn_id
            if self._session_metrics is not None:
                ann_fn = getattr(self._session_metrics, "start_error_announcement_generation", None)
                if callable(ann_fn):
                    ann_rec = ann_fn(turn_id=turn_id, source_generation_id=generation_id)
                    ann_gen_id = ann_rec.generation_id
                    ann_turn_id = ann_rec.turn_id
            speak_frame = TTSSpeakFrame(
                text=DETERMINISTIC_UNAVAILABLE_MESSAGE,
                append_to_context=False,
            )
            if isinstance(speak_frame.metadata, dict):
                speak_frame.metadata["turn_id"] = ann_turn_id
                speak_frame.metadata["generation_id"] = ann_gen_id
                speak_frame.metadata["deterministic_fallback"] = True
                speak_frame.metadata["is_error_announcement"] = True
            await self.push_frame(
                OutputTransportMessageUrgentFrame(
                    message=make_control_event(
                        "transcript",
                        session_id=self._session_id,
                        turn_id=ann_turn_id,
                        generation_id=ann_gen_id,
                        role="assistant",
                        text=DETERMINISTIC_UNAVAILABLE_MESSAGE,
                        is_final=True,
                        error_announcement=True,
                    )
                )
            )
            await self.push_frame(speak_frame)

    def _record_meta(self, gen_id: int | None, **kwargs: Any) -> None:
        if gen_id is None or self._session_metrics is None:
            return
        fn = getattr(self._session_metrics, "record_llm_attempt_metadata", None)
        if callable(fn):
            fn(gen_id, **kwargs)

    def _ordered_targets(self) -> list[LLMTarget]:
        if self._failover_strategy != "health_aware" or len(self._targets) <= 1:
            return list(self._targets)
        # Keep primary first when healthy & reasonably fast; otherwise promote
        # the fastest healthy target without making parallel quota-wasting calls.
        primary = self._targets[0]
        p_lat = self._health.recent_latency_ms(primary.provider, primary.model)
        if not self._health.is_cooling_down(primary.provider, primary.model) and (
            p_lat is None or p_lat < self._first_content_timeout_seconds * 850.0
        ):
            return list(self._targets)

        def _sort_key(item: tuple[int, LLMTarget]) -> tuple[int, float, int]:
            idx, tgt = item
            cooling = 1 if self._health.is_cooling_down(tgt.provider, tgt.model) else 0
            lat = self._health.recent_latency_ms(tgt.provider, tgt.model)
            return (cooling, lat if lat is not None else 1500.0, idx)

        return [tgt for _, tgt in sorted(enumerate(self._targets), key=_sort_key)]

    async def _run_with_failover(
        self,
        context: LLMContext,
        *,
        turn_id: int | None,
        gen_id: int | None,
    ) -> None:
        ordered_targets = self._ordered_targets()
        primary = self._targets[0]
        failover_start = time.monotonic()
        deadline = self._get_turn_deadline(turn_id, failover_start)
        first_content_budget_deadline = (
            min(deadline, failover_start + self._total_first_content_budget_seconds)
            if self._failover_strategy in ("budgeted_chain", "health_aware")
            else deadline
        )
        attempt_count = 0
        fallback_count = 0
        last_error_code = "all_providers_unavailable"
        terminal_reason = "all_providers_unavailable"
        last_fallback_reason: str | None = None
        fallback_delay_ms = 0.0
        emitted_any_text = False
        first_token_seen = False

        self._record_meta(
            gen_id,
            requested_provider=primary.provider,
            requested_model=primary.model,
        )

        adapter = self.get_llm_adapter()
        invocation_params = await adapter.get_llm_invocation_params(
            context,
            system_instruction=None,
            convert_developer_to_user=False,
        )

        @asynccontextmanager
        async def _closing(stream: Any):
            chunk_iter = stream.__aiter__()
            try:
                yield chunk_iter
            finally:
                if hasattr(chunk_iter, "aclose"):
                    await chunk_iter.aclose()
                if hasattr(stream, "close"):
                    await stream.close()
                elif hasattr(stream, "aclose"):
                    await stream.aclose()

        for idx, target in enumerate(ordered_targets):
            if self._is_generation_cancelled(gen_id):
                return

            now = time.monotonic()
            remaining_budget = deadline - now
            if remaining_budget <= 0.25:
                last_error_code = "failover_budget_exhausted"
                last_fallback_reason = "failover_budget_exhausted"
                terminal_reason = "failover_budget_exhausted"
                break

            remaining_fc_budget = first_content_budget_deadline - now
            if idx > 0 and self._failover_strategy in ("budgeted_chain", "health_aware") and remaining_fc_budget <= 0.25:
                last_error_code = "first_content_budget_exhausted"
                last_fallback_reason = "first_content_budget_exhausted"
                terminal_reason = "first_content_budget_exhausted"
                break

            allowed, skip_reason = self._health.try_acquire(target.provider, target.model)
            if not allowed:
                last_error_code = skip_reason or "cooldown"
                last_fallback_reason = skip_reason or "cooldown"
                fallback_count += 1
                logger.info(
                    "llm_target_skipped_cooldown",
                    extra={
                        "session_id": self._session_id,
                        "turn_id": turn_id,
                        "generation_id": gen_id,
                        "provider": target.provider,
                        "model": target.model,
                        "reason": last_fallback_reason,
                    },
                )
                continue

            attempt_count += 1
            attempt_start = time.monotonic()
            if idx > 0 and attempt_count == 1:
                fallback_count = idx
            elif attempt_count > 1:
                fallback_count = idx

            attempt_timeout = min(self._request_timeout_seconds, remaining_budget)
            if self._failover_strategy in ("budgeted_chain", "health_aware"):
                first_content_timeout = min(
                    self._first_content_timeout_seconds,
                    attempt_timeout,
                    max(0.4, remaining_fc_budget),
                )
            else:
                first_content_timeout = min(self._first_content_timeout_seconds, attempt_timeout)
            first_content_deadline = attempt_start + first_content_timeout
            params = self._build_params(target, invocation_params)
            client = self._get_client(target)

            # Accumulators for streaming function calls (per attempt).
            functions_list: list[str] = []
            arguments_list: list[str] = []
            tool_id_list: list[str] = []
            func_idx = -1
            cur_name = ""
            cur_args = ""
            cur_id = ""
            saw_tool_calls = False
            attempt_emitted_text = False
            saw_meaningful_progress = False
            headers_ms: float | None = None
            pending_thought_sigs: dict[str, str] = {}

            try:
                stream = await asyncio.wait_for(
                    client.chat.completions.create(**params),
                    timeout=first_content_timeout,
                )
                headers_ms = round((time.monotonic() - attempt_start) * 1000.0, 2)
                self._record_meta(
                    gen_id,
                    provider_headers_ms=headers_ms,
                    first_token_timeout_ms=round(first_content_timeout * 1000.0, 2),
                )
                async with _closing(stream) as chunk_iter:
                    while True:
                        try:
                            if saw_meaningful_progress:
                                chunk = await chunk_iter.__anext__()
                            else:
                                rem = first_content_deadline - time.monotonic()
                                if rem <= 0:
                                    raise TimeoutError("first_content_timeout")
                                chunk = await asyncio.wait_for(
                                    chunk_iter.__anext__(),
                                    timeout=rem,
                                )
                        except StopAsyncIteration:
                            break
                        if self._is_generation_cancelled(gen_id):
                            self._health.release_probe(target.provider, target.model)
                            return

                        choices = getattr(chunk, "choices", None)
                        if not choices:
                            continue
                        delta = getattr(choices[0], "delta", None)
                        if delta is None:
                            continue

                        tool_calls = getattr(delta, "tool_calls", None)
                        if tool_calls:
                            saw_tool_calls = True
                            tc = tool_calls[0]
                            tc_index = getattr(tc, "index", 0)
                            if tc_index != func_idx:
                                if func_idx >= 0 and cur_name:
                                    functions_list.append(cur_name)
                                    arguments_list.append(cur_args or "{}")
                                    tool_id_list.append(cur_id)
                                func_idx = tc_index
                                cur_name = ""
                                cur_args = ""
                                cur_id = ""
                            tc_id = getattr(tc, "id", None)
                            if tc_id:
                                cur_id = tc_id
                            fn_obj = getattr(tc, "function", None)
                            if fn_obj is not None:
                                if getattr(fn_obj, "name", None):
                                    cur_name += fn_obj.name
                                    saw_meaningful_progress = True
                                if getattr(fn_obj, "arguments", None):
                                    cur_args += fn_obj.arguments
                                    if cur_args.strip():
                                        saw_meaningful_progress = True
                            sig = _extract_thought_signature(tc)
                            if sig and cur_id:
                                pending_thought_sigs[cur_id] = sig
                            continue

                        content = getattr(delta, "content", None)
                        if content:
                            cleaned = strip_thinking_tags(content)
                            if not cleaned:
                                continue
                            saw_meaningful_progress = True
                            if not first_token_seen:
                                first_token_seen = True
                                effective_ttft_ms = round((time.monotonic() - attempt_start) * 1000.0, 2)
                                total_ttft_ms = round((time.monotonic() - failover_start) * 1000.0, 2)
                                self._record_meta(
                                    gen_id,
                                    effective_provider=target.provider,
                                    effective_model=target.model,
                                    attempt_count=attempt_count,
                                    fallback_count=fallback_count,
                                    fallback_reason=last_fallback_reason,
                                    provider_attempt_duration_ms=effective_ttft_ms,
                                    fallback_delay_ms=round(fallback_delay_ms, 2),
                                    effective_llm_ttft_ms=effective_ttft_ms,
                                    total_llm_ttft_ms=total_ttft_ms,
                                    provider_headers_ms=headers_ms,
                                    first_token_timeout_ms=round(first_content_timeout * 1000.0, 2),
                                    time_to_first_speakable_text_ms=total_ttft_ms,
                                    orchestration_total_ms=total_ttft_ms,
                                )
                            if not attempt_emitted_text:
                                attempt_emitted_text = True
                                emitted_any_text = True
                                self._active_provider = target.provider
                                self._active_model = target.model
                                await self._emit_provider_status(
                                    status="fallback" if idx > 0 else "active",
                                    provider=target.provider,
                                    model=target.model,
                                    fallback_active=idx > 0,
                                    reason=last_fallback_reason if idx > 0 else None,
                                    turn_id=turn_id,
                                    generation_id=gen_id,
                                )
                            text_frame = LLMTextFrame(cleaned)
                            if isinstance(text_frame.metadata, dict):
                                text_frame.metadata["turn_id"] = turn_id
                                text_frame.metadata["generation_id"] = gen_id
                            await self.push_frame(text_frame)

                # Stream succeeded completely.
                if not attempt_emitted_text and not saw_tool_calls:
                    attempt_ms = round((time.monotonic() - attempt_start) * 1000.0, 2)
                    self._health.record_failure(
                        target.provider,
                        target.model,
                        scope="model",
                        reason="empty_llm_response",
                        cooldown_seconds=min(10.0, self._cooldown_max_seconds),
                    )
                    last_error_code = "empty_llm_response"
                    last_fallback_reason = "empty_llm_response"
                    fallback_delay_ms += attempt_ms
                    self._record_meta(
                        gen_id,
                        attempt_count=attempt_count,
                        fallback_count=fallback_count,
                        fallback_reason="empty_llm_response",
                        provider_error_code="empty_llm_response",
                        provider_attempt_duration_ms=attempt_ms,
                        fallback_delay_ms=round(fallback_delay_ms, 2),
                    )
                    logger.warning(
                        "llm_provider_empty_response",
                        extra={
                            "session_id": self._session_id,
                            "turn_id": turn_id,
                            "generation_id": gen_id,
                            "provider": target.provider,
                            "model": target.model,
                            "attempt_duration_ms": attempt_ms,
                        },
                    )
                    continue

                attempt_ms = round((time.monotonic() - attempt_start) * 1000.0, 2)
                self._health.record_success(target.provider, target.model, ttft_ms=attempt_ms)
                self._active_provider = target.provider
                self._active_model = target.model
                self._record_meta(
                    gen_id,
                    effective_provider=target.provider,
                    effective_model=target.model,
                    attempt_count=attempt_count,
                    fallback_count=fallback_count,
                    fallback_reason=last_fallback_reason,
                    provider_attempt_duration_ms=attempt_ms,
                    fallback_delay_ms=round(fallback_delay_ms, 2),
                )

                if target.provider == "gemini" and pending_thought_sigs:
                    self._thought_signatures.update(pending_thought_sigs)
                    for tc_id in pending_thought_sigs:
                        self._thought_signature_models[tc_id] = target.model

                if saw_tool_calls and cur_name:
                    if attempt_emitted_text and gen_id is not None:
                        self._inline_ack_generations.add(gen_id)
                        if len(self._inline_ack_generations) > 64:
                            self._inline_ack_generations.clear()
                    functions_list.append(cur_name)
                    arguments_list.append(cur_args or "{}")
                    tool_id_list.append(cur_id)
                    if not first_token_seen:
                        total_ttft_ms = round((time.monotonic() - failover_start) * 1000.0, 2)
                        self._record_meta(
                            gen_id,
                            effective_provider=target.provider,
                            effective_model=target.model,
                            attempt_count=attempt_count,
                            fallback_count=fallback_count,
                            fallback_reason=last_fallback_reason,
                            provider_attempt_duration_ms=attempt_ms,
                            fallback_delay_ms=round(fallback_delay_ms, 2),
                            effective_llm_ttft_ms=attempt_ms,
                            total_llm_ttft_ms=total_ttft_ms,
                        )
                    await self._emit_provider_status(
                        status="fallback" if idx > 0 else "active",
                        provider=target.provider,
                        model=target.model,
                        fallback_active=idx > 0,
                        reason=last_fallback_reason if idx > 0 else None,
                        turn_id=turn_id,
                        generation_id=gen_id,
                    )
                    function_calls: list[FunctionCallFromLLM] = []
                    for fn_name, raw_args, tc_id in zip(functions_list, arguments_list, tool_id_list):
                        try:
                            parsed_args = json.loads(raw_args)
                        except json.JSONDecodeError:
                            logger.warning(
                                "llm_tool_args_parse_failed",
                                extra={
                                    "session_id": self._session_id,
                                    "turn_id": turn_id,
                                    "generation_id": gen_id,
                                    "provider": target.provider,
                                },
                            )
                            continue
                        function_calls.append(
                            FunctionCallFromLLM(
                                context=context,
                                tool_call_id=tc_id or f"call_{uuid.uuid4().hex[:12]}",
                                function_name=fn_name,
                                arguments=parsed_args,
                            )
                        )
                    if function_calls and not self._is_generation_cancelled(gen_id):
                        await self.run_function_calls(function_calls)
                return

            except asyncio.CancelledError:
                self._health.release_probe(target.provider, target.model)
                raise

            except Exception as exc:
                attempt_ms = round((time.monotonic() - attempt_start) * 1000.0, 2)
                classified = classify_llm_error(
                    exc,
                    default_cooldown_seconds=self._cooldown_default_seconds,
                    max_cooldown_seconds=self._cooldown_max_seconds,
                )
                is_first_token_timeout = (
                    not saw_meaningful_progress
                    and not attempt_emitted_text
                    and not saw_tool_calls
                    and (
                        classified.code == "provider_timeout"
                        or isinstance(exc, (TimeoutError, asyncio.TimeoutError))
                    )
                )
                err_code = "first_token_timeout" if is_first_token_timeout else classified.code
                self._health.record_failure(
                    target.provider,
                    target.model,
                    scope=classified.scope,
                    reason=err_code,
                    cooldown_seconds=classified.cooldown_seconds,
                )
                last_error_code = err_code
                last_fallback_reason = err_code
                fallback_delay_ms += attempt_ms

                req_structure = describe_messages_structure(
                    params.get("messages") if isinstance(params.get("messages"), list) else [],
                    has_tools=bool(params.get("tools")),
                    has_tool_choice=params.get("tool_choice") is not None,
                )
                logger.warning(
                    "llm_provider_attempt_failed",
                    extra={
                        "session_id": self._session_id,
                        "turn_id": turn_id,
                        "generation_id": gen_id,
                        "provider": target.provider,
                        "model": target.model,
                        "error_code": err_code,
                        "status_code": classified.status_code,
                        "attempt_duration_ms": attempt_ms,
                        "provider_headers_ms": headers_ms,
                        "first_token_timed_out": is_first_token_timeout,
                        "emitted_any_text": attempt_emitted_text,
                        "exception_type": type(exc).__name__,
                        "request_structure": req_structure,
                    },
                )

                self._record_meta(
                    gen_id,
                    attempt_count=attempt_count,
                    fallback_count=fallback_count,
                    fallback_reason=err_code,
                    provider_error_code=err_code,
                    provider_attempt_duration_ms=attempt_ms,
                    provider_headers_ms=headers_ms,
                    first_token_timeout_ms=round(first_content_timeout * 1000.0, 2),
                    first_token_timed_out=is_first_token_timeout,
                    fallback_delay_ms=round(fallback_delay_ms, 2),
                    orchestration_total_ms=round((time.monotonic() - failover_start) * 1000.0, 2),
                )

                # NEVER restart a response after user-visible text or tool-call progress!
                if emitted_any_text or attempt_emitted_text or saw_tool_calls:
                    if self._session_metrics is not None and gen_id is not None:
                        fail_fn = getattr(self._session_metrics, "mark_generation_failed", None)
                        if callable(fail_fn):
                            fail_fn(
                                gen_id,
                                error_code=err_code,
                                failure_status="partial_stream_failure",
                            )
                    return

                if not classified.retryable_failover:
                    terminal_reason = classified.code
                    break

                # Continue loop to next configured fallback target.
                continue

        # All eligible providers failed (or non-retryable error stopped failover).
        if not self._is_generation_cancelled(gen_id):
            await self._emit_deterministic_failure(
                turn_id=turn_id,
                generation_id=gen_id,
                reason=terminal_reason,
                error_code=last_error_code,
            )

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if not isinstance(frame, LLMContextFrame):
            await self.push_frame(frame, direction)
            return

        meta = frame.metadata if isinstance(frame.metadata, dict) else {}
        turn_id = meta.get("turn_id") if isinstance(meta.get("turn_id"), int) else None
        gen_id = meta.get("generation_id") if isinstance(meta.get("generation_id"), int) else None
        is_tool_continuation = turn_id is None and gen_id is None
        # Tool continuation frames emitted by Pipecat's run_function_calls do not carry
        # turn_id/generation_id metadata; recover turn attribution and allocate a fresh
        # tool-response generation when the prior generation already completed or spoke
        # an inline acknowledgement so the continuation is never silently dropped.
        if (turn_id is None or gen_id is None) and self._session_metrics is not None:
            cur = getattr(self._session_metrics, "current_turn", None)
            if cur is not None:
                if turn_id is None:
                    turn_id = cur.turn_id
                if gen_id is None:
                    gen_id = cur.generation_id
        if turn_id is None:
            turn_id = self._last_turn_id
        if gen_id is None:
            gen_id = self._last_gen_id
        if is_tool_continuation and self._session_metrics is not None:
            prior_completed_or_acked = (
                gen_id is None
                or self._is_generation_cancelled(gen_id)
                or self.has_inline_tool_ack(gen_id)
            )
            if prior_completed_or_acked:
                start_resp = getattr(self._session_metrics, "start_tool_response_generation", None)
                if callable(start_resp):
                    resp_rec = start_resp(
                        turn_id=turn_id,
                        source_generation_id=gen_id,
                        strategy="llm_continuation",
                    )
                    gen_id = resp_rec.generation_id
                    turn_id = resp_rec.turn_id
            log_fn = getattr(self._session_metrics, "log_event", None)
            if callable(log_fn):
                log_fn(
                    "tool_continuation_started",
                    turn_id=turn_id,
                    generation_id=gen_id,
                )
        if turn_id is not None:
            self._last_turn_id = turn_id
        if gen_id is not None:
            self._last_gen_id = gen_id

        start_frame = LLMFullResponseStartFrame()
        end_frame = LLMFullResponseEndFrame()
        if isinstance(start_frame.metadata, dict):
            start_frame.metadata["turn_id"] = turn_id
            start_frame.metadata["generation_id"] = gen_id
        if isinstance(end_frame.metadata, dict):
            end_frame.metadata["turn_id"] = turn_id
            end_frame.metadata["generation_id"] = gen_id

        await self.push_frame(start_frame)
        try:
            await self._run_with_failover(
                frame.context,
                turn_id=turn_id,
                gen_id=gen_id,
            )
        finally:
            await self.push_frame(end_frame)
