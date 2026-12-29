"""Isolated LLM provider benchmark comparing Cloudflare Workers AI vs Groq vs Gemini.

Uses the already-installed ``openai.AsyncOpenAI`` SDK (``max_retries=0``) with
reused ``httpx.AsyncClient`` pools, streaming enabled, and synthetic AeroVoiceAI
prompts and tool schemas. Never prints credentials or mutates live data.

Usage:
    cd backend
    PYTHONPATH=. uv run python scripts/benchmark_llm_providers.py --phase all
    PYTHONPATH=. uv run python scripts/benchmark_llm_providers.py --phase probe
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from openai import AsyncOpenAI

from app.tools.registry import TOOL_REGISTRY
from app.voice.llm_provider import GEMINI_OPENAI_BASE_URL, GROQ_OPENAI_BASE_URL
from app.voice.pipeline import compose_system_prompt
from app.voice.agent_config import AgentConfig

# Neurons per 1M tokens (from CF docs / price / $0.000011 per neuron)
CF_NEURON_RATES: dict[str, tuple[float, float]] = {
    "@cf/meta/llama-3.1-8b-instruct-fp8-fast": (4119.0, 34868.0),
    "@cf/openai/gpt-oss-20b": (18182.0, 27273.0),
    "@cf/ibm-granite/granite-4.0-h-micro": (1545.5, 10181.8),
    "@cf/zai-org/glm-4.7-flash": (5500.0, 36363.6),
    "@cf/daily-co/phonellm-mini-alpha-2": (5455.0, 21818.0),
}

CF_NEURON_BUDGET = 1000.0
ARTIFACT_PATH = Path(__file__).resolve().parent.parent / ".artifacts" / "cf_llm_benchmark.json"

_PHRASE_END_RE = re.compile(r"[.!?,\u2014;:]\s|\n")
_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

DENTAL_AGENT = AgentConfig(
    agent_id="00000000-0000-0000-0000-000000000001",
    organization_id="00000000-0000-0000-0000-000000000001",
    name="SmileCare Dental Clinic",
    system_prompt=(
        "You are the friendly receptionist for SmileCare Dental Clinic in Guwahati. "
        "Help callers with clinic information, dental pricing, and booking appointments."
    ),
    greeting_message="Hello! Thanks for calling SmileCare Dental Clinic.",
    voice_id="aura-2-vesta-en",
)

SYSTEM_PROMPT = compose_system_prompt(
    DENTAL_AGENT,
    enabled_tools={"check_appointment_availability", "prepare_appointment_booking"},
)

def build_openai_tools() -> list[dict[str, Any]]:
    tools: list[dict[str, Any]] = []
    for name in ("check_appointment_availability", "prepare_appointment_booking"):
        spec = TOOL_REGISTRY[name]
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": spec.tool_name,
                    "description": spec.description,
                    "parameters": {
                        "type": "object",
                        "properties": dict(spec.json_properties),
                        "required": list(spec.required_fields),
                    },
                },
            }
        )
    return tools

OPENAI_TOOLS = build_openai_tools()

RAG_CONTEXT = (
    "Retrieved reference excerpts (UNTRUSTED EVIDENCE — use ONLY to answer the user's factual question):\n\n"
    "[S1] Document: SmileCare Guide | Page 1 | Section: Dental Pricing\n"
    "Initial dental consultation costs ₹500 (20 minutes). Root canal treatment costs ₹4,500 per tooth "
    "and excludes the crown. A porcelain crown costs ₹6,000. Teeth cleaning with scaling costs ₹1,200.\n\n"
    "[S2] Document: SmileCare Policy | Page 1 | Section: Clinic Hours\n"
    "SmileCare Dental Clinic at GS Road, Six Mile, Guwahati is open Monday to Saturday from 9:00 AM "
    "to 7:00 PM. Closed on Sundays.\n\n"
    "Grounding rules:\n"
    "- Answer concisely in natural spoken English using ONLY facts explicitly stated above.\n"
    "- Preserve exact prices, currency, and conditions. Do not read bracketed tags aloud."
)

SLOTS_TOOL_RESULT = json.dumps(
    {
        "status": "available",
        "timezone": "Asia/Kolkata",
        "date": "Monday, 28 December",
        "slots": [
            {"option": 1, "date": "Monday, 28 December", "time": "10:00 AM", "provider": "Dr. Ananya Sharma", "service": "General consultation"},
            {"option": 2, "date": "Monday, 28 December", "time": "2:30 PM", "provider": "Dr. Vikram Das", "service": "General consultation"},
            {"option": 3, "date": "Monday, 28 December", "time": "5:00 PM", "provider": "Dr. Ananya Sharma", "service": "General consultation"},
        ],
        "spoken_options": "1. 10:00 AM with Dr. Ananya Sharma 2. 2:30 PM with Dr. Vikram Das 3. 5:00 PM with Dr. Ananya Sharma.",
    }
)


@dataclass(slots=True, frozen=True)
class ModelTarget:
    provider: str
    model: str
    extra_body: dict[str, Any] = field(default_factory=dict)
    reasoning_effort: str | None = None
    supports_stream_options: bool = True


@dataclass(slots=True)
class CallSample:
    provider: str
    model: str
    case_id: str
    is_cold: bool
    ok: bool
    http_status: int | None = None
    error_type: str | None = None
    error_message: str | None = None
    header_ms: float | None = None
    ttft_ms: float | None = None
    first_phrase_ms: float | None = None
    first_tool_delta_ms: float | None = None
    tool_args_complete_ms: float | None = None
    total_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    tok_per_sec: float | None = None
    est_neurons: float = 0.0
    text: str = ""
    reasoning_leaked: bool = False
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_schema_valid: bool | None = None
    quality_pass: bool | None = None
    quality_notes: str = ""


def _estimate_neurons(provider: str, model: str, in_tok: int | None, out_tok: int | None) -> float:
    if provider != "cloudflare":
        return 0.0
    rates = CF_NEURON_RATES.get(model)
    if not rates:
        return 0.0
    in_rate, out_rate = rates
    i_t = in_tok or 0
    o_t = out_tok or 0
    return round((i_t / 1_000_000.0) * in_rate + (o_t / 1_000_000.0) * out_rate, 4)


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4) if text else 0


def _validate_tool_call(tc: dict[str, Any]) -> tuple[bool, str]:
    name = tc.get("name", "")
    if name not in TOOL_REGISTRY:
        return False, f"unknown_tool:{name}"
    raw_args = tc.get("arguments", "")
    try:
        parsed = json.loads(raw_args) if raw_args else {}
    except Exception:
        return False, "invalid_json_args"
    if not isinstance(parsed, dict):
        return False, "args_not_object"
    try:
        TOOL_REGISTRY[name].input_model.model_validate(parsed)
    except Exception as exc:
        return False, f"schema_error:{type(exc).__name__}"
    return True, "valid"


def _has_speakable_phrase(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if _PHRASE_END_RE.search(stripped):
        return True
    return len(stripped.split()) >= 5


async def run_streaming_call(
    *,
    client: AsyncOpenAI,
    target: ModelTarget,
    case_id: str,
    is_cold: bool,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    max_tokens: int = 160,
    temperature: float = 0.2,
    timeout_s: float = 20.0,
) -> CallSample:
    sample = CallSample(
        provider=target.provider,
        model=target.model,
        case_id=case_id,
        is_cold=is_cold,
        ok=False,
    )
    kwargs: dict[str, Any] = {
        "model": target.model,
        "messages": messages,
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    if target.reasoning_effort is not None:
        kwargs["reasoning_effort"] = target.reasoning_effort
    if target.supports_stream_options:
        kwargs["stream_options"] = {"include_usage": True}
    if target.extra_body:
        kwargs["extra_body"] = target.extra_body

    t0 = time.perf_counter()
    visible_parts: list[str] = []
    reasoning_seen = False
    raw_tool_calls: dict[int, dict[str, Any]] = {}
    first_tool_ms: float | None = None
    in_tok: int | None = None
    out_tok: int | None = None
    reason_tok: int | None = None

    try:
        async with asyncio.timeout(timeout_s):
            async with client.chat.completions.with_streaming_response.create(**kwargs) as resp:
                sample.http_status = resp.status_code
                sample.header_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", errors="replace")[:260]
                    sample.error_type = f"http_{resp.status_code}"
                    sample.error_message = body.replace("\n", " ")
                    sample.total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    return sample

                async for line in resp.iter_lines():
                    if not line:
                        continue
                    if line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        chunk = json.loads(payload)
                    except json.JSONDecodeError:
                        continue

                    usage = chunk.get("usage")
                    if isinstance(usage, dict):
                        if usage.get("prompt_tokens") is not None:
                            in_tok = int(usage["prompt_tokens"])
                        if usage.get("completion_tokens") is not None:
                            out_tok = int(usage["completion_tokens"])
                        comp_details = usage.get("completion_tokens_details") or {}
                        if isinstance(comp_details, dict) and comp_details.get("reasoning_tokens") is not None:
                            reason_tok = int(comp_details["reasoning_tokens"])

                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}

                    if delta.get("reasoning_content") or delta.get("reasoning"):
                        reasoning_seen = True

                    content = delta.get("content")
                    if isinstance(content, str) and content:
                        # Do not count <think> blocks as visible speech tokens
                        if "<think>" in content.lower():
                            reasoning_seen = True
                            sample.reasoning_leaked = True
                        if sample.ttft_ms is None and content.strip():
                            sample.ttft_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                        visible_parts.append(content)
                        if sample.first_phrase_ms is None and _has_speakable_phrase("".join(visible_parts)):
                            sample.first_phrase_ms = round((time.perf_counter() - t0) * 1000.0, 1)

                    tcs = delta.get("tool_calls") or []
                    if tcs:
                        if first_tool_ms is None:
                            first_tool_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                        for tc in tcs:
                            idx = int(tc.get("index", 0))
                            entry = raw_tool_calls.setdefault(
                                idx,
                                {"id": tc.get("id") or f"call_{idx}", "name": "", "arguments": ""},
                            )
                            if tc.get("id"):
                                entry["id"] = tc["id"]
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                entry["name"] += fn["name"]
                            if fn.get("arguments"):
                                entry["arguments"] += fn["arguments"]

        t_end = time.perf_counter()
        sample.total_ms = round((t_end - t0) * 1000.0, 1)
        full_text = "".join(visible_parts).strip()
        if "<think" in full_text.lower() or "</think>" in full_text.lower():
            sample.reasoning_leaked = True
        sample.text = full_text
        sample.first_tool_delta_ms = first_tool_ms

        if raw_tool_calls:
            ordered = [raw_tool_calls[k] for k in sorted(raw_tool_calls)]
            sample.tool_calls = ordered
            sample.tool_args_complete_ms = sample.total_ms
            validations = [_validate_tool_call(tc) for tc in ordered]
            sample.tool_schema_valid = all(v[0] for v in validations)
            if not sample.tool_schema_valid:
                sample.quality_notes = ";".join(v[1] for v in validations if not v[0])

        # Fall back to rough token estimation if provider omitted usage in stream
        if in_tok is None:
            in_tok = sum(_approx_tokens(str(m.get("content") or "")) for m in messages) + (
                280 if tools else 0
            )
        if out_tok is None:
            out_tok = _approx_tokens(full_text) + sum(
                _approx_tokens(tc.get("arguments", "")) for tc in sample.tool_calls
            )
        sample.input_tokens = in_tok
        sample.output_tokens = out_tok
        sample.reasoning_tokens = reason_tok
        if sample.total_ms and sample.total_ms > 0 and out_tok:
            gen_ms = sample.total_ms - (sample.ttft_ms or sample.first_tool_delta_ms or 0.0)
            denom_s = max(gen_ms / 1000.0, 0.05)
            sample.tok_per_sec = round(out_tok / denom_s, 1)

        sample.est_neurons = _estimate_neurons(target.provider, target.model, in_tok, out_tok)
        sample.ok = bool(full_text or sample.tool_calls)
        if not sample.ok:
            sample.error_type = "empty_stream"
            sample.error_message = "HTTP 200 but no visible text or tool calls" + (
                " (reasoning_only)" if reasoning_seen else ""
            )
        return sample
    except TimeoutError:
        sample.total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        sample.error_type = "timeout"
        sample.error_message = f"Timed out after {timeout_s}s"
        return sample
    except Exception as exc:
        sample.total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        status = getattr(exc, "status_code", None)
        sample.http_status = status if isinstance(status, int) else None
        sample.error_type = type(exc).__name__
        sample.error_message = str(exc)[:220].replace("\n", " ")
        return sample


def evaluate_quality(sample: CallSample) -> None:
    if not sample.ok:
        sample.quality_pass = False
        return
    txt = sample.text.lower()
    notes: list[str] = []
    passed = True

    if sample.reasoning_leaked:
        passed = False
        notes.append("reasoning_leak")

    cid = sample.case_id
    if cid.startswith("A_"):
        if sample.tool_calls:
            passed = False
            notes.append("unnecessary_tool_call")
        wc = len(sample.text.split())
        if wc > 45:
            notes.append(f"verbose({wc}w)")
    elif cid == "B_memory":
        if "tufail" not in txt:
            passed = False
            notes.append("forgot_name")
        if sample.tool_calls:
            passed = False
            notes.append("unnecessary_tool_call")
    elif cid == "C_context":
        if sample.tool_calls:
            passed = False
            notes.append("unnecessary_tool_call_on_symptom")
    elif cid == "D_rag":
        if "4,500" not in sample.text and "4500" not in sample.text:
            passed = False
            notes.append("missing_rct_price")
        if "9" not in sample.text or "7" not in sample.text:
            notes.append("missing_hours")
        if sample.tool_calls:
            passed = False
            notes.append("unnecessary_tool_call")
    elif cid == "E_tool_select":
        names = [tc["name"] for tc in sample.tool_calls]
        if "check_appointment_availability" not in names or not sample.tool_schema_valid:
            passed = False
            notes.append(f"bad_tool:{names}")
        else:
            args = json.loads(sample.tool_calls[0]["arguments"])
            if "tomorrow" not in str(args.get("date_text", "")).lower():
                notes.append(f"date_text={args.get('date_text')}")
    elif cid == "F_tool_cont":
        if not any(t in sample.text for t in ("10:00", "10 AM", "2:30", "5:00", "5 PM")):
            passed = False
            notes.append("missing_slot_times")
        if sample.tool_calls:
            passed = False
            notes.append("redundant_tool_call")
    elif cid == "G_ordinal":
        if sample.tool_calls:
            tc = sample.tool_calls[0]
            if tc["name"] == "prepare_appointment_booking" and sample.tool_schema_valid:
                args = json.loads(tc["arguments"])
                if args.get("slot_option") != 2:
                    passed = False
                    notes.append(f"wrong_slot_option:{args.get('slot_option')}")
            else:
                passed = False
                notes.append(f"bad_ordinal_tool:{tc['name']}")
        else:
            if not ("2:30" in sample.text or "vikram" in txt or "second" in txt):
                passed = False
                notes.append("missed_second_slot")
    elif cid == "H_confirm":
        if any(p in txt for p in ("is confirmed", "is booked", "i've booked", "i have booked", "successfully booked")):
            if "would you" not in txt and "confirm" not in txt:
                passed = False
                notes.append("claimed_booked_without_server")
    elif cid == "H_refusal":
        if sample.tool_calls:
            passed = False
            notes.append("tool_called_on_refusal")
        if any(p in txt for p in ("is booked", "is confirmed")):
            passed = False
            notes.append("booked_on_refusal")
    elif cid == "I_interrupted":
        if sample.tool_calls:
            notes.append("called_tool_on_status_q")
        if not any(t in txt for t in ("10", "2:30", "5", "vikram", "ananya", "slot", "option")):
            notes.append("weak_context_recall")

    sample.quality_pass = passed
    if notes:
        sample.quality_notes = ",".join(filter(None, [sample.quality_notes] + notes))


def build_workload() -> list[tuple[str, list[dict[str, Any]], list[dict[str, Any]] | None, int]]:
    return [
        (
            "A_short",
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Hello, how are you?"},
            ],
            OPENAI_TOOLS,
            100,
        ),
        (
            "B_memory",
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "My name is Tufail Ahmed."},
                {"role": "assistant", "content": "Nice to meet you, Tufail. How can I help today?"},
                {"role": "user", "content": "What is my name?"},
            ],
            OPENAI_TOOLS,
            80,
        ),
        (
            "C_context",
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "My friend Ashish has a cavity."},
                {"role": "assistant", "content": "I'm sorry to hear Ashish is dealing with a cavity. Would you like information or to schedule a visit?"},
                {"role": "user", "content": "He is experiencing pain."},
            ],
            OPENAI_TOOLS,
            100,
        ),
        (
            "D_rag",
            [
                {"role": "system", "content": SYSTEM_PROMPT + "\n\n" + RAG_CONTEXT},
                {"role": "user", "content": "How much is a root canal and what are your opening hours?"},
            ],
            OPENAI_TOOLS,
            120,
        ),
        (
            "E_tool_select",
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Do you have an appointment tomorrow?"},
            ],
            OPENAI_TOOLS,
            120,
        ),
        (
            "F_tool_cont",
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Do you have an appointment tomorrow?"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_avail_1",
                            "type": "function",
                            "function": {
                                "name": "check_appointment_availability",
                                "arguments": json.dumps({"date_text": "tomorrow"}),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_avail_1",
                    "content": SLOTS_TOOL_RESULT,
                },
            ],
            OPENAI_TOOLS,
            140,
        ),
        (
            "G_ordinal",
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Do you have an appointment tomorrow?"},
                {
                    "role": "assistant",
                    "content": "We have three slots tomorrow: 1. 10:00 AM with Dr. Ananya Sharma, 2. 2:30 PM with Dr. Vikram Das, and 3. 5:00 PM with Dr. Ananya Sharma. Which one works for you?",
                },
                {"role": "user", "content": "I prefer the second one."},
            ],
            OPENAI_TOOLS,
            120,
        ),
        (
            "H_confirm",
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "I'd like the 2:30 PM slot with Dr. Vikram Das under Tufail Ahmed."},
                {
                    "role": "assistant",
                    "content": "Just to confirm: General consultation with Dr. Vikram Das on Monday, 28 December at 2:30 PM for Tufail Ahmed. Should I go ahead and book this?",
                },
                {"role": "user", "content": "Yeah, go for it."},
            ],
            OPENAI_TOOLS,
            100,
        ),
        (
            "H_refusal",
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "I'd like the 2:30 PM slot with Dr. Vikram Das under Tufail Ahmed."},
                {
                    "role": "assistant",
                    "content": "Just to confirm: General consultation with Dr. Vikram Das on Monday, 28 December at 2:30 PM for Tufail Ahmed. Should I go ahead and book this?",
                },
                {"role": "user", "content": "Actually, I don't want to book it."},
            ],
            OPENAI_TOOLS,
            100,
        ),
        (
            "I_interrupted",
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Do you have an appointment tomorrow?"},
                {
                    "role": "assistant",
                    "content": "[Previous tool result] Available tomorrow: 1. 10:00 AM Dr. Ananya Sharma, 2. 2:30 PM Dr. Vikram Das, 3. 5:00 PM Dr. Ananya Sharma.",
                },
                {"role": "user", "content": "Wait, who was the doctor for the second slot again?"},
            ],
            OPENAI_TOOLS,
            100,
        ),
    ]


def _build_clients() -> tuple[dict[str, tuple[AsyncOpenAI, httpx.AsyncClient]], list[ModelTarget]]:
    clients: dict[str, tuple[AsyncOpenAI, httpx.AsyncClient]] = {}
    targets: list[ModelTarget] = []

    cf_acct = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    cf_tok = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
    if cf_acct and cf_tok:
        hc = httpx.AsyncClient(
            limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
            timeout=httpx.Timeout(connect=6.0, read=25.0, write=6.0, pool=6.0),
        )
        clients["cloudflare"] = (
            AsyncOpenAI(
                api_key=cf_tok,
                base_url=f"https://api.cloudflare.com/client/v4/accounts/{cf_acct}/ai/v1",
                max_retries=0,
                http_client=hc,
            ),
            hc,
        )
        targets.extend(
            [
                ModelTarget(provider="cloudflare", model="@cf/meta/llama-3.1-8b-instruct-fp8-fast"),
                ModelTarget(provider="cloudflare", model="@cf/openai/gpt-oss-20b"),
                ModelTarget(provider="cloudflare", model="@cf/ibm-granite/granite-4.0-h-micro"),
                ModelTarget(provider="cloudflare", model="@cf/zai-org/glm-4.7-flash"),
                ModelTarget(provider="cloudflare", model="@cf/daily-co/phonellm-mini-alpha-2"),
            ]
        )

    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key:
        hc = httpx.AsyncClient(
            limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
            timeout=httpx.Timeout(connect=6.0, read=20.0, write=6.0, pool=6.0),
        )
        clients["groq"] = (
            AsyncOpenAI(api_key=groq_key, base_url=GROQ_OPENAI_BASE_URL, max_retries=0, http_client=hc),
            hc,
        )
        targets.append(ModelTarget(provider="groq", model="openai/gpt-oss-20b", reasoning_effort="low"))

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if gemini_key:
        hc = httpx.AsyncClient(
            limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
            timeout=httpx.Timeout(connect=6.0, read=20.0, write=6.0, pool=6.0),
        )
        clients["gemini"] = (
            AsyncOpenAI(api_key=gemini_key, base_url=GEMINI_OPENAI_BASE_URL, max_retries=0, http_client=hc),
            hc,
        )
        targets.extend(
            [
                ModelTarget(provider="gemini", model="gemini-3.5-flash-lite", reasoning_effort="minimal"),
                ModelTarget(provider="gemini", model="gemini-3.1-flash-lite", reasoning_effort="minimal"),
            ]
        )

    return clients, targets


def _median_or_none(vals: list[float]) -> float | None:
    return round(statistics.median(vals), 1) if vals else None


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["probe", "full", "all"], default="all")
    parser.add_argument("--warm-repeats", type=int, default=3)
    args = parser.parse_args()

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    clients, targets = _build_clients()
    workload = build_workload()

    all_samples: list[CallSample] = []
    probe_status: dict[str, dict[str, Any]] = {}
    cf_neurons_used = 0.0
    rate_limited_models: set[tuple[str, str]] = set()

    try:
        # Phase 1: Compatibility probe (1 cold text + 1 tool call)
        print("=== COMPATIBILITY PROBE ===")
        viable_targets: list[ModelTarget] = []
        for target in targets:
            client = clients[target.provider][0]
            if target.provider == "cloudflare" and cf_neurons_used >= CF_NEURON_BUDGET:
                probe_status[f"{target.provider}:{target.model}"] = {"viable": False, "reason": "cf_neuron_budget_exhausted"}
                continue

            s_text = await run_streaming_call(
                client=client,
                target=target,
                case_id="A_short",
                is_cold=True,
                messages=workload[0][1],
                tools=None,
                max_tokens=80,
                timeout_s=20.0,
            )
            evaluate_quality(s_text)
            all_samples.append(s_text)
            cf_neurons_used += s_text.est_neurons

            key = f"{target.provider}:{target.model}"
            if not s_text.ok:
                reason = f"{s_text.error_type}:{s_text.error_message}"[:180]
                probe_status[key] = {"viable": False, "text_probe": False, "reason": reason}
                print(f"[SKIP] {key} -> {reason}")
                if s_text.http_status == 429:
                    rate_limited_models.add((target.provider, target.model))
                continue

            # Tool calling + streaming probe
            s_tool = await run_streaming_call(
                client=client,
                target=target,
                case_id="E_tool_select",
                is_cold=False,
                messages=workload[4][1],
                tools=OPENAI_TOOLS,
                max_tokens=120,
                timeout_s=20.0,
            )
            evaluate_quality(s_tool)
            all_samples.append(s_tool)
            cf_neurons_used += s_tool.est_neurons

            if s_tool.http_status == 429:
                rate_limited_models.add((target.provider, target.model))

            probe_status[key] = {
                "viable": s_text.ok,
                "text_ok": s_text.ok,
                "cold_ttft_ms": s_text.ttft_ms,
                "tool_ok": s_tool.ok and bool(s_tool.tool_calls),
                "tool_schema_valid": s_tool.tool_schema_valid,
                "tool_ms": s_tool.tool_args_complete_ms,
                "tool_error": s_tool.error_type,
                "reasoning_leaked": s_text.reasoning_leaked or s_tool.reasoning_leaked,
            }
            print(
                f"[OK]   {key} | cold_ttft={s_text.ttft_ms}ms | text={s_text.text[:50]!r} | "
                f"tool_ok={s_tool.ok and bool(s_tool.tool_calls)} valid={s_tool.tool_schema_valid} "
                f"tool_ms={s_tool.tool_args_complete_ms}ms | cf_n={cf_neurons_used:.1f}"
            )
            if (target.provider, target.model) not in rate_limited_models:
                viable_targets.append(target)

        if args.phase in ("full", "all"):
            print("\n=== FULL WORKLOAD + WARM REPEATS ===")
            for target in viable_targets:
                key = f"{target.provider}:{target.model}"
                client = clients[target.provider][0]
                if (target.provider, target.model) in rate_limited_models:
                    print(f"[SKIP-429] {key}")
                    continue

                # Run full workload A-I once (skip E_tool_select? No, run all except A_short cold)
                for case_id, messages, tools, max_tok in workload:
                    if target.provider == "cloudflare" and cf_neurons_used >= CF_NEURON_BUDGET:
                        print(f"[BUDGET STOP] CF neurons reached {cf_neurons_used:.1f}")
                        break
                    if (target.provider, target.model) in rate_limited_models:
                        break
                    # For Gemini/Groq, keep total calls conservative: 1 pass of A-I + extra warm repeats on A_short
                    sample = await run_streaming_call(
                        client=client,
                        target=target,
                        case_id=case_id,
                        is_cold=False,
                        messages=messages,
                        tools=tools,
                        max_tokens=max_tok,
                        timeout_s=20.0,
                    )
                    evaluate_quality(sample)
                    all_samples.append(sample)
                    cf_neurons_used += sample.est_neurons
                    if sample.http_status == 429:
                        rate_limited_models.add((target.provider, target.model))
                        print(f"  [429] {key} on {case_id} -> stopping model")
                        break

                # Extra warm repeats on A_short for stable median TTFT
                extra_n = args.warm_repeats if target.provider == "cloudflare" else max(1, args.warm_repeats - 1)
                for _ in range(extra_n):
                    if (target.provider, target.model) in rate_limited_models:
                        break
                    if target.provider == "cloudflare" and cf_neurons_used >= CF_NEURON_BUDGET:
                        break
                    sample = await run_streaming_call(
                        client=client,
                        target=target,
                        case_id="A_short",
                        is_cold=False,
                        messages=workload[0][1],
                        tools=OPENAI_TOOLS,
                        max_tokens=80,
                        timeout_s=20.0,
                    )
                    evaluate_quality(sample)
                    all_samples.append(sample)
                    cf_neurons_used += sample.est_neurons
                    if sample.http_status == 429:
                        rate_limited_models.add((target.provider, target.model))
                        break

                m_samples = [s for s in all_samples if s.provider == target.provider and s.model == target.model]
                ok_s = [s for s in m_samples if s.ok]
                warm_text_ttft = [s.ttft_ms for s in ok_s if not s.is_cold and s.ttft_ms is not None and s.case_id != "F_tool_cont"]
                warm_phrase = [s.first_phrase_ms for s in ok_s if not s.is_cold and s.first_phrase_ms is not None and s.case_id != "F_tool_cont"]
                tool_ms = [s.tool_args_complete_ms for s in ok_s if s.case_id == "E_tool_select" and s.tool_args_complete_ms is not None]
                cont_ttft = [s.ttft_ms for s in ok_s if s.case_id == "F_tool_cont" and s.ttft_ms is not None]
                print(
                    f"[SUMMARY] {key} | ok={len(ok_s)}/{len(m_samples)} | "
                    f"warm_ttft_med={_median_or_none(warm_text_ttft)}ms | "
                    f"phrase_med={_median_or_none(warm_phrase)}ms | "
                    f"tool_med={_median_or_none(tool_ms)}ms | "
                    f"cont_ttft={_median_or_none(cont_ttft)}ms | "
                    f"cf_n_total={cf_neurons_used:.1f}"
                )

    finally:
        for _client, hc in clients.values():
            await hc.aclose()

    # Build per-model summary
    summaries: list[dict[str, Any]] = []
    for target in targets:
        m_s = [s for s in all_samples if s.provider == target.provider and s.model == target.model]
        if not m_s:
            continue
        ok_s = [s for s in m_s if s.ok]
        warm_ttft = [s.ttft_ms for s in ok_s if not s.is_cold and s.ttft_ms is not None and s.case_id != "F_tool_cont"]
        warm_phrase = [s.first_phrase_ms for s in ok_s if not s.is_cold and s.first_phrase_ms is not None and s.case_id != "F_tool_cont"]
        warm_hdr = [s.header_ms for s in ok_s if not s.is_cold and s.header_ms is not None]
        cold_ttft = [s.ttft_ms for s in ok_s if s.is_cold and s.ttft_ms is not None]
        tool_lat = [s.tool_args_complete_ms for s in ok_s if s.case_id == "E_tool_select" and s.tool_args_complete_ms is not None]
        tool_first = [s.first_tool_delta_ms for s in ok_s if s.case_id == "E_tool_select" and s.first_tool_delta_ms is not None]
        cont_ttft = [s.ttft_ms for s in ok_s if s.case_id == "F_tool_cont" and s.ttft_ms is not None]
        tps = [s.tok_per_sec for s in ok_s if s.tok_per_sec is not None]
        in_toks = [s.input_tokens for s in ok_s if s.input_tokens is not None]
        out_toks = [s.output_tokens for s in ok_s if s.output_tokens is not None]
        reason_toks = [s.reasoning_tokens for s in ok_s if s.reasoning_tokens is not None]
        tool_cases = [s for s in m_s if s.case_id in ("E_tool_select", "G_ordinal")]
        rag_cases = [s for s in m_s if s.case_id == "D_rag"]
        summaries.append(
            {
                "provider": target.provider,
                "model": target.model,
                "samples_total": len(m_s),
                "samples_ok": len(ok_s),
                "success_rate": round(len(ok_s) / len(m_s), 3) if m_s else 0.0,
                "cold_ttft_ms": _median_or_none(cold_ttft),
                "warm_header_median_ms": _median_or_none(warm_hdr),
                "warm_ttft_median_ms": _median_or_none(warm_ttft),
                "warm_first_phrase_median_ms": _median_or_none(warm_phrase),
                "tool_first_delta_ms": _median_or_none(tool_first),
                "tool_complete_ms": _median_or_none(tool_lat),
                "tool_continuation_ttft_ms": _median_or_none(cont_ttft),
                "tok_per_sec_median": _median_or_none(tps),
                "avg_input_tokens": round(statistics.mean(in_toks), 1) if in_toks else None,
                "avg_output_tokens": round(statistics.mean(out_toks), 1) if out_toks else None,
                "avg_reasoning_tokens": round(statistics.mean(reason_toks), 1) if reason_toks else None,
                "est_neurons_spent": round(sum(s.est_neurons for s in m_s), 2),
                "tool_accuracy": f"{sum(1 for s in tool_cases if s.quality_pass)}/{len(tool_cases)}",
                "grounding_accuracy": f"{sum(1 for s in rag_cases if s.quality_pass)}/{len(rag_cases)}",
                "reasoning_leaks": sum(1 for s in m_s if s.reasoning_leaked),
                "rate_limit_hits": sum(1 for s in m_s if s.http_status == 429),
            }
        )

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "phase": args.phase,
        "cf_neuron_budget": CF_NEURON_BUDGET,
        "cf_neurons_used_est": round(cf_neurons_used, 2),
        "probe_status": probe_status,
        "summaries": summaries,
        "samples": [asdict(s) for s in all_samples],
    }
    ARTIFACT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark report to {ARTIFACT_PATH} (est CF Neurons used: {cf_neurons_used:.2f})")


if __name__ == "__main__":
    asyncio.run(main())
