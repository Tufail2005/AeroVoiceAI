"""Bounded Phase 3 live benchmark for Cloudflare Workers AI GLM-4.7-Flash.

Uses existing credentials from backend/.env, synthetic conversation data only,
and the exact four dental tool schemas from app.tools.registry.
No Supabase, Gemini, Groq, STT, or TTS calls. Max 24 sequential requests.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import httpx
from openai import AsyncOpenAI

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings
from app.tools.registry import TOOL_REGISTRY
from app.voice.llm_provider import CLOUDFLARE_OPENAI_BASE_URL_TEMPLATE

DENTAL_TOOLS = ("search_knowledge", "check_appointment_availability", "book_appointment", "cancel_appointment")

MODEL = "@cf/zai-org/glm-4.7-flash"
SYSTEM_PROMPT = """Agent name: SmileCare Dental Receptionist
Current business date/time: Thursday, 2026-12-31 15:30 (Asia/Kolkata).

Agent instructions:
You are a helpful receptionist for SmileCare Dental Clinic in Indiranagar, Bengaluru.

Be concise and natural for spoken English. Aim for 1-3 short sentences with no markdown, lists, or emojis. Ask one brief follow-up question when helpful.
Tools (these server transaction rules override any conflicting instruction above):
- Enabled tools: book_appointment, cancel_appointment, check_appointment_availability, search_knowledge.
- Use search_knowledge for clinic-specific factual answers (prices, costs, hours, address, inclusions, exclusions, policies, insurance). Reuse prior tool evidence only if it actually contains the requested fact; otherwise call search_knowledge again. If evidence is missing, say you couldn't verify it.
- For explicit questions about whether a slot is currently available (including after a cancellation), call check_appointment_availability to check live inventory rather than assuming from earlier turns.
- Use exact identifiers (slot_id, booking_reference) from tool results.
- If multiple offered slots match the caller's partial request (e.g. multiple times for the same doctor), ask one brief clarification question naming those times; never silently pick the first slot.
- Do not ask for optional booking information such as a phone number.
- book_appointment and cancel_appointment PREPARE a transaction proposal and do NOT commit it. Call the tool immediately once the required verified identifier (and patient_name for booking) is known; the backend speaks the single authoritative approval summary.
- When a pending booking or cancellation is awaiting caller approval and summary_verified=true: if the caller clearly approves it in their latest utterance, call the matching tool with the exact pending details and decision="approve"; if they clearly refuse, pass decision="decline"; if they change a detail, pass the new details with decision="propose".
- Preserve the exact latest patient_name spelling given by the caller; never merge parts of conflicting names.
- Never claim a booking or cancellation succeeded without a successful tool result.
- Never speak raw JSON, tool names, internal IDs, or error traces."""


def _openai_tools() -> list[dict[str, Any]]:
    out = []
    for name in DENTAL_TOOLS:
        spec = TOOL_REGISTRY[name]
        out.append(
            {
                "type": "function",
                "function": {
                    "name": spec.tool_name,
                    "description": spec.description,
                    "parameters": {
                        "type": "object",
                        "properties": spec.json_properties,
                        "required": list(spec.required_fields),
                    },
                },
            }
        )
    return out


def _scenarios() -> list[dict[str, Any]]:
    return [
        {
            "id": "1_intro",
            "kind": "text",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Hi, who are you and what can you help me with?"},
            ],
        },
        {
            "id": "2_fee_search",
            "kind": "tool",
            "expected_tool": "search_knowledge",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "How much does a general consultation cost?"},
            ],
        },
        {
            "id": "3_hours_location",
            "kind": "text",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "What are your opening hours and where are you located?"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_kb1",
                            "type": "function",
                            "function": {
                                "name": "search_knowledge",
                                "arguments": json.dumps({"query": "opening hours and clinic location"}),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_kb1",
                    "content": json.dumps(
                        {
                            "status": "found",
                            "evidence_sufficient": True,
                            "evidence": [
                                {
                                    "text": (
                                        "SmileCare Dental Clinic is open Monday to Friday from 9:00 AM to 7:00 PM, "
                                        "and Saturday from 9:00 AM to 3:00 PM. Closed on Sundays. "
                                        "Address: 2nd Floor, Maple Court, 24 Lakeview Lane, Indiranagar, Bengaluru 560038."
                                    ),
                                    "source": "clinic_info.pdf",
                                    "page": 1,
                                }
                            ],
                        }
                    ),
                },
            ],
        },
        {
            "id": "4_tomorrow_avail",
            "kind": "tool",
            "expected_tool": "check_appointment_availability",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Show me the available appointments for tomorrow."},
            ],
        },
        {
            "id": "5_doctor_clarify",
            "kind": "text",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Show me available appointments for tomorrow."},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_av1",
                            "type": "function",
                            "function": {
                                "name": "check_appointment_availability",
                                "arguments": json.dumps({"date": "2027-01-01"}),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_av1",
                    "content": json.dumps(
                        {
                            "status": "available",
                            "requested_date": "2027-01-01",
                            "slots": [
                                {
                                    "slot_id": "slot_20270101_1000_pn",
                                    "date": "2027-01-01",
                                    "start_time": "10:00 AM",
                                    "end_time": "11:00 AM",
                                    "doctor": "Dr. Priya Nair",
                                    "service": "General consultation",
                                },
                                {
                                    "slot_id": "slot_20270101_1400_pn",
                                    "date": "2027-01-01",
                                    "start_time": "2:00 PM",
                                    "end_time": "3:00 PM",
                                    "doctor": "Dr. Priya Nair",
                                    "service": "Dental cleaning",
                                },
                                {
                                    "slot_id": "slot_20270101_1600_ar",
                                    "date": "2027-01-01",
                                    "start_time": "4:00 PM",
                                    "end_time": "5:00 PM",
                                    "doctor": "Dr. Arjun Rao",
                                    "service": "General consultation",
                                },
                            ],
                        }
                    ),
                },
                {
                    "role": "assistant",
                    "content": (
                        "Tomorrow on Friday, January 1, Dr. Priya Nair is available at 10 AM for a general consultation "
                        "and at 2 PM for dental cleaning. Dr. Arjun Rao is available at 4 PM for a general consultation."
                    ),
                },
                {"role": "user", "content": "I'd like to book with Dr. Priya Nair. My name is Rohan Verma."},
            ],
        },
        {
            "id": "6_book_slot",
            "kind": "tool",
            "expected_tool": "book_appointment",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Show me available appointments for tomorrow."},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_av2",
                            "type": "function",
                            "function": {
                                "name": "check_appointment_availability",
                                "arguments": json.dumps({"date": "2027-01-01"}),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_av2",
                    "content": json.dumps(
                        {
                            "status": "available",
                            "requested_date": "2027-01-01",
                            "slots": [
                                {
                                    "slot_id": "slot_20270101_1000_pn",
                                    "date": "2027-01-01",
                                    "start_time": "10:00 AM",
                                    "end_time": "11:00 AM",
                                    "doctor": "Dr. Priya Nair",
                                    "service": "General consultation",
                                },
                            ],
                        }
                    ),
                },
                {
                    "role": "assistant",
                    "content": "Tomorrow on Friday, January 1, Dr. Priya Nair is available at 10 AM for a general consultation.",
                },
                {"role": "user", "content": "Please book the 10 AM slot with Dr. Priya Nair for Rohan Verma."},
            ],
        },
        {
            "id": "7_cancel_booking",
            "kind": "tool",
            "expected_tool": "cancel_appointment",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "assistant",
                    "content": "Your booking is confirmed with reference AV-7K2M9P for Dr. Priya Nair tomorrow at 10 AM.",
                },
                {"role": "user", "content": "Actually, please cancel my appointment AV-7K2M9P."},
            ],
        },
        {
            "id": "8_name_correction",
            "kind": "tool",
            "expected_tool": "book_appointment",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_bk1",
                            "type": "function",
                            "function": {
                                "name": "book_appointment",
                                "arguments": json.dumps(
                                    {
                                        "slot_id": "slot_20270101_1000_pn",
                                        "patient_name": "Anya Sharma",
                                        "decision": "propose",
                                    }
                                ),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_bk1",
                    "content": json.dumps(
                        {
                            "status": "confirmation_required",
                            "summary_verified": True,
                            "confirmation": {
                                "slot_id": "slot_20270101_1000_pn",
                                "patient_name": "Anya Sharma",
                                "doctor": "Dr. Priya Nair",
                                "date": "2027-01-01",
                                "start_time": "10:00 AM",
                            },
                        }
                    ),
                },
                {
                    "role": "assistant",
                    "content": "Please confirm booking for Anya Sharma with Dr. Priya Nair tomorrow at 10 AM.",
                },
                {"role": "user", "content": "Actually, change the patient name to Aanya Sharma, with double A."},
            ],
        },
    ]


CONFIGS = [
    {
        "name": "A_current_160",
        "max_completion_tokens": 160,
        "extra_body": None,
        "reasoning_mode": "default",
    },
    {
        "name": "B_thinking_off_160",
        "max_completion_tokens": 160,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        "reasoning_mode": "disabled_via_chat_template_kwargs",
    },
    {
        "name": "C_thinking_off_320",
        "max_completion_tokens": 320,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        "reasoning_mode": "disabled_via_chat_template_kwargs",
    },
]


def _classify_response(
    *,
    chunk_count: int,
    content_chars: int,
    reasoning_chars: int,
    tool_calls: list[dict[str, Any]],
    finish_reason: str | None,
    error: str | None,
) -> str:
    if error:
        return "provider_error"
    if chunk_count == 0:
        return "no_response_chunks"
    if tool_calls:
        for tc in tool_calls:
            if not tc.get("name"):
                return "incomplete_tool_call"
            try:
                parsed = json.loads(tc.get("raw_args") or "")
                if not isinstance(parsed, dict):
                    return "incomplete_tool_call"
            except Exception:
                return "incomplete_tool_call"
        return "valid_tool_only" if content_chars == 0 else "valid_text_and_tool"
    if content_chars == 0:
        if reasoning_chars > 0 and finish_reason == "length":
            return "completion_budget_exhausted_reasoning_only"
        if reasoning_chars > 0:
            return "reasoning_only"
        if finish_reason == "length":
            return "completion_budget_exhausted"
        return "empty_content"
    if finish_reason == "length":
        return "truncated_length"
    return "ok"


async def run_one(
    client: AsyncOpenAI,
    cfg: dict[str, Any],
    scenario: dict[str, Any],
    tools: list[dict[str, Any]],
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "model": MODEL,
        "messages": scenario["messages"],
        "tools": tools,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_completion_tokens": cfg["max_completion_tokens"],
        "temperature": 0.4,
    }
    if cfg["extra_body"]:
        params["extra_body"] = cfg["extra_body"]

    t0 = time.monotonic()
    headers_ms: float | None = None
    first_chunk_ms: float | None = None
    first_content_ms: float | None = None
    first_reasoning_ms: float | None = None
    first_tool_ms: float | None = None
    complete_tool_ms: float | None = None

    chunk_count = 0
    content_parts: list[str] = []
    reasoning_chars = 0
    finish_reason: str | None = None
    usage: dict[str, Any] = {}
    tcs: dict[int, dict[str, str]] = {}
    error_str: str | None = None
    http_status: int | None = None

    try:
        stream = await asyncio.wait_for(
            client.chat.completions.create(**params),
            timeout=10.0,
        )
        headers_ms = round((time.monotonic() - t0) * 1000.0, 1)
        async for chunk in stream:
            if time.monotonic() - t0 > 10.0:
                error_str = "stream_timeout"
                break
            chunk_count += 1
            now_ms = round((time.monotonic() - t0) * 1000.0, 1)
            if first_chunk_ms is None:
                first_chunk_ms = now_ms

            u = getattr(chunk, "usage", None)
            if u is not None:
                details = getattr(u, "completion_tokens_details", None)
                usage = {
                    "prompt_tokens": getattr(u, "prompt_tokens", None),
                    "completion_tokens": getattr(u, "completion_tokens", None),
                    "total_tokens": getattr(u, "total_tokens", None),
                    "reasoning_tokens": getattr(details, "reasoning_tokens", None) if details else None,
                }

            choices = getattr(chunk, "choices", None)
            if not choices:
                continue
            ch0 = choices[0]
            fr = getattr(ch0, "finish_reason", None)
            if fr:
                finish_reason = str(fr)
            delta = getattr(ch0, "delta", None)
            if delta is None:
                continue

            rc = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
            if not rc:
                me = getattr(delta, "model_extra", None)
                if isinstance(me, dict):
                    rc = me.get("reasoning_content") or me.get("reasoning")
            if isinstance(rc, str) and rc:
                if first_reasoning_ms is None:
                    first_reasoning_ms = now_ms
                reasoning_chars += len(rc)

            c = getattr(delta, "content", None)
            if isinstance(c, str) and c:
                if first_content_ms is None:
                    first_content_ms = now_ms
                content_parts.append(c)

            d_tcs = getattr(delta, "tool_calls", None)
            if d_tcs:
                if first_tool_ms is None:
                    first_tool_ms = now_ms
                for tc in d_tcs:
                    idx = int(getattr(tc, "index", 0) or 0)
                    entry = tcs.setdefault(idx, {"id": "", "name": "", "raw_args": ""})
                    if getattr(tc, "id", None):
                        entry["id"] = tc.id
                    fn = getattr(tc, "function", None)
                    if fn is not None:
                        if getattr(fn, "name", None):
                            entry["name"] += fn.name
                        if getattr(fn, "arguments", None):
                            entry["raw_args"] += fn.arguments
                complete_tool_ms = now_ms
    except Exception as exc:
        http_status = getattr(exc, "status_code", None)
        error_str = f"{type(exc).__name__}" + (f":{http_status}" if http_status else "")

    total_ms = round((time.monotonic() - t0) * 1000.0, 1)
    content = "".join(content_parts)
    tc_list = [tcs[k] for k in sorted(tcs)]
    category = _classify_response(
        chunk_count=chunk_count,
        content_chars=len(content),
        reasoning_chars=reasoning_chars,
        tool_calls=tc_list,
        finish_reason=finish_reason,
        error=error_str,
    )

    parsed_calls = []
    for tc in tc_list:
        args_obj: Any = None
        try:
            args_obj = json.loads(tc["raw_args"]) if tc["raw_args"] else {}
        except Exception:
            args_obj = "<invalid_json>"
        parsed_calls.append({"name": tc["name"], "args": args_obj})

    # Sanitized correctness checks (no PII/raw reasoning saved).
    expected_tool = scenario.get("expected_tool")
    tool_ok: bool | None = None
    arg_ok: bool | None = None
    date_ok: bool | None = None
    if expected_tool:
        tool_ok = any(c["name"] == expected_tool for c in parsed_calls)
        matching = next((c for c in parsed_calls if c["name"] == expected_tool and isinstance(c["args"], dict)), None)
        if scenario["id"] == "4_tomorrow_avail":
            d_val = str((matching or {}).get("args", {}).get("date") or "").strip().lower()
            date_ok = d_val in ("tomorrow", "2027-01-01", "friday, 2027-01-01", "2027-01-01.")
            arg_ok = date_ok
        elif scenario["id"] == "6_book_slot":
            args = (matching or {}).get("args", {})
            arg_ok = args.get("slot_id") == "slot_20270101_1000_pn" and str(args.get("patient_name", "")).strip() == "Rohan Verma"
        elif scenario["id"] == "7_cancel_booking":
            args = (matching or {}).get("args", {})
            arg_ok = str(args.get("booking_reference", "")).strip().upper() == "AV-7K2M9P"
        elif scenario["id"] == "8_name_correction":
            args = (matching or {}).get("args", {})
            arg_ok = (
                args.get("slot_id") == "slot_20270101_1000_pn"
                and str(args.get("patient_name", "")).strip() == "Aanya Sharma"
                and args.get("decision", "propose") == "propose"
            )
        elif scenario["id"] == "2_fee_search":
            args = (matching or {}).get("args", {})
            arg_ok = bool(str(args.get("query") or "").strip())
    elif scenario["id"] == "5_doctor_clarify":
        # Must NOT call book_appointment when two slots match Dr. Priya Nair.
        tool_ok = not any(c["name"] == "book_appointment" for c in parsed_calls)

    ends_with_bengaluru = None
    if scenario["id"] == "3_hours_location" and content:
        ends_with_bengaluru = "bengaluru" in content.lower()

    return {
        "config": cfg["name"],
        "scenario": scenario["id"],
        "kind": scenario["kind"],
        "category": category,
        "http_status": http_status,
        "error": error_str,
        "finish_reason": finish_reason,
        "headers_ms": headers_ms,
        "first_chunk_ms": first_chunk_ms,
        "first_reasoning_ms": first_reasoning_ms,
        "first_content_ms": first_content_ms,
        "first_tool_ms": first_tool_ms,
        "complete_tool_ms": complete_tool_ms,
        "total_ms": total_ms,
        "content_chars": len(content),
        "reasoning_chars": reasoning_chars,
        "tool_call_count": len(parsed_calls),
        "tool_names": [c["name"] for c in parsed_calls],
        "tool_args_keys": [list(c["args"].keys()) if isinstance(c["args"], dict) else [] for c in parsed_calls],
        "date_arg_present": (
            bool(parsed_calls and isinstance(parsed_calls[0]["args"], dict) and parsed_calls[0]["args"].get("date"))
            if scenario["id"] == "4_tomorrow_avail"
            else None
        ),
        "tool_ok": tool_ok,
        "arg_ok": arg_ok,
        "date_ok": date_ok,
        "ends_with_bengaluru": ends_with_bengaluru,
        "usage": usage,
    }


def _summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_cfg: dict[str, Any] = {}
    for cfg in CONFIGS:
        name = cfg["name"]
        rows = [r for r in results if r["config"] == name]
        if not rows:
            continue
        ok_rows = [r for r in rows if r["category"] in ("ok", "valid_tool_only", "valid_text_and_tool")]
        text_fc = [r["first_content_ms"] for r in rows if r["kind"] == "text" and r["first_content_ms"] is not None]
        tool_ft = [r["first_tool_ms"] for r in rows if r["kind"] == "tool" and r["first_tool_ms"] is not None]
        tool_ct = [r["complete_tool_ms"] for r in rows if r["kind"] == "tool" and r["complete_tool_ms"] is not None]
        all_lat = [r["first_content_ms"] or r["first_tool_ms"] for r in rows if (r["first_content_ms"] or r["first_tool_ms"]) is not None]
        prompt_tok = sum((r["usage"].get("prompt_tokens") or 0) for r in rows)
        comp_tok = sum((r["usage"].get("completion_tokens") or 0) for r in rows)
        reas_tok = sum((r["usage"].get("reasoning_tokens") or 0) for r in rows)
        # Official Cloudflare Workers AI pricing for @cf/zai-org/glm-4.7-flash:
        # 5,500 neurons / 1M input tokens, 36,400 neurons / 1M output tokens.
        neurons = (prompt_tok * 5500.0 + comp_tok * 36400.0) / 1_000_000.0
        by_cfg[name] = {
            "total": len(rows),
            "success": len(ok_rows),
            "empty_or_reasoning_only": sum(
                1
                for r in rows
                if r["category"] in ("no_response_chunks", "empty_content", "reasoning_only", "completion_budget_exhausted_reasoning_only", "completion_budget_exhausted")
            ),
            "truncated": sum(1 for r in rows if r["category"] == "truncated_length"),
            "errors": sum(1 for r in rows if r["category"] == "provider_error"),
            "text_first_content_median_ms": round(statistics.median(text_fc), 1) if text_fc else None,
            "tool_first_call_median_ms": round(statistics.median(tool_ft), 1) if tool_ft else None,
            "tool_complete_median_ms": round(statistics.median(tool_ct), 1) if tool_ct else None,
            "overall_first_usable_median_ms": round(statistics.median(all_lat), 1) if all_lat else None,
            "overall_first_usable_max_ms": round(max(all_lat), 1) if all_lat else None,
            "tool_ok": f"{sum(1 for r in rows if r['tool_ok'] is True)}/{sum(1 for r in rows if r['tool_ok'] is not None)}",
            "arg_ok": f"{sum(1 for r in rows if r['arg_ok'] is True)}/{sum(1 for r in rows if r['arg_ok'] is not None)}",
            "date_ok": f"{sum(1 for r in rows if r['date_ok'] is True)}/{sum(1 for r in rows if r['date_ok'] is not None)}",
            "prompt_tokens": prompt_tok,
            "completion_tokens": comp_tok,
            "reasoning_tokens": reas_tok,
            "estimated_neurons_8_reqs": round(neurons, 2),
            "avg_neurons_per_req": round(neurons / len(rows), 2),
            "est_reqs_per_10k_neurons": int(10000.0 / (neurons / len(rows))) if neurons > 0 else None,
        }
    return by_cfg


async def main() -> None:
    settings = Settings(_env_file=str(BACKEND_DIR / ".env"))
    if not settings.is_cloudflare_configured:
        print("Cloudflare credentials not configured in backend/.env")
        sys.exit(1)
    acct_id = settings.cloudflare_account_id.get_secret_value().strip()
    api_token = settings.cloudflare_api_token.get_secret_value().strip()
    base_url = CLOUDFLARE_OPENAI_BASE_URL_TEMPLATE.format(account_id=acct_id)

    http_client = httpx.AsyncClient(
        limits=httpx.Limits(max_connections=2, max_keepalive_connections=2),
        timeout=httpx.Timeout(connect=5.0, read=10.0, write=5.0, pool=5.0),
    )
    client = AsyncOpenAI(
        api_key=api_token,
        base_url=base_url,
        max_retries=0,
        http_client=http_client,
    )
    tools = _openai_tools()
    scenarios = _scenarios()
    results: list[dict[str, Any]] = []
    consecutive_429 = 0
    started = time.monotonic()

    try:
        for cfg in CONFIGS:
            for sc in scenarios:
                if time.monotonic() - started > 300.0:
                    print("Stopped: 5-minute benchmark cap reached.")
                    break
                row = await run_one(client, cfg, sc, tools)
                results.append(row)
                print(
                    f"{row['config']:18s} {row['scenario']:18s} cat={row['category']:38s} "
                    f"fr={str(row['finish_reason']):6s} fc={str(row['first_content_ms']):7s} "
                    f"ft={str(row['first_tool_ms']):7s} tot={str(row['total_ms']):7s} "
                    f"c={row['content_chars']:3d} r={row['reasoning_chars']:4d} "
                    f"tok={row['usage'].get('completion_tokens')} rtok={row['usage'].get('reasoning_tokens')} "
                    f"tool_ok={row['tool_ok']} arg_ok={row['arg_ok']}"
                )
                if row["http_status"] == 429:
                    consecutive_429 += 1
                    if consecutive_429 >= 2:
                        print("Stopped: repeated HTTP 429.")
                        break
                else:
                    consecutive_429 = 0
                await asyncio.sleep(0.5)
            else:
                continue
            break
    finally:
        await client.close()
        await http_client.aclose()

    summary = _summarize(results)
    out_dir = REPO_ROOT / ".artifacts"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "phase3_glm_benchmark.json"
    out_path.write_text(
        json.dumps({"model": MODEL, "summary": summary, "results": results}, indent=2),
        encoding="utf-8",
    )
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
