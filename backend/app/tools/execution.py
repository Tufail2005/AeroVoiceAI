"""Single native function-calling ToolExecutor with server-owned authorization."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import ValidationError

from app.db.session import DatabaseManager
from app.tools.appointment_simulator import (
    SIMULATOR_PROVIDERS,
    AppointmentSimulator,
    get_appointment_simulator,
)
from app.tools.confirmation import SessionToolMemory, is_explicit_decline, normalize_name_for_match
from app.tools.spoken import (
    format_booking_confirmed_message,
    format_cancellation_confirmed_message,
)
from app.tools.real_estate import (
    check_property_availability,
    get_property_details,
    search_properties,
)
from app.tools.registry import TOOL_REGISTRY
from app.tools.schemas import (
    BookAppointmentInput,
    CancelAppointmentInput,
    CheckAppointmentAvailabilityInput,
    PropertyReferenceInput,
    SearchKnowledgeInput,
    SearchPropertiesInput,
    get_business_tz,
    resolve_local_date,
)

logger = logging.getLogger(__name__)

EventEmitter = Callable[[dict[str, Any]], Awaitable[None]]

_INVALID_PATIENT_NAMES = frozenset({
    "friend", "mother", "mom", "father", "dad", "parent",
    "brother", "sister", "son", "daughter", "child", "kid",
    "wife", "husband", "spouse", "partner", "patient", "caller",
    "user", "guest", "someone", "somebody", "me", "myself",
    "self", "unknown", "none", "n/a", "na", "tbd",
})
_LEADING_DETERMINER_RE = re.compile(r"^(?:my|the|a|an|his|her|their|our)\s+", re.IGNORECASE)


def _is_placeholder_patient_name(name: str) -> bool:
    norm = re.sub(r"\s+", " ", name.strip().lower()).strip(".,!?;:\"'")
    norm = _LEADING_DETERMINER_RE.sub("", norm)
    return norm in _INVALID_PATIENT_NAMES


def _safe_json(value: Any, *, max_len: int = 800) -> str:
    try:
        raw = json.dumps(value, default=str)
    except (TypeError, ValueError):
        raw = "{}"
    if len(raw) > max_len:
        return raw[:max_len] + "..."
    return raw


def serialize_tool_result(result: dict[str, Any]) -> str:
    return json.dumps(result, default=str)


class ToolExecutor:
    """Server-owned executor for enabled business tools."""

    def __init__(
        self,
        *,
        db: DatabaseManager | None,
        user_id: uuid.UUID,
        organization_id: uuid.UUID,
        agent_id: uuid.UUID,
        enabled_tools: set[str],
        memory: SessionToolMemory,
        metrics: Any | None = None,
        retriever: Any | None = None,
        has_ready_documents: bool = False,
        appointment_simulator: AppointmentSimulator | None = None,
        emit_event: EventEmitter | None = None,
        timezone_name: str = "Asia/Kolkata",
        max_calls_per_turn: int = 3,
        tool_timeout_seconds: float = 6.0,
    ) -> None:
        self._db = db
        self._user_id = user_id
        self._organization_id = organization_id
        self._agent_id = agent_id
        self.enabled_tools = set(enabled_tools)
        self.memory = memory
        self._metrics = metrics
        self._retriever = retriever
        self._has_ready_documents = has_ready_documents
        self._simulator = appointment_simulator or get_appointment_simulator()
        self._emit_event = emit_event
        self._timezone_name = timezone_name
        self._max_calls_per_turn = max(1, max_calls_per_turn)
        self._tool_timeout_seconds = max(1.0, tool_timeout_seconds)
        self._turn_call_counts: dict[str, int] = {}
        self._execution_lock = asyncio.Lock()

    async def _emit(self, payload: dict[str, Any]) -> None:
        if self._emit_event is not None:
            try:
                await self._emit_event(payload)
            except Exception as exc:
                logger.warning(
                    "tool_event_emit_failed",
                    extra={
                        "session_id": self.memory.session_id,
                        "exception_type": type(exc).__name__,
                    },
                )

    def _log_metric_event(
        self,
        event: str,
        *,
        turn_id: int | str | None = None,
        generation_id: int | None = None,
        duration_ms: float | None = None,
        **extra: object,
    ) -> None:
        if self._metrics is None:
            return
        log_fn = getattr(self._metrics, "log_event", None)
        if not callable(log_fn):
            return
        tid: int | None = None
        if isinstance(turn_id, int):
            tid = turn_id
        elif isinstance(turn_id, str) and turn_id.isdigit():
            tid = int(turn_id)
        try:
            log_fn(
                event,
                turn_id=tid,
                generation_id=generation_id,
                duration_ms=duration_ms,
                **extra,
            )
        except Exception:
            pass

    def _record_call_telemetry(
        self,
        *,
        tool_name: str,
        status: str,
        latency_ms: float,
        turn_id: str | None = None,
        generation_id: int | None = None,
        summary: str | None = None,
    ) -> None:
        if self._metrics is not None and hasattr(self._metrics, "record_tool_call"):
            try:
                self._metrics.record_tool_call(
                    tool_name=tool_name,
                    status=status,
                    latency_ms=latency_ms,
                    turn_id=turn_id,
                    generation_id=generation_id,
                    summary=summary,
                )
            except Exception:
                pass

    async def _emit_tool_activity(
        self,
        *,
        tool_name: str,
        status: str,
        summary: str,
        turn_id: int | str | None = None,
        generation_id: int | None = None,
        tool_call_id: str | None = None,
        duration_ms: float | None = None,
        result: dict[str, Any] | None = None,
    ) -> None:
        res = result or {}
        spec = TOOL_REGISTRY.get(tool_name)
        display_name = spec.display_name if spec is not None else tool_name
        if status in ("confirmation_required", "cancellation_confirmation_required"):
            event_type = "confirmation_required"
        elif status in (
            "booked",
            "cancelled",
            "booking_declined",
            "cancellation_declined",
            "expired",
        ):
            event_type = "confirmation_resolved"
        elif status in (
            "failed",
            "timeout",
            "unauthorized",
            "unauthorized_target",
            "slot_conflict",
            "slot_expired",
            "slot_not_found",
            "booking_not_found",
            "booking_expired",
            "outcome_unknown",
        ):
            event_type = "tool_failed"
        else:
            event_type = "tool_completed"

        tid_val: int | None = None
        if isinstance(turn_id, int):
            tid_val = turn_id
        elif isinstance(turn_id, str) and turn_id.isdigit():
            tid_val = int(turn_id)

        payload: dict[str, Any] = {
            "type": event_type,
            "session_id": self.memory.session_id,
            "tool_name": tool_name,
            "tool_display_name": display_name,
            "status": status,
            "summary": summary,
        }
        if tid_val is not None:
            payload["turn_id"] = tid_val
        if isinstance(generation_id, int):
            payload["generation_id"] = generation_id
            payload["source_generation_id"] = generation_id
        if tool_call_id:
            payload["tool_call_id"] = tool_call_id
        if duration_ms is not None:
            payload["duration_ms"] = round(float(duration_ms), 2)
        if res.get("booking_reference"):
            payload["booking_reference"] = str(res["booking_reference"])
        if isinstance(res.get("confirmation"), dict):
            cfm = res["confirmation"]
            payload["confirmation"] = {
                "confirmation_id": cfm.get("confirmation_id"),
                "proposal_revision": cfm.get("proposal_revision"),
                "action_type": "cancel_appointment" if tool_name == "cancel_appointment" else "book_appointment",
                "patient_name": cfm.get("patient_name"),
                "service_name": cfm.get("service"),
                "provider_name": cfm.get("doctor"),
                "local_date": cfm.get("date"),
                "local_time": cfm.get("start_time"),
                "end_time": cfm.get("end_time"),
                "booking_reference": cfm.get("booking_reference"),
            }
        if isinstance(res.get("booking"), dict):
            bk = res["booking"]
            payload["booking"] = {
                "booking_reference": bk.get("booking_reference"),
                "patient_name": bk.get("patient_name"),
                "service_name": bk.get("service"),
                "provider_name": bk.get("doctor"),
                "local_date": bk.get("date"),
                "local_time": bk.get("start_time"),
                "end_time": bk.get("end_time"),
                "status": bk.get("status"),
            }
        if isinstance(res.get("slots"), list):
            payload["slots"] = res["slots"]

        await self._emit(payload)
        if event_type in ("confirmation_required", "confirmation_resolved", "tool_failed"):
            cfm_id = (
                res.get("confirmation", {}).get("confirmation_id")
                if isinstance(res.get("confirmation"), dict)
                else None
            )
            self._log_metric_event(
                "authoritative_result_emitted",
                turn_id=tid_val,
                generation_id=generation_id,
                tool_name=tool_name,
                event_type=event_type,
                status=status,
                confirmation_id=cfm_id,
            )

    async def emit_proposal_resolved(
        self,
        *,
        tool_name: str,
        status: str,
        summary: str,
        confirmation_id: str | None = None,
        booking_reference: str | None = None,
        turn_id: int | str | None = None,
        generation_id: int | None = None,
    ) -> None:
        res: dict[str, Any] = {}
        if booking_reference:
            res["booking_reference"] = booking_reference
        if confirmation_id:
            res["confirmation"] = {"confirmation_id": confirmation_id}
        await self._emit_tool_activity(
            tool_name=tool_name,
            status=status,
            summary=summary,
            turn_id=turn_id,
            generation_id=generation_id,
            tool_call_id=f"{tool_name}:{confirmation_id}" if confirmation_id else None,
            result=res,
        )

    async def execute_llm_tool(
        self,
        *,
        tool_name: str,
        tool_call_id: str,
        raw_arguments: Any,
        turn_id: str | None = None,
        generation_id: int | None = None,
        source_user_transcript: str | None = None,
        source_user_turn_id: int | str | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        self._log_metric_event(
            "tool_execution_started",
            turn_id=turn_id,
            generation_id=generation_id,
            tool_name=tool_name,
        )

        # 1. Server-side authorization check.
        spec = TOOL_REGISTRY.get(tool_name)
        if spec is None or not spec.llm_callable or tool_name not in self.enabled_tools:
            result = {
                "status": "unauthorized",
                "message": "That action is not enabled for this assistant.",
            }
            self._record_call_telemetry(
                tool_name=tool_name,
                status="unauthorized",
                latency_ms=(time.perf_counter() - started) * 1000.0,
                turn_id=turn_id,
                generation_id=generation_id,
            )
            return result

        # 2. Duplicate tool_call_id protection.
        if tool_call_id and tool_call_id in self.memory.executed_tool_calls:
            return {
                "status": "duplicate_suppressed",
                "message": "That request was already processed.",
            }

        # 3. Bounded calls per turn to prevent loops.
        turn_key = turn_id or "_default"
        count = self._turn_call_counts.get(turn_key, 0)
        if count >= self._max_calls_per_turn:
            return {
                "status": "limit_exceeded",
                "message": "I hit the lookup limit for this turn. Please try again.",
            }
        self._turn_call_counts[turn_key] = count + 1
        if tool_call_id:
            self.memory.executed_tool_calls.add(tool_call_id)

        # 4. Strict Pydantic validation (extra="forbid" rejects confirmed=true, org_id, etc.).
        if isinstance(raw_arguments, str):
            try:
                parsed_raw = json.loads(raw_arguments)
            except ValueError:
                return {
                    "status": "invalid_arguments",
                    "message": "The tool arguments could not be parsed.",
                }
        elif isinstance(raw_arguments, dict):
            parsed_raw = raw_arguments
        else:
            parsed_raw = {}

        try:
            validated = spec.input_model.model_validate(parsed_raw)
        except ValidationError as exc:
            logger.info(
                "tool_validation_failed",
                extra={
                    "session_id": self.memory.session_id,
                    "tool_name": tool_name,
                    "error_count": len(exc.errors()),
                },
            )
            return {
                "status": "invalid_arguments",
                "message": "I couldn't process those details. Please check the values and try again.",
            }

        timeout = min(spec.timeout_seconds, self._tool_timeout_seconds)
        try:
            result = await asyncio.wait_for(
                self._dispatch_validated(
                    tool_name,
                    validated,
                    turn_id=turn_id,
                    generation_id=generation_id,
                    source_user_transcript=source_user_transcript,
                    source_user_turn_id=source_user_turn_id,
                ),
                timeout=timeout,
            )
        except TimeoutError:
            result = {
                "status": "timeout",
                "message": "That lookup took too long. Please try again in a moment.",
            }
        except Exception as exc:
            logger.warning(
                "tool_execution_error",
                extra={
                    "session_id": self.memory.session_id,
                    "tool_name": tool_name,
                    "exception_type": type(exc).__name__,
                },
            )
            result = {
                "status": "failed",
                "message": "I couldn't complete that request right now. Please try again.",
            }

        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        status = str(result.get("status") or "unknown")
        summary = str(result.get("summary") or status)
        diag_extra: dict[str, object] = {
            "tool_name": tool_name,
            "tool_result_status": status,
            "tool_duration_ms": latency_ms,
        }
        if tool_name == "check_appointment_availability":
            diag_extra["offered_slot_count"] = len(result.get("slots") or [])
        elif tool_name == "book_appointment":
            diag_extra["booking_slot_id_matched"] = status != "slot_not_found"
            diag_extra["approval_created"] = status == "confirmation_required"
        elif tool_name == "cancel_appointment":
            diag_extra["approval_created"] = status == "cancellation_confirmation_required"
        self._log_metric_event(
            "tool_execution_completed",
            turn_id=turn_id,
            generation_id=generation_id,
            duration_ms=latency_ms,
            **diag_extra,
        )
        self._record_call_telemetry(
            tool_name=tool_name,
            status=status,
            latency_ms=latency_ms,
            turn_id=turn_id,
            generation_id=generation_id,
            summary=summary,
        )
        cfm_obj = result.get("confirmation") if isinstance(result.get("confirmation"), dict) else None
        stable_call_id = (
            f"{tool_name}:{cfm_obj.get('confirmation_id')}"
            if cfm_obj and cfm_obj.get("confirmation_id")
            else tool_call_id
        )
        await self._emit_tool_activity(
            tool_name=tool_name,
            status=status,
            summary=summary,
            turn_id=turn_id,
            generation_id=generation_id,
            tool_call_id=stable_call_id,
            duration_ms=latency_ms,
            result=result,
        )
        return result

    def _verify_pending_ownership(self, pending: Any) -> bool:
        return (
            pending.session_id == self.memory.session_id
            and pending.user_id == str(self._user_id)
            and pending.organization_id == str(self._organization_id)
            and pending.agent_id == str(self._agent_id)
        )

    def _validate_consent_evidence(
        self,
        pending: Any,
        *,
        op_label: str,
        source_user_transcript: str | None,
        source_user_turn_id: int | str | None,
    ) -> tuple[str | None, str | None]:
        """Independently validate immutable user consent evidence before execution."""
        if not self._verify_pending_ownership(pending):
            return "unauthorized", "That pending request does not belong to this session."
        if pending.is_expired():
            return (
                "no_pending_confirmation" if op_label == "booking" else "no_pending_cancellation",
                f"That pending {op_label} has expired. Would you like me to prepare it again?",
            )
        if pending.approved_turn_id is not None:
            return "duplicate_suppressed", "That approval has already been processed."
        transcript = (source_user_transcript or "").strip()
        if not transcript or source_user_turn_id is None:
            return (
                "consent_unverified",
                f"I need your clear confirmation before I complete the {op_label}. Would you like me to confirm it?",
            )
        if not pending.is_after_summary_turn(source_user_turn_id):
            return (
                "consent_unverified",
                f"Please confirm after I finish reading the {op_label} summary.",
            )
        norm_tokens = transcript.lower().translate(
            str.maketrans({ch: " " for ch in ".,!?;:\"'"})
        ).split()
        if is_explicit_decline(transcript) or (
            norm_tokens and norm_tokens[0] in {"no", "nope", "nah", "dont", "don't", "never", "stop"}
        ):
            return (
                "consent_unverified",
                f"It sounds like you don't want to proceed. I have not completed the {op_label}.",
            )
        if transcript.endswith("?"):
            verb = "booked" if op_label == "booking" else "cancelled"
            return (
                "awaiting_confirmation",
                f"That {op_label} has not been {verb} yet; it is still awaiting your confirmation. Would you like me to confirm it?",
            )
        return None, None

    async def _dispatch_validated(
        self,
        tool_name: str,
        args: Any,
        *,
        turn_id: int | str | None = None,
        generation_id: int | None = None,
        source_user_transcript: str | None = None,
        source_user_turn_id: int | str | None = None,
    ) -> dict[str, Any]:
        if tool_name == "search_knowledge":
            assert isinstance(args, SearchKnowledgeInput)
            return await self._handle_search_knowledge(
                args,
                turn_id=turn_id,
                generation_id=generation_id,
            )
        if tool_name == "check_appointment_availability":
            assert isinstance(args, CheckAppointmentAvailabilityInput)
            return await self._handle_check_availability(
                args, turn_id=turn_id, generation_id=generation_id
            )
        if tool_name == "book_appointment":
            assert isinstance(args, BookAppointmentInput)
            return await self._handle_initiate_booking(
                args,
                turn_id=turn_id,
                generation_id=generation_id,
                source_user_transcript=source_user_transcript,
                source_user_turn_id=source_user_turn_id,
            )
        if tool_name == "cancel_appointment":
            assert isinstance(args, CancelAppointmentInput)
            return await self._handle_initiate_cancellation(
                args,
                turn_id=turn_id,
                generation_id=generation_id,
                source_user_transcript=source_user_transcript,
                source_user_turn_id=source_user_turn_id,
            )
        if tool_name in ("search_properties", "get_property_details", "check_property_availability"):
            return await self._handle_real_estate(tool_name, args)
        return {"status": "unauthorized", "message": "Unsupported tool."}

    async def _handle_search_knowledge(
        self,
        args: SearchKnowledgeInput,
        *,
        turn_id: int | str | None = None,
        generation_id: int | None = None,
    ) -> dict[str, Any]:
        if self._retriever is None or not self._has_ready_documents:
            self._log_metric_event(
                "retrieval_completed",
                turn_id=turn_id,
                generation_id=generation_id,
                retrieved_chunk_count=0,
                evidence_status="unavailable",
            )
            return {
                "status": "no_documents",
                "evidence_sufficient": False,
                "evidence": [],
                "sources": [],
                "message": "No uploaded knowledge documents are available for this assistant right now.",
                "summary": "No knowledge documents",
            }
        self._log_metric_event(
            "retrieval_started",
            turn_id=turn_id,
            generation_id=generation_id,
        )
        ret_started = time.perf_counter()
        try:
            retrieval = await self._retriever.retrieve(
                user_id=self._user_id,
                organization_id=self._organization_id,
                agent_id=self._agent_id,
                query=args.query,
            )
        except Exception as exc:
            ret_ms = round((time.perf_counter() - ret_started) * 1000.0, 2)
            self._log_metric_event(
                "retrieval_failed",
                turn_id=turn_id,
                generation_id=generation_id,
                duration_ms=ret_ms,
                exception_type=type(exc).__name__,
                evidence_status="unavailable",
            )
            tid_val = int(turn_id) if isinstance(turn_id, int) or (isinstance(turn_id, str) and turn_id.isdigit()) else None
            fail_event: dict[str, Any] = {
                "type": "knowledge_sources",
                "session_id": self.memory.session_id,
                "evidence_status": "unavailable",
                "source_count": 0,
                "duration_ms": ret_ms,
                "sources": [],
            }
            if tid_val is not None:
                fail_event["turn_id"] = tid_val
            if isinstance(generation_id, int):
                fail_event["generation_id"] = generation_id
                fail_event["source_generation_id"] = generation_id
            await self._emit(fail_event)
            return {
                "status": "failed",
                "evidence_sufficient": False,
                "evidence_status": "unavailable",
                "evidence": [],
                "sources": [],
                "duration_ms": ret_ms,
                "message": "I couldn't check the clinic documents right now.",
                "summary": "Knowledge lookup failed",
            }
        build_started = time.perf_counter()
        ret_ms = round(float(getattr(retrieval, "retrieval_total_ms", 0.0) or (time.perf_counter() - ret_started) * 1000.0), 2)
        chunks = list(getattr(retrieval, "chunks", []) or [])
        evidence_items = []
        sources = []
        seen_sources: set[str] = set()
        for chunk in chunks:
            doc_title = getattr(chunk, "document_title", "") or getattr(chunk, "source_filename", "")
            page_start = getattr(chunk, "page_start", getattr(chunk, "page_number", None))
            text = str(getattr(chunk, "content", "") or "").strip()
            evidence_items.append(
                {
                    "text": text,
                    "source": doc_title,
                    "page": page_start,
                }
            )
            to_ref = getattr(chunk, "to_source_reference", None)
            if callable(to_ref):
                src_ref = to_ref()
                src_key = f"{src_ref.get('document_id')}:{src_ref.get('page_start')}:{src_ref.get('source_id')}"
                if src_ref.get("document_title") and src_key not in seen_sources:
                    seen_sources.add(src_key)
                    sources.append(src_ref)
            else:
                src_key = f"{doc_title}:{page_start}"
                if doc_title and src_key not in seen_sources:
                    seen_sources.add(src_key)
                    sources.append(
                        {
                            "source_id": str(getattr(chunk, "source_label", "") or ""),
                            "document_id": str(getattr(chunk, "document_id", "") or ""),
                            "document_title": doc_title,
                            "page_start": page_start,
                            "page_end": getattr(chunk, "page_end", None),
                            "section_title": getattr(chunk, "section_title", None),
                            "excerpt": text[:240],
                            "chunk_type": str(getattr(chunk, "chunk_type", "text") or "text"),
                            "chunk_index": getattr(chunk, "chunk_index", None),
                            "verified": False,
                        }
                    )

        raw_status = str(getattr(retrieval, "status", "") or "")
        sufficient = bool(evidence_items) and raw_status not in ("insufficient", "unavailable", "skipped")
        evidence_status = (
            raw_status
            if raw_status in ("sufficient", "insufficient", "unavailable", "skipped")
            else ("sufficient" if sufficient else "insufficient")
        )
        tool_result_build_ms = round((time.perf_counter() - build_started) * 1000.0, 2)
        self._log_metric_event(
            "retrieval_completed",
            turn_id=turn_id,
            generation_id=generation_id,
            duration_ms=ret_ms,
            retrieved_chunk_count=len(evidence_items),
            selected_context_count=len(sources),
            evidence_status=evidence_status,
            query_embedding_ms=getattr(retrieval, "query_embedding_ms", 0.0),
            query_embedding_cache_hit=bool(getattr(retrieval, "cache_hit", False)),
            pool_acquire_ms=getattr(retrieval, "pool_acquire_ms", 0.0),
            tx_init_ms=getattr(retrieval, "tx_init_ms", 0.0),
            rls_setup_ms=getattr(retrieval, "rls_setup_ms", 0.0),
            vector_search_ms=getattr(retrieval, "vector_search_ms", 0.0),
            full_text_search_ms=getattr(retrieval, "full_text_search_ms", 0.0),
            tx_cleanup_ms=getattr(retrieval, "tx_cleanup_ms", 0.0),
            fusion_ms=getattr(retrieval, "fusion_ms", 0.0),
            evidence_select_ms=getattr(retrieval, "evidence_select_ms", 0.0),
            tool_result_build_ms=tool_result_build_ms,
            semantic_candidates=getattr(retrieval, "semantic_candidates", 0),
            fts_candidates=getattr(retrieval, "fts_candidates", 0),
            estimated_context_tokens=getattr(retrieval, "estimated_context_tokens", 0),
            degraded_mode=getattr(retrieval, "degraded_mode", None),
        )
        if sources or evidence_status in ("insufficient", "unavailable"):
            tid_val: int | None = None
            if isinstance(turn_id, int):
                tid_val = turn_id
            elif isinstance(turn_id, str) and turn_id.isdigit():
                tid_val = int(turn_id)
            event_payload: dict[str, Any] = {
                "type": "knowledge_sources",
                "session_id": self.memory.session_id,
                "evidence_status": evidence_status,
                "source_count": len(sources),
                "duration_ms": ret_ms,
                "sources": sources,
            }
            if tid_val is not None:
                event_payload["turn_id"] = tid_val
            if isinstance(generation_id, int):
                event_payload["generation_id"] = generation_id
                event_payload["source_generation_id"] = generation_id
            await self._emit(event_payload)
        return {
            "status": "found" if sufficient else "no_relevant_evidence",
            "evidence_sufficient": sufficient,
            "evidence_status": evidence_status,
            "evidence": evidence_items,
            "sources": sources,
            "message": (
                None
                if sufficient
                else "I couldn't verify that from the uploaded clinic documents."
            ),
            "summary": f"{len(evidence_items)} evidence excerpt(s)",
        }

    async def _handle_check_availability(
        self,
        args: CheckAppointmentAvailabilityInput,
        *,
        turn_id: int | str | None = None,
        generation_id: int | None = None,
    ) -> dict[str, Any]:
        av_started = time.perf_counter()
        self._log_metric_event(
            "availability_check_started",
            turn_id=turn_id,
            generation_id=generation_id,
        )
        tz = get_business_tz(self._timezone_name)
        from datetime import datetime as _dt
        business_local_date = _dt.now(tz=tz).date().isoformat()
        raw_date = (args.date or "").strip()
        date_arg_present = bool(raw_date)
        service_filter_present = bool((args.service or "").strip())
        provider_filter_present = bool((args.doctor or "").strip())

        target_date = None
        date_arg_kind = "missing"
        if date_arg_present:
            raw_low = raw_date.lower()
            resolved, err = resolve_local_date(raw_date, tz=tz)
            if err is not None:
                date_arg_kind = "invalid"
                self._log_metric_event(
                    "availability_check_completed",
                    turn_id=turn_id,
                    generation_id=generation_id,
                    duration_ms=round((time.perf_counter() - av_started) * 1000.0, 2),
                    date_argument_present=True,
                    date_argument_kind=date_arg_kind,
                    business_local_date=business_local_date,
                    resolved_date=None,
                    service_filter_present=service_filter_present,
                    provider_filter_present=provider_filter_present,
                    date_filter_applied=False,
                    returned_slot_dates=[],
                    returned_slot_count=0,
                    offered_slot_count=0,
                    constraints_satisfied=False,
                )
                return {
                    "status": "invalid_date",
                    "slots": [],
                    "message": "I couldn't check that date because it is invalid or in the past.",
                    "summary": "Invalid or past date",
                }
            target_date = resolved
            if any(tok in raw_low for tok in ("today", "tomorrow", "tonight", "now", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "mon", "tue", "wed", "thu", "fri", "sat", "sun")):
                date_arg_kind = "relative"
            else:
                date_arg_kind = "absolute"

        slots = await self._simulator.check_availability(
            organization_id=str(self._organization_id),
            agent_id=str(self._agent_id),
            target_date=target_date,
            doctor=args.doctor,
            service=args.service,
            period=args.period,
            tz_name=self._timezone_name,
            limit=3,
        )
        if slots:
            self.memory.record_offered_slots(slots)
        returned_slot_dates = sorted({str(s.get("date")) for s in slots if s.get("date")})
        constraints_satisfied = (
            target_date is None
            or all(s.get("date") == target_date.isoformat() for s in slots)
        )
        self._log_metric_event(
            "availability_check_completed",
            turn_id=turn_id,
            generation_id=generation_id,
            duration_ms=round((time.perf_counter() - av_started) * 1000.0, 2),
            date_argument_present=date_arg_present,
            date_argument_kind=date_arg_kind,
            business_local_date=business_local_date,
            resolved_date=target_date.isoformat() if target_date else None,
            service_filter_present=service_filter_present,
            provider_filter_present=provider_filter_present,
            date_filter_applied=target_date is not None,
            returned_slot_dates=returned_slot_dates,
            returned_slot_count=len(slots),
            offered_slot_count=len(slots),
            constraints_satisfied=constraints_satisfied,
        )
        return {
            "status": "available" if slots else "unavailable",
            "requested_date": target_date.isoformat() if target_date else None,
            "slots": slots,
            "summary": f"{len(slots)} slot(s) found",
        }

    async def _handle_initiate_booking(
        self,
        args: BookAppointmentInput,
        *,
        turn_id: int | str | None = None,
        generation_id: int | None = None,
        source_user_transcript: str | None = None,
        source_user_turn_id: int | str | None = None,
    ) -> dict[str, Any]:
        slot_id = args.slot_id.strip()
        patient_name = args.patient_name.strip()
        decision = args.decision or "propose"

        if decision == "decline":
            pending_cur = self.memory.active_confirmation()
            if pending_cur is None or pending_cur.state != "awaiting_confirmation":
                return {
                    "status": "no_pending_confirmation",
                    "message": "There is no active booking waiting for confirmation.",
                    "summary": "No pending booking",
                }
            if not self._verify_pending_ownership(pending_cur):
                return {"status": "unauthorized", "message": "That request does not belong to this session."}
            self.memory.clear_pending_booking("cancelled")
            return {
                "status": "booking_declined",
                "confirmation": pending_cur.to_public_dict(),
                "message": "Okay, I didn't book that appointment.",
                "summary": "Booking declined by caller",
            }

        if decision == "approve":
            pending_cur = self.memory.active_confirmation()
            if pending_cur is None:
                return {
                    "status": "no_pending_confirmation",
                    "message": "There is no active booking waiting for confirmation.",
                    "summary": "No pending booking",
                }
            if pending_cur.state == "executing":
                return {
                    "status": "already_executing",
                    "message": "That booking is already being processed.",
                    "summary": "Already executing",
                }
            # Exact target match: if material booking details changed, fall through to create a new proposal.
            details_match = (
                pending_cur.slot_id == slot_id
                and normalize_name_for_match(pending_cur.patient_name) == normalize_name_for_match(patient_name)
                and (pending_cur.patient_phone or "") == (args.patient_phone or "").strip()
            )
            if details_match:
                if not pending_cur.is_delivery_verified():
                    if pending_cur.delivery_status == "interrupted":
                        return {
                            "status": "confirmation_required",
                            "reused": True,
                            "replayed": True,
                            "confirmation": pending_cur.to_public_dict(),
                            "confirmation_prompt": pending_cur.summary_prompt(),
                            "summary": f"Replaying approval summary for {pending_cur.patient_name}",
                        }
                    return {
                        "status": "confirmation_not_delivered",
                        "message": "Please let me read the booking summary first before confirming.",
                        "summary": "Summary not delivered",
                    }
                err_status, err_msg = self._validate_consent_evidence(
                    pending_cur,
                    op_label="booking",
                    source_user_transcript=source_user_transcript,
                    source_user_turn_id=source_user_turn_id,
                )
                if err_status is not None:
                    return {
                        "status": err_status,
                        "confirmation": pending_cur.to_public_dict(),
                        "message": err_msg,
                        "summary": err_status,
                    }
                pending_cur.approved_turn_id = str(source_user_turn_id)
                self._log_metric_event(
                    "booking_approval_received",
                    turn_id=turn_id,
                    generation_id=generation_id,
                    confirmation_id=pending_cur.confirmation_id,
                    proposal_revision=pending_cur.proposal_revision,
                    source="semantic_tool_decision",
                )
                return await self.execute_approved_booking(
                    turn_id=turn_id,
                    generation_id=generation_id,
                    require_delivery_verified=True,
                )
        if not patient_name:
            return {
                "status": "invalid_arguments",
                "message": "Please provide the patient's name before booking.",
                "summary": "Missing patient name",
            }
        if _is_placeholder_patient_name(patient_name):
            return {
                "status": "invalid_patient_name",
                "message": "What is the patient's name?",
                "summary": "Placeholder patient name rejected",
            }
        # Provider names must never become patient names.
        norm_patient = normalize_name_for_match(patient_name)
        known_doctors = {
            normalize_name_for_match(d)
            for d, _ in SIMULATOR_PROVIDERS
        } | {
            normalize_name_for_match(s.doctor)
            for s in self.memory.offered_slots.values()
        }
        known_doctors_no_prefix = {
            d.removeprefix("dr ").removeprefix("doctor ").strip()
            for d in known_doctors
        }
        if norm_patient in known_doctors or norm_patient in known_doctors_no_prefix:
            return {
                "status": "invalid_arguments",
                "message": "That looks like a doctor's name. Please tell me the patient's name.",
                "summary": "Provider name rejected as patient",
            }

        # Verify slot_id came from an authorized availability lookup in this session.
        offered = self.memory.get_offered_slot(slot_id)
        if offered is None:
            valid_slots = [
                {
                    "slot_id": s.slot_id,
                    "date": s.date,
                    "start_time": s.start_time,
                    "doctor": s.doctor,
                    "service": s.service,
                }
                for s in self.memory.offered_slots.values()
            ]
            return {
                "status": "slot_not_found",
                "message": (
                    "That slot was not found in the offered slots. Use an exact slot_id from valid_slots "
                    "or call check_appointment_availability first."
                    if valid_slots
                    else "That slot was not returned by an availability check. Please check available slots first."
                ),
                "valid_slots": valid_slots,
                "summary": "Unverified slot_id rejected",
            }

        # Revalidate slot exists, is in the future, and is still available in simulator.
        sim_slot = await self._simulator.get_slot(
            organization_id=str(self._organization_id),
            agent_id=str(self._agent_id),
            slot_id=slot_id,
            tz_name=self._timezone_name,
        )
        if sim_slot is None:
            return {
                "status": "slot_expired",
                "message": "That slot is no longer available. Would you like me to check upcoming openings?",
                "summary": "Slot expired or missing",
            }
        if sim_slot.occupied:
            return {
                "status": "slot_conflict",
                "message": "That slot has already been booked. Would you like me to check another time?",
                "summary": "Slot already booked",
            }

        pending = self.memory.set_pending_booking(
            slot=offered,
            patient_name=patient_name,
            patient_phone=args.patient_phone,
        )
        self._log_metric_event(
            "booking_proposal_reused" if self.memory.last_proposal_reused else "booking_proposal_created",
            turn_id=turn_id,
            generation_id=generation_id,
            confirmation_id=pending.confirmation_id,
            proposal_revision=pending.proposal_revision,
        )
        reused = self.memory.last_proposal_reused
        already_delivered = reused and pending.is_delivery_verified()
        replayed = reused and pending.delivery_status == "interrupted"
        result: dict[str, Any] = {
            "status": "confirmation_required",
            "reused": reused,
            "already_delivered": already_delivered,
            "replayed": replayed,
            "confirmation": pending.to_public_dict(),
            "confirmation_prompt": pending.summary_prompt(),
            "summary": f"Awaiting approval for {pending.patient_name}",
        }
        if already_delivered:
            result["message"] = (
                "That booking is still awaiting your confirmation. "
                "Would you like me to confirm it or change anything?"
            )
        return result

    async def execute_approved_booking(
        self,
        *,
        turn_id: int | str | None = None,
        generation_id: int | None = None,
        require_delivery_verified: bool = True,
    ) -> dict[str, Any]:
        """Execute the pending booking proposal atomically after explicit caller approval."""
        exec_started = time.perf_counter()
        async with self._execution_lock:
            pending = self.memory.active_confirmation()
            if pending is None:
                return {
                    "status": "no_pending_confirmation",
                    "message": "There is no active booking waiting for confirmation.",
                }
            if pending.state == "executing":
                return {
                    "status": "already_executing",
                    "message": "That booking is already being processed.",
                }
            if require_delivery_verified and not pending.is_delivery_verified():
                return {
                    "status": "confirmation_not_delivered",
                    "message": "Please let me read the booking summary first before confirming.",
                }

            pending.state = "executing"
            self._log_metric_event(
                "booking_execution_started",
                turn_id=turn_id,
                generation_id=generation_id,
                confirmation_id=pending.confirmation_id,
                proposal_revision=pending.proposal_revision,
            )
            booking, err = await self._simulator.book_slot(
                organization_id=str(self._organization_id),
                agent_id=str(self._agent_id),
                slot_id=pending.slot_id,
                patient_name=pending.patient_name,
                patient_phone=pending.patient_phone,
                session_id=self.memory.session_id,
                tz_name=self._timezone_name,
            )
            if err is not None or booking is None:
                pending.state = "failed"
                msg_map = {
                    "slot_conflict": "Sorry, that slot was just booked by someone else. Would you like another time?",
                    "slot_expired": "Sorry, that slot has already passed. Would you like me to check upcoming slots?",
                    "slot_not_found": "Sorry, that slot is no longer available.",
                }
                result = {
                    "status": err or "failed",
                    "message": msg_map.get(err or "", "I couldn't complete that booking right now."),
                    "summary": err or "failed",
                }
            else:
                pending.state = "confirmed"
                self.memory.record_session_booking(booking)
                ref = booking["booking_reference"]
                result = {
                    "status": "booked",
                    "booking_reference": ref,
                    "confirmation": pending.to_public_dict(),
                    "booking": booking,
                    "message": format_booking_confirmed_message(
                        booking_reference=ref,
                        service=str(booking["service"]),
                        doctor=str(booking["doctor"]),
                        patient_name=str(booking["patient_name"]),
                        iso_date=str(booking["date"]),
                        start_time=str(booking["start_time"]),
                    ),
                    "summary": f"Booked {ref}",
                }

            exec_ms = round((time.perf_counter() - exec_started) * 1000.0, 2)
            self._log_metric_event(
                "booking_execution_completed" if result.get("status") == "booked" else "booking_execution_failed",
                turn_id=turn_id,
                generation_id=generation_id,
                confirmation_id=pending.confirmation_id,
                proposal_revision=pending.proposal_revision,
                duration_ms=exec_ms,
                status=str(result.get("status") or "unknown"),
            )
            await self._emit_tool_activity(
                tool_name="book_appointment",
                status=str(result.get("status") or "unknown"),
                summary=str(result.get("summary") or ""),
                turn_id=turn_id,
                generation_id=generation_id,
                tool_call_id=f"book_appointment:{pending.confirmation_id}",
                duration_ms=exec_ms,
                result=result,
            )
            return result

    def _resolve_session_booking_for_cancel(self, raw_ref: str) -> Any:
        """Resolve an exact, omitted, or STT-garbled prefix to a unique active session booking."""
        ref = raw_ref.strip().upper()
        if ref:
            exact = self.memory.get_session_booking(ref)
            if exact is not None:
                return exact

        active = [
            rec
            for rec in self.memory.session_bookings.values()
            if rec.status == "confirmed"
        ]
        if not active:
            return None

        if not ref:
            return active[0] if len(active) == 1 else None

        norm_ref = re.sub(r"[^A-Z0-9]", "", ref)
        if not norm_ref:
            return active[0] if len(active) == 1 else None

        # Exact match after stripping spaces/punctuation (e.g. "10 01" or "1001." -> "1001").
        norm_matches = [
            rec
            for rec in active
            if re.sub(r"[^A-Z0-9]", "", rec.booking_reference.upper()) == norm_ref
        ]
        if len(norm_matches) == 1:
            return norm_matches[0]

        # Normalized alphanumeric prefix match handles legacy STT truncation like "AVA58" -> "AV-A58430".
        if not norm_ref.isdigit():
            prefix_matches = [
                rec
                for rec in active
                if re.sub(r"[^A-Z0-9]", "", rec.booking_reference.upper()).startswith(norm_ref)
            ]
            if len(prefix_matches) == 1:
                return prefix_matches[0]
        return None

    async def _handle_initiate_cancellation(
        self,
        args: CancelAppointmentInput,
        *,
        turn_id: int | str | None = None,
        generation_id: int | None = None,
        source_user_transcript: str | None = None,
        source_user_turn_id: int | str | None = None,
    ) -> dict[str, Any]:
        ref = (args.booking_reference or "").strip().upper()
        decision = args.decision or "propose"

        if decision == "decline":
            pending_cur = self.memory.active_cancellation()
            if pending_cur is None or pending_cur.state != "awaiting_confirmation":
                return {
                    "status": "no_pending_cancellation",
                    "message": "There is no active cancellation waiting for confirmation.",
                    "summary": "No pending cancellation",
                }
            if not self._verify_pending_ownership(pending_cur):
                return {"status": "unauthorized", "message": "That request does not belong to this session."}
            self.memory.clear_pending_cancellation("cancelled")
            return {
                "status": "cancellation_declined",
                "booking_reference": pending_cur.booking_reference,
                "confirmation": pending_cur.to_public_dict(),
                "message": "Okay, I'll keep that appointment.",
                "summary": f"Kept appointment {pending_cur.booking_reference}",
            }

        if decision == "approve":
            pending_cur = self.memory.active_cancellation()
            if pending_cur is None:
                return {
                    "status": "no_pending_cancellation",
                    "message": "There is no active cancellation waiting for confirmation.",
                    "summary": "No pending cancellation",
                }
            if pending_cur.state == "executing":
                return {
                    "status": "already_executing",
                    "message": "That cancellation is already being processed.",
                    "summary": "Already executing",
                }
            resolved_for_approve = self._resolve_session_booking_for_cancel(ref) if ref else None
            target_matches = (
                not ref
                or pending_cur.booking_reference == ref
                or (
                    resolved_for_approve is not None
                    and resolved_for_approve.booking_reference == pending_cur.booking_reference
                )
            )
            if not target_matches:
                return {
                    "status": "consent_unverified",
                    "confirmation": pending_cur.to_public_dict(),
                    "message": "I want to make sure we cancel the right appointment. Which booking would you like to cancel?",
                    "summary": "Cancellation target mismatch",
                }
            ref = pending_cur.booking_reference
            if not pending_cur.is_delivery_verified():
                if pending_cur.delivery_status == "interrupted":
                    confirmed_count = sum(
                        1 for r in self.memory.session_bookings.values() if r.status == "confirmed"
                    )
                    return {
                        "status": "cancellation_confirmation_required",
                        "reused": True,
                        "replayed": True,
                        "confirmation": pending_cur.to_public_dict(),
                        "confirmation_prompt": pending_cur.summary_prompt(
                            include_reference=confirmed_count > 1
                        ),
                        "summary": f"Replaying cancellation summary for {ref}",
                    }
                return {
                    "status": "confirmation_not_delivered",
                    "message": "Please let me read the cancellation summary first before confirming.",
                    "summary": "Summary not delivered",
                }
            err_status, err_msg = self._validate_consent_evidence(
                pending_cur,
                op_label="cancellation",
                source_user_transcript=source_user_transcript,
                source_user_turn_id=source_user_turn_id,
            )
            if err_status is not None:
                return {
                    "status": err_status,
                    "confirmation": pending_cur.to_public_dict(),
                    "message": err_msg,
                    "summary": err_status,
                }
            pending_cur.approved_turn_id = str(source_user_turn_id)
            self._log_metric_event(
                "cancellation_approval_received",
                turn_id=turn_id,
                generation_id=generation_id,
                confirmation_id=pending_cur.confirmation_id,
                proposal_revision=pending_cur.proposal_revision,
                source="semantic_tool_decision",
            )
            return await self.execute_approved_cancellation(
                turn_id=turn_id,
                generation_id=generation_id,
                require_delivery_verified=True,
            )
        booking = self._resolve_session_booking_for_cancel(ref)
        if booking is None:
            return {
                "status": "unauthorized_target",
                "message": "I can only cancel appointments that were booked during this call.",
                "summary": "Cross-session or unknown booking rejected",
            }
        ref = booking.booking_reference
        if booking.status == "cancelled":
            return {
                "status": "already_cancelled",
                "message": f"Appointment {ref} has already been cancelled.",
                "summary": "Already cancelled",
            }
        pending = self.memory.set_pending_cancellation(booking=booking, reason=args.reason)
        self._log_metric_event(
            "cancellation_proposal_created",
            turn_id=turn_id,
            generation_id=generation_id,
            confirmation_id=pending.confirmation_id,
            proposal_revision=pending.proposal_revision,
            reused=self.memory.last_cancel_reused,
        )
        confirmed_count = sum(
            1 for r in self.memory.session_bookings.values() if r.status == "confirmed"
        )
        reused = self.memory.last_cancel_reused
        already_delivered = reused and pending.is_delivery_verified()
        replayed = reused and pending.delivery_status == "interrupted"
        result: dict[str, Any] = {
            "status": "cancellation_confirmation_required",
            "reused": reused,
            "already_delivered": already_delivered,
            "replayed": replayed,
            "confirmation": pending.to_public_dict(),
            "confirmation_prompt": pending.summary_prompt(
                include_reference=confirmed_count > 1
            ),
            "summary": f"Awaiting cancellation approval for {ref}",
        }
        if already_delivered:
            result["message"] = (
                "That cancellation is still awaiting your confirmation. "
                "Would you like me to confirm it or keep the appointment?"
            )
        return result

    async def execute_approved_cancellation(
        self,
        *,
        turn_id: int | str | None = None,
        generation_id: int | None = None,
        require_delivery_verified: bool = True,
    ) -> dict[str, Any]:
        """Execute the pending cancellation proposal atomically after explicit caller approval."""
        exec_started = time.perf_counter()
        async with self._execution_lock:
            pending = self.memory.active_cancellation()
            if pending is None:
                return {
                    "status": "no_pending_cancellation",
                    "message": "There is no active cancellation waiting for confirmation.",
                }
            if pending.state == "executing":
                return {
                    "status": "already_executing",
                    "message": "That cancellation is already being processed.",
                }
            if require_delivery_verified and not pending.is_delivery_verified():
                return {
                    "status": "confirmation_not_delivered",
                    "message": "Please let me read the cancellation summary first before confirming.",
                }

            pending.state = "executing"
            self._log_metric_event(
                "cancellation_execution_started",
                turn_id=turn_id,
                generation_id=generation_id,
                confirmation_id=pending.confirmation_id,
                proposal_revision=pending.proposal_revision,
            )
            cancelled, err = await self._simulator.cancel_booking(
                organization_id=str(self._organization_id),
                agent_id=str(self._agent_id),
                booking_reference=pending.booking_reference,
                session_id=self.memory.session_id,
                tz_name=self._timezone_name,
            )
            if err is not None or cancelled is None:
                pending.state = "failed"
                msg_map = {
                    "unauthorized_target": "I can only cancel appointments created during this call.",
                    "already_cancelled": f"Appointment {pending.booking_reference} was already cancelled.",
                    "booking_not_found": "I couldn't find that appointment to cancel.",
                    "booking_expired": "That appointment has already started or passed and cannot be cancelled.",
                }
                result = {
                    "status": err or "failed",
                    "message": msg_map.get(err or "", "I couldn't cancel that appointment right now."),
                    "summary": err or "failed",
                }
            else:
                pending.state = "confirmed"
                rec = self.memory.get_session_booking(pending.booking_reference)
                if rec is not None:
                    rec.status = "cancelled"
                ref = pending.booking_reference
                result = {
                    "status": "cancelled",
                    "booking_reference": ref,
                    "confirmation": pending.to_public_dict(),
                    "booking": cancelled,
                    "message": format_cancellation_confirmed_message(booking_reference=ref),
                    "summary": f"Cancelled {ref}",
                }

            exec_ms = round((time.perf_counter() - exec_started) * 1000.0, 2)
            self._log_metric_event(
                "cancellation_execution_completed" if result.get("status") == "cancelled" else "cancellation_execution_failed",
                turn_id=turn_id,
                generation_id=generation_id,
                confirmation_id=pending.confirmation_id,
                proposal_revision=pending.proposal_revision,
                duration_ms=exec_ms,
                status=str(result.get("status") or "unknown"),
            )
            await self._emit_tool_activity(
                tool_name="cancel_appointment",
                status=str(result.get("status") or "unknown"),
                summary=str(result.get("summary") or ""),
                turn_id=turn_id,
                generation_id=generation_id,
                tool_call_id=f"cancel_appointment:{pending.confirmation_id}",
                duration_ms=exec_ms,
                result=result,
            )
            return result

    async def _handle_real_estate(self, tool_name: str, args: Any) -> dict[str, Any]:
        if self._db is None or not self._db.is_configured:
            return {
                "status": "failed",
                "message": "Property database is not configured right now.",
            }
        async with self._db.tenant_session() as session:
            if tool_name == "search_properties":
                assert isinstance(args, SearchPropertiesInput)
                return await search_properties(
                    session,
                    user_id=self._user_id,
                    organization_id=self._organization_id,
                    agent_id=self._agent_id,
                    args=args,
                    memory=self.memory,
                )
            assert isinstance(args, PropertyReferenceInput)
            if tool_name == "get_property_details":
                return await get_property_details(
                    session,
                    user_id=self._user_id,
                    organization_id=self._organization_id,
                    agent_id=self._agent_id,
                    args=args,
                    memory=self.memory,
                )
            return await check_property_availability(
                session,
                user_id=self._user_id,
                organization_id=self._organization_id,
                agent_id=self._agent_id,
                args=args,
                memory=self.memory,
            )
