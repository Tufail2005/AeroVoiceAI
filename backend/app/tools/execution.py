"""Authorized tool execution coordinator with validation, limits, metrics, and UI events."""

import asyncio
import json
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import ValidationError
from sqlalchemy import select

from app.db.models import Agent, AgentTool
from app.db.session import DatabaseManager, set_transaction_identity_and_agent
from app.tools.confirmation import SessionToolMemory
from app.tools.dental import (
    book_appointment_transactional,
    cancel_appointment_transactional,
    check_appointment_availability,
    lookup_appointment_by_id,
    lookup_booking_by_idempotency_key,
    prepare_appointment_booking,
    prepare_appointment_cancellation,
    resolve_local_prepare_booking,
)
from app.tools.real_estate import (
    check_property_availability,
    get_property_details,
    search_properties,
)
from app.tools.registry import TOOL_REGISTRY
from app.tools.schemas import (
    CancelAppointmentInput,
    CheckAppointmentAvailabilityInput,
    PrepareAppointmentBookingInput,
    PropertyReferenceInput,
    SearchPropertiesInput,
)
from app.voice.metrics import SessionMetrics

logger = logging.getLogger(__name__)

MAX_TOOL_RESULT_CHARS = 3000

EventEmitter = Callable[[dict[str, Any]], Awaitable[None]]


def _safe_json(payload: dict[str, Any]) -> str:
    text = json.dumps(payload, default=str, ensure_ascii=False)
    if len(text) <= MAX_TOOL_RESULT_CHARS:
        return text
    return json.dumps(
        {
            "status": payload.get("status", "ok"),
            "summary": payload.get("summary", "Result truncated"),
            "message": "Too many details returned. Please narrow your request.",
        }
    )


class ToolExecutor:
    """Per-session authorized business tool executor."""

    def __init__(
        self,
        *,
        db: DatabaseManager,
        user_id: uuid.UUID,
        organization_id: uuid.UUID,
        agent_id: uuid.UUID,
        enabled_tools: set[str],
        memory: SessionToolMemory,
        metrics: SessionMetrics,
        timezone_name: str = "Asia/Kolkata",
        max_calls_per_turn: int = 3,
        tool_timeout_seconds: float = 6.0,
        emit_event: EventEmitter | None = None,
    ) -> None:
        self._db = db
        self._user_id = user_id
        self._organization_id = organization_id
        self._agent_id = agent_id
        self._enabled_tools = set(enabled_tools)
        self._memory = memory
        self._metrics = metrics
        self._timezone_name = timezone_name
        self._memory.default_timezone = timezone_name
        self._max_calls_per_turn = max_calls_per_turn
        self._tool_timeout_seconds = tool_timeout_seconds
        self._emit_event = emit_event
        self._calls_by_turn: dict[int, int] = {}
        self._seen_tool_calls: set[str] = set()
        # Same-turn deduplication cache for identical read-only tool calls ONLY.
        # Never persists or serves results across independent turns.
        self._turn_readonly_cache_turn_id: int | None = None
        self._turn_readonly_cache: dict[tuple[str, str], dict[str, Any]] = {}
        # Owned durable booking & cancellation transaction tasks so assistant speech
        # interruptions never cancel an already-authorized DB write.
        self._active_booking_tasks: dict[str, asyncio.Task[dict[str, Any]]] = {}
        self._active_cancellation_tasks: dict[str, asyncio.Task[dict[str, Any]]] = {}

    @property
    def active_booking_count(self) -> int:
        return sum(1 for t in self._active_booking_tasks.values() if not t.done())

    @property
    def active_cancellation_count(self) -> int:
        return sum(1 for t in self._active_cancellation_tasks.values() if not t.done())

    async def wait_for_pending_bookings(self, *, timeout_seconds: float = 10.0) -> None:
        """Await any in-flight durable booking/cancellation transactions during session cleanup."""
        pending = [
            t
            for t in (
                *self._active_booking_tasks.values(),
                *self._active_cancellation_tasks.values(),
            )
            if not t.done()
        ]
        if not pending:
            self._active_booking_tasks.clear()
            self._active_cancellation_tasks.clear()
            return
        try:
            _done, not_done = await asyncio.wait(pending, timeout=timeout_seconds)
            if not_done:
                logger.warning(
                    "booking_cleanup_timeout",
                    extra={
                        "session_id": self._metrics.session_id,
                        "pending_count": len(not_done),
                        "timeout_seconds": timeout_seconds,
                    },
                )
        finally:
            self._active_booking_tasks = {
                k: t for k, t in self._active_booking_tasks.items() if not t.done()
            }
            self._active_cancellation_tasks = {
                k: t for k, t in self._active_cancellation_tasks.items() if not t.done()
            }

    @property
    def enabled_tools(self) -> set[str]:
        return set(self._enabled_tools)

    @property
    def memory(self) -> SessionToolMemory:
        return self._memory

    async def _emit(self, payload: dict[str, Any]) -> None:
        if self._emit_event is not None:
            try:
                await self._emit_event(payload)
            except Exception:
                pass

    async def _authorize_in_transaction(self, session: Any, tool_name: str) -> bool:
        """Recheck Agent.is_active and AgentTool.enabled in ONE SQL query inside the tool TX."""
        await set_transaction_identity_and_agent(
            session, self._user_id, self._agent_id
        )
        enabled = (
            await session.execute(
                select(AgentTool.enabled)
                .join(Agent, Agent.id == AgentTool.agent_id)
                .where(
                    Agent.id == self._agent_id,
                    Agent.organization_id == self._organization_id,
                    Agent.is_active.is_(True),
                    AgentTool.organization_id == self._organization_id,
                    AgentTool.agent_id == self._agent_id,
                    AgentTool.tool_name == tool_name,
                )
            )
        ).scalar_one_or_none()
        return enabled is True

    async def execute_llm_tool(
        self,
        *,
        tool_name: str,
        tool_call_id: str,
        raw_arguments: dict[str, Any] | Any,
        turn_id: int,
        generation_id: int,
        bypass_turn_policy: bool = False,
    ) -> dict[str, Any]:
        """Validate, authorize, execute, and record one LLM-invoked read/prepare tool."""
        started_at = time.perf_counter()
        spec = TOOL_REGISTRY.get(tool_name)
        display_name = spec.display_name if spec else "Business action"

        # M7.4.3.6: Enforce authoritative per-turn tool execution policy at the execution boundary.
        active_policy = getattr(self._memory, "active_tool_policy", None)
        active_allowed = getattr(self._memory, "active_allowed_tools", None)
        if not bypass_turn_policy:
            if active_policy == "FORBIDDEN":
                self._metrics.log_event(
                    "unauthorized_tool_request_blocked",
                    turn_id=turn_id,
                    generation_id=generation_id,
                    tool_name=tool_name,
                    tool_execution_policy=active_policy,
                    tool_policy_enforced=True,
                    reason="policy_forbidden",
                )
                return {
                    "status": "policy_blocked",
                    "message": "I don't need to look that up right now.",
                    "summary": "Blocked by tool policy",
                }
            if active_allowed and tool_name not in active_allowed:
                self._metrics.log_event(
                    "unauthorized_tool_request_blocked",
                    turn_id=turn_id,
                    generation_id=generation_id,
                    tool_name=tool_name,
                    tool_execution_policy=active_policy,
                    tool_policy_enforced=True,
                    reason="tool_not_in_allowed_scope",
                )
                return {
                    "status": "policy_blocked",
                    "message": "That action isn't allowed for this request.",
                    "summary": "Blocked by tool scope",
                }

        if spec is None or not spec.llm_callable:
            self._metrics.log_event(
                "tool_authorization_failed",
                turn_id=turn_id,
                generation_id=generation_id,
                tool_name=tool_name,
                reason="unknown_or_disallowed_tool",
            )
            return {
                "status": "unauthorized",
                "message": "That action is not available for this assistant.",
                "summary": "Unavailable action",
            }

        if tool_name not in self._enabled_tools:
            self._metrics.log_event(
                "tool_authorization_failed",
                turn_id=turn_id,
                generation_id=generation_id,
                tool_name=tool_name,
                reason="tool_disabled",
            )
            return {
                "status": "unauthorized",
                "message": "That action is not enabled for this assistant.",
                "summary": "Action disabled",
            }

        if tool_call_id in self._seen_tool_calls:
            return {
                "status": "duplicate_suppressed",
                "message": "That request was already processed.",
                "summary": "Duplicate skipped",
            }
        self._seen_tool_calls.add(tool_call_id)
        if len(self._seen_tool_calls) > 100:
            self._seen_tool_calls.clear()

        count = self._calls_by_turn.get(turn_id, 0)
        if count >= self._max_calls_per_turn:
            self._metrics.log_event(
                "tool_execution_failed",
                turn_id=turn_id,
                generation_id=generation_id,
                tool_name=tool_name,
                reason="turn_limit_exceeded",
            )
            return {
                "status": "limit_exceeded",
                "message": "I've reached the action limit for this turn. Please ask again.",
                "summary": "Action limit reached",
            }
        self._calls_by_turn[turn_id] = count + 1

        if not isinstance(raw_arguments, dict):
            self._metrics.log_event(
                "tool_execution_failed",
                turn_id=turn_id,
                generation_id=generation_id,
                tool_name=tool_name,
                reason="invalid_arguments_type",
            )
            return {
                "status": "invalid_arguments",
                "message": "I couldn't process those details. Could you repeat that?",
                "summary": "Invalid input",
            }

        # Preserve established session date when a read-only availability query omits date_text.
        if (
            tool_name == "check_appointment_availability"
            and isinstance(raw_arguments, dict)
            and self._memory.active_workflow == "appointment_booking"
            and self._memory.requested_date
            and not str(raw_arguments.get("date_text") or "").strip()
        ):
            raw_arguments = dict(raw_arguments)
            raw_arguments["date_text"] = self._memory.requested_date

        try:
            parsed = spec.input_model.model_validate(raw_arguments)
        except ValidationError:
            self._metrics.log_event(
                "tool_execution_failed",
                turn_id=turn_id,
                generation_id=generation_id,
                tool_name=tool_name,
                reason="schema_validation_failed",
            )
            return {
                "status": "invalid_arguments",
                "message": "Some details were missing or invalid. Could you clarify?",
                "summary": "Validation failed",
            }

        # Deduplicate identical read-only calls strictly within the SAME turn.
        readonly_cache_key: tuple[str, str] | None = None
        if spec.classification == "read_only":
            if self._turn_readonly_cache_turn_id != turn_id:
                self._turn_readonly_cache_turn_id = turn_id
                self._turn_readonly_cache.clear()
            canonical_args = json.dumps(parsed.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
            readonly_cache_key = (tool_name, canonical_args)
            cached = self._turn_readonly_cache.get(readonly_cache_key)
            if cached is not None:
                self._metrics.log_event(
                    "tool_duplicate_suppressed_same_turn",
                    turn_id=turn_id,
                    generation_id=generation_id,
                    tool_name=tool_name,
                    tool_call_id=tool_call_id,
                )
                return dict(cached)

        # Resolve purely local slot-clarification cases before paying a remote DB auth round trip.
        # Full server-side DB authorization is ALWAYS preserved for availability lookups,
        # live slot verification, and booking writes.
        if tool_name == "prepare_appointment_booking" and isinstance(
            parsed, PrepareAppointmentBookingInput
        ) and not (parsed.date_text and parsed.preferred_time and parsed.slot_option is None):
            _local_slot, local_clarification = resolve_local_prepare_booking(parsed, self._memory)
            if local_clarification is not None:
                self._memory.workflow_resolution_source = "local"
                duration_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
                self._metrics.log_event(
                    "tool_execution_completed",
                    turn_id=turn_id,
                    generation_id=generation_id,
                    tool_name=tool_name,
                    tool_call_id=tool_call_id,
                    result_status=local_clarification.get("status"),
                    workflow_resolution_source="local",
                    clarification_attempt_count=local_clarification.get("clarification_attempts"),
                    duration_ms=duration_ms,
                    tool_auth_ms=0.0,
                    tool_db_ms=0.0,
                )
                if local_clarification.get("status") == "missing_customer_name":
                    id_src = local_clarification.get("patient_identity_source", "unknown")
                    id_ver = bool(local_clarification.get("patient_identity_verified", False))
                    if local_clarification.get("rejected_unverified_identity"):
                        self._metrics.log_event(
                            "unsupported_patient_identity_rejected",
                            turn_id=turn_id,
                            generation_id=generation_id,
                            tool_name=tool_name,
                            patient_identity_source=id_src,
                            patient_identity_verified=id_ver,
                            reason=local_clarification.get("identity_rejection_reason"),
                        )
                    self._metrics.log_event(
                        "missing_patient_name_prompted",
                        turn_id=turn_id,
                        generation_id=generation_id,
                        tool_name=tool_name,
                        patient_identity_source=id_src,
                        patient_identity_verified=id_ver,
                    )
                if local_clarification.get("status") == "slot_date_mismatch":
                    self._metrics.log_event(
                        "slot_date_mismatch",
                        turn_id=turn_id,
                        generation_id=generation_id,
                        tool_name=tool_name,
                        selection_snapshot_revision=self._memory.availability_snapshot_revision,
                        requested_date=local_clarification.get("requested_date"),
                        slot_date=local_clarification.get("slot_date"),
                    )
                    self._metrics.log_event(
                        "proposal_validation_failed",
                        turn_id=turn_id,
                        generation_id=generation_id,
                        tool_name=tool_name,
                        reason="slot_date_mismatch",
                    )
                if local_clarification.get("status") == "clarification_needed":
                    self._metrics.log_event(
                        "workflow_transition",
                        turn_id=turn_id,
                        generation_id=generation_id,
                        previous_workflow_state=self._memory.last_transition[0] if self._memory.last_transition else self._memory.workflow_state,
                        next_workflow_state=self._memory.workflow_state,
                        selection_snapshot_revision=self._memory.availability_snapshot_revision,
                        missing_required_fields=self._memory.missing_required_fields(),
                        clarification_reason=local_clarification.get("clarification_reason"),
                    )
                return local_clarification

        self._metrics.log_event(
            "tool_arguments_validated",
            turn_id=turn_id,
            generation_id=generation_id,
            tool_name=tool_name,
            tool_call_id=tool_call_id,
        )

        if not self._db.is_configured:
            return {
                "status": "unauthorized",
                "message": "That action is not currently available.",
                "summary": "Database unconfigured",
            }

        # Execute authorization check and read/prepare tool inside ONE short-lived DB transaction.
        auth_ms: float | None = None
        db_ms: float | None = None
        try:
            async def _run_authorized() -> tuple[bool, dict[str, Any]]:
                nonlocal auth_ms, db_ms
                factory = self._db.session_factory()
                async with factory() as session:
                    async with session.begin():
                        t_auth = time.perf_counter()
                        still_enabled = await self._authorize_in_transaction(session, tool_name)
                        auth_ms = round((time.perf_counter() - t_auth) * 1000.0, 2)
                        if not still_enabled:
                            return False, {}
                        self._metrics.log_event(
                            "tool_execution_started",
                            turn_id=turn_id,
                            generation_id=generation_id,
                            tool_name=tool_name,
                            tool_call_id=tool_call_id,
                        )
                        await self._emit(
                            {
                                "type": "tool_started",
                                "session_id": self._metrics.session_id,
                                "turn_id": turn_id,
                                "generation_id": generation_id,
                                "tool_call_id": tool_call_id,
                                "tool_display_name": display_name,
                                "status": "running",
                            }
                        )
                        t_db = time.perf_counter()
                        res = await self._dispatch_read_or_prepare_in_session(
                            session, tool_name, parsed, turn_id=turn_id
                        )
                        db_ms = round((time.perf_counter() - t_db) * 1000.0, 2)
                        return True, res

            still_enabled, result = await asyncio.wait_for(
                _run_authorized(),
                timeout=min(spec.timeout_seconds, self._tool_timeout_seconds),
            )
        except asyncio.CancelledError:
            self._metrics.log_event(
                "tool_execution_cancelled",
                turn_id=turn_id,
                generation_id=generation_id,
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                duration_ms=round((time.perf_counter() - started_at) * 1000.0, 2),
            )
            raise
        except TimeoutError:
            duration_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
            self._metrics.log_event(
                "tool_execution_failed",
                turn_id=turn_id,
                generation_id=generation_id,
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                reason="timeout",
                duration_ms=duration_ms,
                tool_auth_ms=auth_ms,
                tool_db_ms=db_ms,
            )
            await self._emit(
                {
                    "type": "tool_failed",
                    "session_id": self._metrics.session_id,
                    "turn_id": turn_id,
                    "generation_id": generation_id,
                    "tool_call_id": tool_call_id,
                    "tool_display_name": display_name,
                    "status": "failed",
                    "summary": "Timed out",
                    "duration_ms": duration_ms,
                }
            )
            return {
                "status": "unavailable",
                "message": "I couldn't check that right now. Would you like me to try again?",
                "summary": "Timed out",
            }
        except Exception as exc:
            duration_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
            self._metrics.log_event(
                "tool_execution_failed",
                turn_id=turn_id,
                generation_id=generation_id,
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                exception_type=type(exc).__name__,
                duration_ms=duration_ms,
                tool_auth_ms=auth_ms,
                tool_db_ms=db_ms,
            )
            await self._emit(
                {
                    "type": "tool_failed",
                    "session_id": self._metrics.session_id,
                    "turn_id": turn_id,
                    "generation_id": generation_id,
                    "tool_call_id": tool_call_id,
                    "tool_display_name": display_name,
                    "status": "failed",
                    "summary": "Lookup failed",
                    "duration_ms": duration_ms,
                }
            )
            return {
                "status": "unavailable",
                "message": "I couldn't verify that information right now. Would you like me to try again?",
                "summary": "Lookup failed",
            }

        if not still_enabled:
            self._enabled_tools.discard(tool_name)
            duration_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
            self._metrics.log_event(
                "tool_authorization_failed",
                turn_id=turn_id,
                generation_id=generation_id,
                tool_name=tool_name,
                reason="disabled_mid_session",
                tool_auth_ms=auth_ms,
                duration_ms=duration_ms,
            )
            await self._emit(
                {
                    "type": "tool_failed",
                    "session_id": self._metrics.session_id,
                    "turn_id": turn_id,
                    "generation_id": generation_id,
                    "tool_call_id": tool_call_id,
                    "tool_display_name": display_name,
                    "status": "failed",
                    "summary": "Action disabled",
                    "duration_ms": duration_ms,
                }
            )
            return {
                "status": "unauthorized",
                "message": "That action is no longer enabled for this assistant.",
                "summary": "Action disabled",
            }

        duration_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
        if readonly_cache_key is not None and result.get("status") in (
            "available",
            "nearby_alternatives",
            "unavailable",
            "found",
            "no_results",
        ):
            self._turn_readonly_cache[readonly_cache_key] = dict(result)
        self._metrics.log_event(
            "tool_execution_completed",
            turn_id=turn_id,
            generation_id=generation_id,
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            result_status=result.get("status"),
            duration_ms=duration_ms,
            tool_auth_ms=auth_ms,
            tool_db_ms=db_ms,
        )

        event_type = (
            "confirmation_required"
            if result.get("status")
            in ("confirmation_required", "cancellation_confirmation_required")
            else "tool_completed"
        )
        event_payload: dict[str, Any] = {
            "type": event_type,
            "session_id": self._metrics.session_id,
            "turn_id": turn_id,
            "generation_id": generation_id,
            "tool_call_id": tool_call_id,
            "tool_display_name": display_name,
            "status": result.get("status", "completed"),
            "duration_ms": duration_ms,
            "summary": str(result.get("summary", "Completed")),
        }
        if result.get("status") == "confirmation_required":
            conf_obj = result.get("confirmation") or {}
            self._metrics.log_event(
                "booking_proposal_created",
                turn_id=turn_id,
                generation_id=generation_id,
                confirmation_id=conf_obj.get("confirmation_id"),
                proposal_revision=conf_obj.get("proposal_revision"),
            )
            self._metrics.log_event(
                "booking_approval_requested",
                turn_id=turn_id,
                generation_id=generation_id,
                confirmation_id=conf_obj.get("confirmation_id"),
            )
            event_payload["confirmation"] = conf_obj
        elif result.get("status") == "cancellation_confirmation_required":
            conf_obj = result.get("confirmation") or {}
            self._metrics.log_event(
                "cancellation_approval_requested",
                turn_id=turn_id,
                generation_id=generation_id,
                confirmation_id=conf_obj.get("confirmation_id"),
                proposal_revision=conf_obj.get("proposal_revision"),
            )
            event_payload["confirmation"] = conf_obj
        elif result.get("status") == "service_clarification":
            self._metrics.log_event(
                "booking_service_mismatch_detected",
                turn_id=turn_id,
                generation_id=generation_id,
                mismatch_reason=result.get("mismatch_reason"),
            )
            self._metrics.log_event(
                "booking_service_clarification_requested",
                turn_id=turn_id,
                generation_id=generation_id,
            )
        await self._emit(event_payload)
        return result

    async def _dispatch_read_or_prepare_in_session(
        self,
        session: Any,
        tool_name: str,
        parsed: Any,
        *,
        turn_id: int,
    ) -> dict[str, Any]:
        if tool_name == "check_appointment_availability":
            assert isinstance(parsed, CheckAppointmentAvailabilityInput)
            return await check_appointment_availability(
                session,
                user_id=self._user_id,
                organization_id=self._organization_id,
                agent_id=self._agent_id,
                args=parsed,
                memory=self._memory,
                timezone_name=self._timezone_name,
                set_identity=False,
            )
        if tool_name == "prepare_appointment_booking":
            assert isinstance(parsed, PrepareAppointmentBookingInput)
            return await prepare_appointment_booking(
                session,
                user_id=self._user_id,
                organization_id=self._organization_id,
                agent_id=self._agent_id,
                turn_id=turn_id,
                args=parsed,
                memory=self._memory,
                timezone_name=self._timezone_name,
                set_identity=False,
            )
        if tool_name == "cancel_appointment":
            assert isinstance(parsed, CancelAppointmentInput)
            return await prepare_appointment_cancellation(
                session,
                user_id=self._user_id,
                organization_id=self._organization_id,
                agent_id=self._agent_id,
                turn_id=turn_id,
                args=parsed,
                memory=self._memory,
                timezone_name=self._timezone_name,
                set_identity=False,
            )
        if tool_name == "search_properties":
            assert isinstance(parsed, SearchPropertiesInput)
            return await search_properties(
                session,
                user_id=self._user_id,
                organization_id=self._organization_id,
                agent_id=self._agent_id,
                args=parsed,
                memory=self._memory,
                set_identity=False,
            )
        if tool_name == "get_property_details":
            assert isinstance(parsed, PropertyReferenceInput)
            return await get_property_details(
                session,
                user_id=self._user_id,
                organization_id=self._organization_id,
                agent_id=self._agent_id,
                args=parsed,
                memory=self._memory,
                set_identity=False,
            )
        if tool_name == "check_property_availability":
            assert isinstance(parsed, PropertyReferenceInput)
            return await check_property_availability(
                session,
                user_id=self._user_id,
                organization_id=self._organization_id,
                agent_id=self._agent_id,
                args=parsed,
                memory=self._memory,
                set_identity=False,
            )
        return {"status": "unauthorized", "message": "Unsupported tool.", "summary": "Unsupported"}

    async def execute_confirmed_booking(
        self,
        *,
        turn_id: int,
        generation_id: int,
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        """Execute the server-authorized transactional booking for the active confirmation.

        Called ONLY by deterministic server-owned confirmation handling—never by the LLM.
        The durable write runs in a session-owned task so assistant speech interruption
        never cancels an in-flight PostgreSQL commit.
        """
        started_at = time.perf_counter()
        confirmation = self._memory.active_confirmation()
        if confirmation is None:
            return {
                "status": "no_pending_confirmation",
                "message": "There isn't a pending appointment waiting to be confirmed.",
                "summary": "No pending booking",
            }
        if (
            confirmation.session_id != self._memory.session_id
            or confirmation.user_id != str(self._user_id)
            or confirmation.organization_id != str(self._organization_id)
            or confirmation.agent_id != str(self._agent_id)
        ):
            return {
                "status": "authorization_failed",
                "message": "That booking confirmation is not valid for this session.",
                "summary": "Confirmation scope mismatch",
            }
        if confirmation.confirmation_id in self._active_booking_tasks:
            existing_task = self._active_booking_tasks[confirmation.confirmation_id]
            if not existing_task.done():
                self._metrics.log_event(
                    "booking_confirmation_rejected",
                    turn_id=turn_id,
                    generation_id=generation_id,
                    confirmation_id=confirmation.confirmation_id,
                    proposal_revision=confirmation.proposal_revision,
                    reason="already_executing",
                )
                return {
                    "status": "already_executing",
                    "message": "Your appointment booking is already being processed.",
                    "summary": "Booking in progress",
                }
        eligible, reason = confirmation.can_confirm(expected_revision=expected_revision)
        if not eligible:
            self._metrics.log_event(
                "booking_confirmation_rejected",
                turn_id=turn_id,
                generation_id=generation_id,
                confirmation_id=confirmation.confirmation_id,
                proposal_revision=confirmation.proposal_revision,
                reason=reason,
            )
            if reason == "already_executing":
                return {
                    "status": "already_executing",
                    "message": "Your appointment booking is already being processed.",
                    "summary": "Booking in progress",
                }
            if reason == "stale_proposal_revision":
                return {
                    "status": "stale_proposal_revision",
                    "message": "Those appointment details changed. Please confirm the updated summary first.",
                    "summary": "Proposal revision changed",
                }
            if reason == "unresolved_patient":
                return {
                    "status": "unresolved_patient",
                    "message": "Before I book that, what is the patient's name?",
                    "summary": "Patient name required",
                }
            return {
                "status": "confirmation_not_delivered",
                "message": "Please wait while I read back the appointment details before confirming.",
                "summary": "Summary not yet delivered",
            }

        confirmation.state = "executing"
        self._metrics.log_event(
            "booking_transaction_started",
            turn_id=turn_id,
            generation_id=generation_id,
            confirmation_id=confirmation.confirmation_id,
            proposal_revision=confirmation.proposal_revision,
        )
        self._metrics.log_event(
            "booking_execution_started",
            turn_id=turn_id,
            generation_id=generation_id,
            confirmation_id=confirmation.confirmation_id,
            proposal_revision=confirmation.proposal_revision,
        )
        factory = self._db.session_factory()

        async def _run_owned_booking() -> dict[str, Any]:
            try:
                async with asyncio.timeout(8.0):
                    async with factory() as session:
                        async with session.begin():
                            tx_result = await book_appointment_transactional(
                                session,
                                user_id=self._user_id,
                                organization_id=self._organization_id,
                                agent_id=self._agent_id,
                                confirmation=confirmation,
                            )
            except asyncio.CancelledError:
                logger.warning(
                    "booking_transaction_cancelled",
                    extra={"session_id": self._metrics.session_id},
                )
                tx_result = await self._resolve_ambiguous_booking(
                    factory=factory,
                    confirmation=confirmation,
                    turn_id=turn_id,
                    generation_id=generation_id,
                )
            except Exception as exc:
                logger.warning(
                    "booking_transaction_ambiguous",
                    extra={
                        "session_id": self._metrics.session_id,
                        "exception_type": type(exc).__name__,
                    },
                )
                tx_result = await self._resolve_ambiguous_booking(
                    factory=factory,
                    confirmation=confirmation,
                    turn_id=turn_id,
                    generation_id=generation_id,
                )

            duration_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
            self._metrics.log_event(
                "booking_execution_completed",
                turn_id=turn_id,
                generation_id=generation_id,
                confirmation_id=confirmation.confirmation_id,
                proposal_revision=confirmation.proposal_revision,
                outcome=tx_result.get("status"),
                duration_ms=duration_ms,
            )
            if tx_result.get("status") == "booked":
                self._memory.record_committed_booking(tx_result)
                self._memory.clear_selected_slot()
                self._memory.awaiting_field = None
                self._metrics.log_event(
                    "idempotent_result_reused" if tx_result.get("reused_idempotent") else "booking_committed",
                    turn_id=turn_id,
                    generation_id=generation_id,
                    confirmation_id=confirmation.confirmation_id,
                    proposal_revision=confirmation.proposal_revision,
                    booking_reference=tx_result.get("booking_reference"),
                    duration_ms=duration_ms,
                )
            elif tx_result.get("status") in ("slot_conflict", "slot_unavailable"):
                self._metrics.log_event(
                    "booking_conflict",
                    turn_id=turn_id,
                    generation_id=generation_id,
                    confirmation_id=confirmation.confirmation_id,
                    proposal_revision=confirmation.proposal_revision,
                    duration_ms=duration_ms,
                )

            await self._emit(
                {
                    "type": "confirmation_resolved",
                    "session_id": self._metrics.session_id,
                    "turn_id": turn_id,
                    "generation_id": generation_id,
                    "tool_call_id": confirmation.confirmation_id,
                    "tool_display_name": "Confirm appointment booking",
                    "status": tx_result.get("status", "failed"),
                    "duration_ms": duration_ms,
                    "summary": str(tx_result.get("summary", "")),
                    "booking_reference": tx_result.get("booking_reference"),
                    "confirmation_state": confirmation.state,
                }
            )
            return tx_result

        tx_task = asyncio.create_task(
            _run_owned_booking(),
            name=f"booking_{confirmation.confirmation_id}",
        )
        self._active_booking_tasks[confirmation.confirmation_id] = tx_task

        def _cleanup_task(done: asyncio.Task[dict[str, Any]]) -> None:
            if self._active_booking_tasks.get(confirmation.confirmation_id) is done:
                self._active_booking_tasks.pop(confirmation.confirmation_id, None)
            try:
                done.result()
            except BaseException:
                pass

        tx_task.add_done_callback(_cleanup_task)

        try:
            return await asyncio.shield(tx_task)
        except asyncio.CancelledError:
            # Frame processor was interrupted (e.g. caller kept speaking), but the
            # authorized booking transaction remains owned by tx_task and will finish
            # safely and reconcile via idempotency if needed.
            self._metrics.log_event(
                "booking_execution_detached_on_interruption",
                turn_id=turn_id,
                generation_id=generation_id,
                confirmation_id=confirmation.confirmation_id,
                proposal_revision=confirmation.proposal_revision,
            )
            raise

    async def _resolve_ambiguous_booking(
        self,
        *,
        factory: Any,
        confirmation: Any,
        turn_id: int,
        generation_id: int,
    ) -> dict[str, Any]:
        """Resolve an interrupted or ambiguous commit strictly via durable idempotency lookup."""
        self._metrics.log_event(
            "booking_outcome_reconciliation_started",
            turn_id=turn_id,
            generation_id=generation_id,
            confirmation_id=confirmation.confirmation_id,
            proposal_revision=getattr(confirmation, "proposal_revision", None),
        )
        try:
            async with asyncio.timeout(4.0):
                async with factory() as session:
                    async with session.begin():
                        existing = await lookup_booking_by_idempotency_key(
                            session,
                            user_id=self._user_id,
                            agent_id=self._agent_id,
                            idempotency_key=confirmation.idempotency_key,
                        )
            if existing is not None:
                confirmation.state = "completed"
                confirmation.booking_reference = existing.booking_reference
                self._metrics.log_event(
                    "booking_outcome_reconciled",
                    turn_id=turn_id,
                    generation_id=generation_id,
                    confirmation_id=confirmation.confirmation_id,
                    proposal_revision=getattr(confirmation, "proposal_revision", None),
                    outcome="booked",
                    booking_reference=existing.booking_reference,
                )
                return {
                    "status": "booked",
                    "reused_idempotent": True,
                    "booking_reference": existing.booking_reference,
                    "service_name": confirmation.service_name,
                    "provider_name": confirmation.provider_name,
                    "local_date": confirmation.local_date,
                    "local_time": confirmation.local_time,
                    "message": (
                        f"Your appointment is confirmed. Your booking reference is "
                        f"{existing.booking_reference}."
                    ),
                    "summary": f"Reference: {existing.booking_reference}",
                }
        except Exception:
            pass
        confirmation.state = "outcome_unknown"
        self._metrics.log_event(
            "booking_outcome_unknown",
            turn_id=turn_id,
            generation_id=generation_id,
            confirmation_id=confirmation.confirmation_id,
            proposal_revision=getattr(confirmation, "proposal_revision", None),
        )
        return {
            "status": "outcome_unknown",
            "message": "I couldn't confirm whether your booking completed. Please check your appointments before trying again.",
            "summary": "Outcome unverified",
        }

    async def execute_confirmed_cancellation(
        self,
        *,
        turn_id: int,
        generation_id: int,
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        """Execute the server-authorized transactional cancellation for the active proposal.

        Called ONLY by deterministic server-owned confirmation handling—never by the LLM.
        """
        started_at = time.perf_counter()
        cancellation = self._memory.active_cancellation()
        if cancellation is None:
            return {
                "status": "no_pending_cancellation",
                "message": "There isn't a pending cancellation waiting to be confirmed.",
                "summary": "No pending cancellation",
            }
        if (
            cancellation.session_id != self._memory.session_id
            or cancellation.user_id != str(self._user_id)
            or cancellation.organization_id != str(self._organization_id)
            or cancellation.agent_id != str(self._agent_id)
        ):
            return {
                "status": "authorization_failed",
                "message": "That cancellation approval is not valid for this session.",
                "summary": "Cancellation scope mismatch",
            }
        if cancellation.confirmation_id in self._active_cancellation_tasks:
            existing_task = self._active_cancellation_tasks[cancellation.confirmation_id]
            if not existing_task.done():
                self._metrics.log_event(
                    "cancellation_approval_rejected",
                    turn_id=turn_id,
                    generation_id=generation_id,
                    confirmation_id=cancellation.confirmation_id,
                    proposal_revision=cancellation.proposal_revision,
                    reason="already_executing",
                )
                return {
                    "status": "already_executing",
                    "message": "Your cancellation is already being processed.",
                    "summary": "Cancellation in progress",
                }

        eligible, reason = cancellation.can_confirm(expected_revision=expected_revision)
        if not eligible:
            self._metrics.log_event(
                "cancellation_approval_rejected",
                turn_id=turn_id,
                generation_id=generation_id,
                confirmation_id=cancellation.confirmation_id,
                proposal_revision=cancellation.proposal_revision,
                reason=reason,
            )
            if reason == "stale_proposal_revision":
                return {
                    "status": "stale_proposal_revision",
                    "message": "Those details changed. Please confirm the updated cancellation summary first.",
                    "summary": "Proposal revision changed",
                }
            return {
                "status": "confirmation_not_delivered",
                "message": "Please wait until I finish reading back the cancellation details before confirming.",
                "summary": "Cancellation summary not yet verified",
            }

        cancellation.state = "executing"
        self._metrics.log_event(
            "cancellation_transaction_started",
            turn_id=turn_id,
            generation_id=generation_id,
            confirmation_id=cancellation.confirmation_id,
            proposal_revision=cancellation.proposal_revision,
        )
        self._metrics.log_event(
            "cancellation_execution_started",
            turn_id=turn_id,
            generation_id=generation_id,
            confirmation_id=cancellation.confirmation_id,
            proposal_revision=cancellation.proposal_revision,
        )
        factory = self._db.session_factory()

        async def _run_owned_cancellation() -> dict[str, Any]:
            try:
                async with asyncio.timeout(8.0):
                    async with factory() as session:
                        async with session.begin():
                            tx_result = await cancel_appointment_transactional(
                                session,
                                user_id=self._user_id,
                                organization_id=self._organization_id,
                                agent_id=self._agent_id,
                                cancellation=cancellation,
                            )
            except (asyncio.CancelledError, Exception) as exc:
                logger.warning(
                    "cancellation_transaction_ambiguous",
                    extra={
                        "session_id": self._metrics.session_id,
                        "exception_type": type(exc).__name__,
                    },
                )
                tx_result = await self._resolve_ambiguous_cancellation(
                    factory=factory,
                    cancellation=cancellation,
                    turn_id=turn_id,
                    generation_id=generation_id,
                )

            duration_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
            outcome = tx_result.get("status")
            self._metrics.log_event(
                "cancellation_execution_completed",
                turn_id=turn_id,
                generation_id=generation_id,
                confirmation_id=cancellation.confirmation_id,
                proposal_revision=cancellation.proposal_revision,
                outcome=outcome,
                duration_ms=duration_ms,
            )
            if outcome == "cancelled":
                self._memory.mark_committed_booking_cancelled(cancellation.booking_reference)
                self._metrics.log_event(
                    "cancellation_committed",
                    turn_id=turn_id,
                    generation_id=generation_id,
                    confirmation_id=cancellation.confirmation_id,
                    proposal_revision=cancellation.proposal_revision,
                    booking_reference=cancellation.booking_reference,
                    duration_ms=duration_ms,
                )
            elif outcome == "already_cancelled":
                self._memory.mark_committed_booking_cancelled(cancellation.booking_reference)
                self._metrics.log_event(
                    "cancellation_already_cancelled",
                    turn_id=turn_id,
                    generation_id=generation_id,
                    confirmation_id=cancellation.confirmation_id,
                    booking_reference=cancellation.booking_reference,
                )

            await self._emit(
                {
                    "type": "confirmation_resolved",
                    "session_id": self._metrics.session_id,
                    "turn_id": turn_id,
                    "generation_id": generation_id,
                    "tool_call_id": cancellation.confirmation_id,
                    "tool_display_name": "Cancel appointment",
                    "status": outcome or "failed",
                    "duration_ms": duration_ms,
                    "summary": str(tx_result.get("summary", "")),
                    "booking_reference": tx_result.get("booking_reference"),
                    "confirmation_state": cancellation.state,
                }
            )
            return tx_result

        tx_task = asyncio.create_task(
            _run_owned_cancellation(),
            name=f"cancellation_{cancellation.confirmation_id}",
        )
        self._active_cancellation_tasks[cancellation.confirmation_id] = tx_task

        def _cleanup_cancel_task(done: asyncio.Task[dict[str, Any]]) -> None:
            if self._active_cancellation_tasks.get(cancellation.confirmation_id) is done:
                self._active_cancellation_tasks.pop(cancellation.confirmation_id, None)
            try:
                done.result()
            except BaseException:
                pass

        tx_task.add_done_callback(_cleanup_cancel_task)
        return await asyncio.shield(tx_task)

    async def _resolve_ambiguous_cancellation(
        self,
        *,
        factory: Any,
        cancellation: Any,
        turn_id: int,
        generation_id: int,
    ) -> dict[str, Any]:
        """Resolve an ambiguous cancellation commit outcome via durable DB lookup."""
        try:
            async with asyncio.timeout(4.0):
                async with factory() as session:
                    async with session.begin():
                        appt = await lookup_appointment_by_id(
                            session,
                            user_id=self._user_id,
                            agent_id=self._agent_id,
                            appointment_id=cancellation.appointment_id,
                        )
            if appt is not None and appt.status == "cancelled":
                cancellation.state = "completed"
                return {
                    "status": "cancelled",
                    "reused_idempotent": True,
                    "appointment_id": str(appt.id),
                    "booking_reference": appt.booking_reference,
                    "message": (
                        f"Your appointment has been cancelled. "
                        f"The reference was {appt.booking_reference}."
                    ),
                    "summary": f"Cancelled: {appt.booking_reference}",
                }
        except Exception:
            pass
        cancellation.state = "outcome_unknown"
        self._metrics.log_event(
            "cancellation_outcome_unknown",
            turn_id=turn_id,
            generation_id=generation_id,
            confirmation_id=cancellation.confirmation_id,
        )
        return {
            "status": "outcome_unknown",
            "booking_reference": cancellation.booking_reference,
            "message": (
                "I couldn't verify the cancellation. "
                "Please contact reception before trying again."
            ),
            "summary": "Cancellation outcome unverified",
        }


def serialize_tool_result(result: dict[str, Any]) -> str:
    return _safe_json(result)
