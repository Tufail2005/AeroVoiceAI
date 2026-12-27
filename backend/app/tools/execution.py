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
    check_appointment_availability,
    lookup_booking_by_idempotency_key,
    prepare_appointment_booking,
)
from app.tools.real_estate import (
    check_property_availability,
    get_property_details,
    search_properties,
)
from app.tools.registry import TOOL_REGISTRY
from app.tools.schemas import (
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
        self._max_calls_per_turn = max_calls_per_turn
        self._tool_timeout_seconds = tool_timeout_seconds
        self._emit_event = emit_event
        self._calls_by_turn: dict[int, int] = {}
        self._seen_tool_calls: set[str] = set()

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
    ) -> dict[str, Any]:
        """Validate, authorize, execute, and record one LLM-invoked read/prepare tool."""
        started_at = time.perf_counter()
        spec = TOOL_REGISTRY.get(tool_name)
        display_name = spec.display_name if spec else "Business action"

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
            if result.get("status") == "confirmation_required"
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
        if event_type == "confirmation_required":
            self._metrics.log_event(
                "booking_confirmation_requested",
                turn_id=turn_id,
                generation_id=generation_id,
                confirmation_id=(result.get("confirmation") or {}).get("confirmation_id"),
            )
            event_payload["confirmation"] = result.get("confirmation")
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
            )
        return {"status": "unauthorized", "message": "Unsupported tool.", "summary": "Unsupported"}

    async def execute_confirmed_booking(
        self,
        *,
        turn_id: int,
        generation_id: int,
    ) -> dict[str, Any]:
        """Execute the server-authorized transactional booking for the active confirmation.

        Called ONLY by deterministic server-owned confirmation handling—never by the LLM.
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
        if not confirmation.summary_delivered:
            return {
                "status": "confirmation_not_delivered",
                "message": "Please wait while I read back the appointment details before confirming.",
                "summary": "Summary not yet delivered",
            }
        if confirmation.state == "executing":
            return {
                "status": "already_executing",
                "message": "Your appointment booking is already being processed.",
                "summary": "Booking in progress",
            }

        confirmation.state = "executing"
        self._metrics.log_event(
            "booking_transaction_started",
            turn_id=turn_id,
            generation_id=generation_id,
            confirmation_id=confirmation.confirmation_id,
        )
        factory = self._db.session_factory()
        cancelled_exc: asyncio.CancelledError | None = None
        try:
            async with asyncio.timeout(8.0):
                async with factory() as session:
                    async with session.begin():
                        result = await book_appointment_transactional(
                            session,
                            user_id=self._user_id,
                            organization_id=self._organization_id,
                            agent_id=self._agent_id,
                            confirmation=confirmation,
                        )
        except asyncio.CancelledError as exc:
            cancelled_exc = exc
            # Task cancelled mid-transaction or while awaiting row lock: resolve via
            # durable idempotency key rather than leaving state stuck at 'executing'.
            logger.warning(
                "booking_transaction_cancelled",
                extra={"exception_type": type(exc).__name__},
            )
            result = await self._resolve_ambiguous_booking(
                factory=factory,
                confirmation=confirmation,
                turn_id=turn_id,
                generation_id=generation_id,
            )
        except Exception as exc:
            # Ambiguous outcome: do NOT blindly retry; perform durable idempotency lookup.
            logger.warning(
                "booking_transaction_ambiguous",
                extra={"exception_type": type(exc).__name__},
            )
            result = await self._resolve_ambiguous_booking(
                factory=factory,
                confirmation=confirmation,
                turn_id=turn_id,
                generation_id=generation_id,
            )

        duration_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
        if result.get("status") == "booked":
            self._memory.last_committed_booking = result
            self._metrics.log_event(
                "idempotent_result_reused" if result.get("reused_idempotent") else "booking_committed",
                turn_id=turn_id,
                generation_id=generation_id,
                confirmation_id=confirmation.confirmation_id,
                booking_reference=result.get("booking_reference"),
                duration_ms=duration_ms,
            )
        elif result.get("status") in ("slot_conflict", "slot_unavailable"):
            self._metrics.log_event(
                "booking_conflict",
                turn_id=turn_id,
                generation_id=generation_id,
                confirmation_id=confirmation.confirmation_id,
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
                "status": result.get("status", "failed"),
                "duration_ms": duration_ms,
                "summary": str(result.get("summary", "")),
                "booking_reference": result.get("booking_reference"),
                "confirmation_state": confirmation.state,
            }
        )
        if cancelled_exc is not None and result.get("status") != "booked":
            raise cancelled_exc
        return result

    async def _resolve_ambiguous_booking(
        self,
        *,
        factory: Any,
        confirmation: Any,
        turn_id: int,
        generation_id: int,
    ) -> dict[str, Any]:
        """Resolve an interrupted or ambiguous commit strictly via durable idempotency lookup."""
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
        )
        return {
            "status": "outcome_unknown",
            "message": "I couldn't confirm whether your booking completed. Please check your appointments before trying again.",
            "summary": "Outcome unverified",
        }


def serialize_tool_result(result: dict[str, Any]) -> str:
    return _safe_json(result)
