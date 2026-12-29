"""Deterministic spoken rendering for structured business tool results."""

from __future__ import annotations

from typing import Any

MAX_SPOKEN_OPTIONS = 3
MAX_ORDINARY_SPOKEN_WORDS = 30
# Safety exception: booking and cancellation approval prompts are NEVER truncated
# to fit MAX_ORDINARY_SPOKEN_WORDS so material patient/service/doctor/date/time/fee
# details remain intact before the caller confirms.


def _join_options(items: list[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]}, and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def _short_time(raw_time: str) -> str:
    """Compact '10:00 AM' -> '10 AM', '12:00 PM' -> 'noon', '12:00 AM' -> 'midnight'."""
    t = (raw_time or "").strip()
    if t.upper() in ("12:00 PM", "12 PM"):
        return "noon"
    if t.upper() in ("12:00 AM", "12 AM"):
        return "midnight"
    if t.endswith(":00 AM"):
        return t.replace(":00 AM", " AM")
    if t.endswith(":00 PM"):
        return t.replace(":00 PM", " PM")
    return t


def _short_service(raw_service: str, *, plural: bool = False) -> str:
    svc = (raw_service or "").strip().lower()
    if svc == "general consultation":
        return "consultations" if plural else "consultation"
    if svc == "dental cleaning":
        return "cleaning"
    if svc == "root canal consultation":
        return "root canal"
    return svc


def _spoken_word_count(text: str) -> int:
    return len((text or "").split())


def _render_availability_slots(
    capped: list[dict[str, Any]],
    *,
    date_label: str,
    truncated_more: bool = False,
) -> str:
    providers = {
        str(s.get("provider") or "").strip()
        for s in capped
        if str(s.get("provider") or "").strip()
    }
    services = {
        str(s.get("service") or "").strip().lower()
        for s in capped
        if str(s.get("service") or "").strip()
    }
    dates = {
        str(s.get("date") or date_label).strip()
        for s in capped
        if str(s.get("date") or date_label).strip()
    }
    single_provider = next(iter(providers)) if len(providers) == 1 else None
    single_service = _short_service(next(iter(services))) if len(services) == 1 else None
    single_date = next(iter(dates)) if len(dates) == 1 else date_label
    show_service = len(services) > 1
    show_provider = len(providers) > 1
    show_date = len(dates) > 1
    closing = " Want more?" if truncated_more else " Which works?"

    # Adjacent provider grouping preserving exact stable spoken order (never reorders slots).
    if not show_date and (show_provider or show_service):
        groups: list[tuple[str, list[dict[str, Any]]]] = []
        for s in capped:
            prov = str(s.get("provider") or "").strip()
            if groups and groups[-1][0] == prov:
                groups[-1][1].append(s)
            else:
                groups.append((prov, [s]))
        if any(len(items) > 1 for _, items in groups) or (show_provider and show_service):
            clauses: list[str] = []
            for idx_g, (prov, items) in enumerate(groups):
                descs: list[str] = []
                for s in items:
                    t = _short_time(str(s.get("time") or ""))
                    svc = _short_service(str(s.get("service") or ""), plural=show_service)
                    if show_service and svc:
                        descs.append(f"{svc} at {t}")
                    else:
                        descs.append(t)
                phrase = " and ".join(descs) if len(descs) == 2 else _join_options(descs)
                if show_service:
                    if prov:
                        clauses.append(f"{prov} offers {phrase}.")
                    else:
                        clauses.append(f"We offer {phrase}.")
                else:
                    if idx_g == 0:
                        date_lead = f"On {single_date}, " if single_date else ""
                        svc_lead = f"{single_service} at " if single_service else ""
                        if prov:
                            clauses.append(f"{date_lead}{prov} has {svc_lead}{phrase}.")
                        else:
                            clauses.append(f"{date_lead}we have {svc_lead}{phrase}.")
                    else:
                        if prov:
                            clauses.append(f"{prov} has {phrase}.")
                        else:
                            clauses.append(f"We also have {phrase}.")
            return " ".join(clauses) + closing

    parts: list[str] = []
    for s in capped:
        t = _short_time(str(s.get("time") or ""))
        svc = _short_service(str(s.get("service") or ""), plural=show_service)
        prov = str(s.get("provider") or "").strip()
        dt = str(s.get("date") or "").strip()
        if show_service and svc:
            desc = f"{svc} at {t}"
        else:
            desc = f"{t}"
        if show_provider and prov:
            desc += f" with {prov}"
        if show_date and dt:
            desc += f" on {dt}"
        parts.append(desc)

    if single_provider and single_service:
        lead = (
            f"On {single_date}, {single_provider} has {single_service} at"
            if single_date
            else f"{single_provider} has {single_service} at"
        )
    elif single_provider:
        lead = (
            f"On {single_date}, {single_provider} offers"
            if single_date and show_service
            else (
                f"{single_provider} offers"
                if show_service
                else (f"On {single_date}, {single_provider} has" if single_date else f"{single_provider} has")
            )
        )
    elif single_service:
        lead = (
            f"On {single_date}, we have {single_service} at"
            if single_date
            else f"We have {single_service} at"
        )
    else:
        lead = f"On {single_date}, I have" if single_date else "I have"
    return f"{lead} {_join_options(parts)}.{closing}"


def _render_appointment_availability(result: dict[str, Any]) -> str | None:
    status = str(result.get("status") or "")
    slots = result.get("slots") if isinstance(result.get("slots"), list) else []
    date_label = str(result.get("date") or "").strip()

    if status == "available" and slots:
        from app.voice.speech_normalization import normalize_for_speech

        capped = slots[:MAX_SPOKEN_OPTIONS]
        spoken = ""
        for count in range(len(capped), 0, -1):
            truncated_more = len(slots) > count
            candidate = _render_availability_slots(
                capped[:count],
                date_label=date_label,
                truncated_more=truncated_more,
            )
            if _spoken_word_count(normalize_for_speech(candidate)) <= MAX_ORDINARY_SPOKEN_WORDS:
                spoken = candidate
                break
        if not spoken:
            # Even 1 slot with a very long provider/service name exceeded 30 normalized words;
            # return 1 complete slot without cutting provider/service distinctions.
            spoken = _render_availability_slots(
                capped[:1],
                date_label=date_label,
                truncated_more=len(slots) > 1,
            )
        return spoken

    if status == "period_unavailable":
        period = str(result.get("requested_period") or "requested").strip()
        if slots:
            first = slots[0]
            alt_date = str(first.get("date") or date_label or "").strip()
            on_date = f" on {alt_date}" if alt_date else ""
            return (
                f"No {period} slots"
                + (f" on {date_label}" if date_label else "")
                + f". Nearest is {_short_time(str(first.get('time') or ''))} with {first.get('provider')}{on_date}. Works for you?"
            )
        return str(result.get("message") or f"No {period} slots available. Try another day?")

    if status == "nearby_alternatives" and slots:
        capped = slots[:MAX_SPOKEN_OPTIONS]
        providers = {str(s.get("provider") or "").strip() for s in capped if s.get("provider")}
        single_prov = next(iter(providers)) if len(providers) == 1 else None
        if single_prov:
            parts = [_short_time(str(s.get("time") or "")) for s in capped]
            return f"That time's taken. {single_prov} has {_join_options(parts)}. Which works?"
        parts = [
            f"{_short_time(str(s.get('time') or ''))} with {s.get('provider')}"
            for s in capped
        ]
        return f"That time's taken. Closest options: {_join_options(parts)}. Which works?"

    if status in ("unavailable", "invalid_date", "invalid_service", "clarification_needed"):
        msg = str(result.get("message") or "").strip()
        return msg or "No matching slots found. Would you like another day?"

    return None


def _render_prepare_booking(result: dict[str, Any]) -> str | None:
    status = str(result.get("status") or "")
    if status == "confirmation_required":
        prompt = str(result.get("confirmation_prompt") or "").strip()
        if prompt:
            return prompt
        conf = result.get("confirmation") if isinstance(result.get("confirmation"), dict) else {}
        svc = str(conf.get("service_name") or "appointment").lower()
        prov = str(conf.get("provider_name") or "").strip()
        dt = str(conf.get("local_date") or "").strip()
        tm = str(conf.get("local_time") or "").strip()
        return f"Shall I confirm your {svc}" + (f" with {prov}" if prov else "") + f" on {dt} at {tm}?"

    if status == "missing_customer_name":
        return str(result.get("message") or "What name should I put the appointment under?")

    if status in (
        "clarification_needed",
        "service_clarification",
        "slot_unavailable",
        "slot_date_mismatch",
        "unavailable",
        "slot_not_found",
        "invalid_service",
        "invalid_arguments",
    ):
        msg = str(result.get("message") or "").strip()
        return msg or "Could you clarify which available slot you'd like to book?"

    if status in ("period_unavailable", "nearby_alternatives", "available"):
        return _render_appointment_availability(result)

    return None


def _render_confirm_booking(result: dict[str, Any]) -> str | None:
    status = str(result.get("status") or "")
    if status == "booked":
        ref = str(result.get("booking_reference") or "").strip()
        msg = str(result.get("message") or "").strip()
        if msg and ref and ref in msg:
            return msg
        if ref:
            return f"Your appointment is confirmed. Your booking reference is {ref}."
        return "Your booking could not be verified yet. Please check your appointments before trying again."

    if status in (
        "slot_conflict",
        "slot_unavailable",
        "slot_date_mismatch",
        "outcome_unknown",
        "authorization_failed",
        "idempotency_conflict",
        "failed",
        "no_pending_confirmation",
        "confirmation_not_delivered",
        "already_executing",
    ):
        msg = str(result.get("message") or "").strip()
        return msg or "I couldn't confirm that booking right now. Please try again."

    return None


def _render_search_properties(result: dict[str, Any]) -> str | None:
    status = str(result.get("status") or "")
    props = result.get("properties") if isinstance(result.get("properties"), list) else []
    if status == "found" and props:
        capped = props[:MAX_SPOKEN_OPTIONS]
        parts = [
            f"{idx}. {p.get('title')} in {p.get('location')} at {p.get('price_spoken')}"
            for idx, p in enumerate(capped, start=1)
        ]
        return f"I found {len(capped)} matching option{'s' if len(capped) != 1 else ''}: {', '.join(parts)}. Which would you like to hear more about?"
    if status in ("no_results", "invalid_filters"):
        msg = str(result.get("message") or "").strip()
        return msg or "I couldn't find any matching properties right now. Would you like to adjust your filters?"
    return None


def _render_property_details(result: dict[str, Any]) -> str | None:
    status = str(result.get("status") or "")
    if status == "found" and isinstance(result.get("property"), dict):
        p = result["property"]
        bits = [
            f"{p.get('title')} in {p.get('location')}",
            f"{p.get('bedrooms')} bedrooms" if p.get("bedrooms") is not None else "",
            f"{p.get('area_sqft')} square feet" if p.get("area_sqft") else "",
            f"priced at {p.get('price_spoken')}" if p.get("price_spoken") else "",
            f"currently {p.get('availability_status')}" if p.get("availability_status") else "",
        ]
        sentence = ", ".join(b for b in bits if b)
        return f"{sentence}. Would you like to check anything else?"
    if status in ("property_option_ambiguous", "property_option_not_found", "property_reference_required", "property_not_found"):
        return str(result.get("message") or "Which property listing would you like details on?")
    return None


def _render_property_availability(result: dict[str, Any]) -> str | None:
    status = str(result.get("status") or "")
    if status == "checked":
        title = str(result.get("title") or result.get("listing_reference") or "That property")
        loc = str(result.get("location") or "").strip()
        avail = "available" if result.get("is_available") else str(result.get("availability_status") or "unavailable")
        price = str(result.get("price_spoken") or "").strip()
        loc_part = f" in {loc}" if loc else ""
        price_part = f" at {price}" if price else ""
        return f"{title}{loc_part} is currently {avail}{price_part}."
    if status in ("property_option_ambiguous", "property_option_not_found", "property_reference_required", "property_not_found"):
        return str(result.get("message") or "I couldn't find that property to check its availability.")
    return None


def _render_cancel_appointment(result: dict[str, Any]) -> str | None:
    status = str(result.get("status") or "")
    if status == "cancellation_confirmation_required":
        prompt = str(result.get("confirmation_prompt") or "").strip()
        if prompt:
            return prompt
        conf = result.get("confirmation") if isinstance(result.get("confirmation"), dict) else {}
        svc = str(conf.get("service_name") or "appointment").lower()
        prov = str(conf.get("provider_name") or "").strip()
        dt = str(conf.get("local_date") or "").strip()
        tm = _short_time(str(conf.get("local_time") or ""))
        return f"Shall I cancel your {svc}" + (f" with {prov}" if prov else "") + f" on {dt} at {tm}?"

    if status == "cancelled":
        ref = str(result.get("booking_reference") or "").strip()
        if ref:
            return f"Your appointment has been cancelled. The reference was {ref}."
        return "Your appointment has been cancelled."

    if status in (
        "already_cancelled",
        "unauthorized_target",
        "no_eligible_booking",
        "clarification_needed",
        "not_cancellable",
        "outcome_unknown",
        "authorization_failed",
        "target_details_changed",
        "confirmation_not_delivered",
        "already_executing",
    ):
        msg = str(result.get("message") or "").strip()
        return msg or "I can't cancel that appointment here. Please contact the clinic reception team."

    return None


def render_spoken_tool_result(tool_name: str, result: dict[str, Any] | None) -> str | None:
    """Return a concise, server-validated spoken answer for a business tool result.

    Returns ``None`` when the tool or status is not deterministically renderable
    so legitimate LLM continuation can handle it.
    """
    if not isinstance(result, dict):
        return None
    status = str(result.get("status") or "")
    if status in ("unauthorized", "limit_exceeded", "duplicate_suppressed", "policy_blocked"):
        msg = str(result.get("message") or "").strip()
        return msg or None
    if tool_name == "check_appointment_availability":
        return _render_appointment_availability(result)
    if tool_name == "prepare_appointment_booking":
        return _render_prepare_booking(result)
    if tool_name == "confirm_appointment_booking":
        return _render_confirm_booking(result)
    if tool_name == "cancel_appointment":
        return _render_cancel_appointment(result)
    if tool_name == "search_properties":
        return _render_search_properties(result)
    if tool_name == "get_property_details":
        return _render_property_details(result)
    if tool_name == "check_property_availability":
        return _render_property_availability(result)
    return None
