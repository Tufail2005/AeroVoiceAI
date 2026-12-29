"""Real estate property search, details, and live availability queries."""

import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Property
from app.db.session import set_transaction_identity_and_agent
from app.tools.confirmation import OfferedProperty, SessionToolMemory
from app.tools.schemas import (
    PropertyReferenceInput,
    SearchPropertiesInput,
    format_inr_spoken,
    parse_bedrooms,
    parse_inr_amount,
)

MAX_SPOKEN_PROPERTIES = 3


def _property_summary(prop: Property, option: int | None = None) -> dict[str, Any]:
    data: dict[str, Any] = {
        "listing_reference": prop.listing_reference,
        "title": prop.title,
        "property_type": prop.property_type,
        "location": prop.location,
        "city": prop.city,
        "bedrooms": prop.bedrooms,
        "bathrooms": prop.bathrooms,
        "area_sqft": prop.area_sqft,
        "price_inr": prop.price_inr,
        "price_spoken": format_inr_spoken(prop.price_inr),
        "furnishing_status": prop.furnishing_status,
        "availability_status": prop.availability_status,
    }
    if option is not None:
        data["option"] = option
    return data


async def search_properties(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    organization_id: uuid.UUID,
    agent_id: uuid.UUID,
    args: SearchPropertiesInput,
    memory: SessionToolMemory,
    set_identity: bool = True,
) -> dict[str, Any]:
    """Search authorized live property listings with exact integer INR filters."""
    bedrooms = parse_bedrooms(args.bedrooms)
    min_price = parse_inr_amount(args.min_price_inr)
    max_price = parse_inr_amount(args.max_price_inr)

    if min_price is not None and max_price is not None and min_price > max_price:
        return {
            "status": "invalid_filters",
            "properties": [],
            "message": "Your minimum budget is higher than your maximum budget.",
            "summary": "Invalid budget range",
        }

    if set_identity:
        await set_transaction_identity_and_agent(session, user_id, agent_id)

    stmt = select(Property).where(
        Property.organization_id == organization_id,
        Property.agent_id == agent_id,
    )
    if args.only_available:
        stmt = stmt.where(Property.availability_status == "available")
    if args.city and args.city.strip():
        stmt = stmt.where(Property.city.ilike(f"%{args.city.strip()}%"))
    if args.location and args.location.strip():
        stmt = stmt.where(Property.location.ilike(f"%{args.location.strip()}%"))
    if bedrooms is not None:
        stmt = stmt.where(Property.bedrooms == bedrooms)
    if min_price is not None:
        stmt = stmt.where(Property.price_inr >= min_price)
    if max_price is not None:
        stmt = stmt.where(Property.price_inr <= max_price)
    if args.property_type and args.property_type.strip():
        stmt = stmt.where(Property.property_type.ilike(f"%{args.property_type.strip()}%"))
    if args.furnishing_status and args.furnishing_status.strip():
        stmt = stmt.where(
            Property.furnishing_status.ilike(f"%{args.furnishing_status.strip()}%")
        )

    # Allowlisted ordering only.
    if args.sort_by == "price_desc":
        stmt = stmt.order_by(Property.price_inr.desc(), Property.listing_reference.asc())
    elif args.sort_by == "area_desc":
        stmt = stmt.order_by(Property.area_sqft.desc(), Property.listing_reference.asc())
    else:
        stmt = stmt.order_by(Property.price_inr.asc(), Property.listing_reference.asc())

    rows = list((await session.execute(stmt.limit(MAX_SPOKEN_PROPERTIES))).scalars().all())
    if not rows:
        return {
            "status": "no_results",
            "properties": [],
            "message": "I couldn't find any matching properties right now. Would you like to adjust your budget or location?",
            "summary": "0 matching properties",
        }

    offered: list[OfferedProperty] = []
    summaries: list[dict[str, Any]] = []
    for idx, prop in enumerate(rows, start=1):
        offered.append(
            OfferedProperty(
                option=idx,
                property_id=str(prop.id),
                listing_reference=prop.listing_reference,
                title=prop.title,
                city=prop.city,
                location=prop.location,
                bedrooms=prop.bedrooms,
                price_inr=prop.price_inr,
                availability_status=prop.availability_status,
            )
        )
        summaries.append(_property_summary(prop, option=idx))

    memory.set_recent_properties(offered)
    count = len(summaries)
    spoken_options = " ".join(
        f"{p['option']}. {p['title']} in {p['location']} at {p['price_spoken']}"
        for p in summaries
    )
    return {
        "status": "found",
        "properties": summaries,
        "spoken_options": f"{spoken_options}." if spoken_options else "",
        "presentation_instruction": (
            f"Present these properties in this exact numbered order: {spoken_options}."
        ),
        "summary": f"{count} matching {'property' if count == 1 else 'properties'}",
    }


async def _resolve_property_row(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    organization_id: uuid.UUID,
    agent_id: uuid.UUID,
    args: PropertyReferenceInput,
    memory: SessionToolMemory,
    set_identity: bool = True,
) -> tuple[Property | None, str | None]:
    listing_ref: str | None = None
    if args.listing_reference and args.listing_reference.strip():
        listing_ref = args.listing_reference.strip().upper()
    elif args.result_option is not None:
        if memory.presented_properties and not memory.property_presentation_complete:
            matched = memory.resolve_property_option(args.result_option)
            if matched is None:
                return None, "property_option_ambiguous"
        else:
            matched = memory.resolve_property_option(args.result_option)
            if matched is None:
                return None, "property_option_not_found"
        listing_ref = matched.listing_reference
    elif len(memory.recent_properties) == 1:
        listing_ref = memory.recent_properties[0].listing_reference
    else:
        return None, "property_reference_required"

    if set_identity:
        await set_transaction_identity_and_agent(session, user_id, agent_id)
    prop = (
        await session.execute(
            select(Property).where(
                Property.organization_id == organization_id,
                Property.agent_id == agent_id,
                Property.listing_reference == listing_ref,
            )
        )
    ).scalar_one_or_none()
    if prop is None:
        return None, "property_not_found"
    return prop, None


async def get_property_details(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    organization_id: uuid.UUID,
    agent_id: uuid.UUID,
    args: PropertyReferenceInput,
    memory: SessionToolMemory,
    set_identity: bool = True,
) -> dict[str, Any]:
    """Fetch complete live details for one authorized property listing."""
    prop, err = await _resolve_property_row(
        session,
        user_id=user_id,
        organization_id=organization_id,
        agent_id=agent_id,
        args=args,
        memory=memory,
        set_identity=set_identity,
    )
    if err or prop is None:
        return {
            "status": err or "property_not_found",
            "message": "I couldn't find that property listing. Which listing would you like details on?",
            "summary": "Property not found",
        }

    details = _property_summary(prop)
    details["maintenance_inr"] = prop.maintenance_inr
    details["amenities"] = list(prop.amenities or [])
    details["description"] = prop.description
    return {
        "status": "found",
        "property": details,
        "summary": f"{prop.listing_reference} · {prop.location}",
    }


async def check_property_availability(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    organization_id: uuid.UUID,
    agent_id: uuid.UUID,
    args: PropertyReferenceInput,
    memory: SessionToolMemory,
    set_identity: bool = True,
) -> dict[str, Any]:
    """Query the latest database availability status for one authorized property."""
    prop, err = await _resolve_property_row(
        session,
        user_id=user_id,
        organization_id=organization_id,
        agent_id=agent_id,
        args=args,
        memory=memory,
        set_identity=set_identity,
    )
    if err or prop is None:
        return {
            "status": err or "property_not_found",
            "message": "I couldn't find that property to verify its availability.",
            "summary": "Property not found",
        }

    return {
        "status": "checked",
        "listing_reference": prop.listing_reference,
        "title": prop.title,
        "location": prop.location,
        "availability_status": prop.availability_status,
        "price_spoken": format_inr_spoken(prop.price_inr),
        "is_available": prop.availability_status == "available",
        "summary": f"{prop.listing_reference}: {prop.availability_status}",
    }
