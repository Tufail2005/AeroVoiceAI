"""Authenticated REST API routes for agent business tools and demo business data."""

import logging
import uuid
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import and_, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth import AuthenticatedUser, get_current_user, get_tenant_db
from app.config import Settings
from app.db.models import Agent, AgentTool, Appointment, AppointmentSlot, Organization, Property
from app.db.session import set_transaction_identity_and_agent
from app.tools.registry import TOOL_REGISTRY, list_tool_definitions, validate_tool_selection
from app.tools.schemas import (
    AgentBusinessDataResponse,
    AgentToolStateResponse,
    AgentToolsUpdateRequest,
    BusinessPropertySummary,
    BusinessSlotSummary,
    DemoSeedRequest,
    DemoSeedResponse,
    ToolDefinitionResponse,
    format_inr_spoken,
    get_business_tz,
)
from app.tools.seed import seed_agent_business_data

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")


async def _get_owned_agent(
    session: AsyncSession,
    user: AuthenticatedUser,
    agent_id: uuid.UUID,
) -> Agent:
    await set_transaction_identity_and_agent(session, user.user_id, agent_id)
    agent = (
        await session.execute(
            select(Agent)
            .join(Organization, Organization.id == Agent.organization_id)
            .where(Agent.id == agent_id, Organization.owner_id == user.user_id)
        )
    ).scalar_one_or_none()
    if agent is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "not_found", "message": "Agent not found."},
        )
    return agent


def _tool_def_response(spec) -> ToolDefinitionResponse:
    return ToolDefinitionResponse(
        tool_name=spec.tool_name,
        display_name=spec.display_name,
        description=spec.description,
        domain=spec.domain,
        classification=spec.classification,
        requires_tools=list(spec.requires_tools),
        llm_callable=spec.llm_callable,
    )


@router.get("/tools", response_model=list[ToolDefinitionResponse])
async def list_available_tools(
    _user: AuthenticatedUser = Depends(get_current_user),
) -> list[ToolDefinitionResponse]:
    """Return the server-controlled catalog of supported business tools."""
    return [_tool_def_response(spec) for spec in list_tool_definitions()]


@router.get("/agents/{agent_id}/tools", response_model=list[AgentToolStateResponse])
async def get_agent_tools(
    agent_id: uuid.UUID,
    user: AuthenticatedUser = Depends(get_current_user),
    session: AsyncSession = Depends(get_tenant_db),
) -> list[AgentToolStateResponse]:
    """Return all supported tools with their enabled state for the selected agent."""
    agent = await _get_owned_agent(session, user, agent_id)
    rows = (
        await session.execute(
            select(AgentTool).where(
                AgentTool.organization_id == agent.organization_id,
                AgentTool.agent_id == agent.id,
            )
        )
    ).scalars().all()
    enabled_map = {row.tool_name: row.enabled for row in rows}
    return [
        AgentToolStateResponse(
            **_tool_def_response(spec).model_dump(),
            enabled=bool(enabled_map.get(spec.tool_name, False)),
        )
        for spec in list_tool_definitions()
    ]


@router.put("/agents/{agent_id}/tools", response_model=list[AgentToolStateResponse])
async def update_agent_tools(
    agent_id: uuid.UUID,
    payload: AgentToolsUpdateRequest,
    user: AuthenticatedUser = Depends(get_current_user),
    session: AsyncSession = Depends(get_tenant_db),
) -> list[AgentToolStateResponse]:
    """Replace enabled business tools for an agent after registry & dependency checks."""
    agent = await _get_owned_agent(session, user, agent_id)
    valid_names, err = validate_tool_selection(payload.enabled_tools)
    if err is not None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"code": "invalid_tool_selection", "message": err},
        )
    enabled_set = set(valid_names)
    now = datetime.now(tz=UTC)

    for tool_name in TOOL_REGISTRY:
        is_enabled = tool_name in enabled_set
        stmt = (
            pg_insert(AgentTool)
            .values(
                id=uuid.uuid4(),
                organization_id=agent.organization_id,
                agent_id=agent.id,
                tool_name=tool_name,
                enabled=is_enabled,
                created_at=now,
                updated_at=now,
            )
            .on_conflict_do_update(
                constraint="uq_agent_tools_agent_tool",
                set_={"enabled": is_enabled, "updated_at": now},
            )
        )
        await session.execute(stmt)

    await session.flush()
    logger.info(
        "agent_tools_updated",
        extra={
            "organization_id": str(agent.organization_id),
            "agent_id": str(agent.id),
            "enabled_count": len(enabled_set),
        },
    )
    return [
        AgentToolStateResponse(
            **_tool_def_response(spec).model_dump(),
            enabled=spec.tool_name in enabled_set,
        )
        for spec in list_tool_definitions()
    ]


@router.post("/agents/{agent_id}/business-data/seed", response_model=DemoSeedResponse)
async def seed_agent_demo_data(
    agent_id: uuid.UUID,
    payload: DemoSeedRequest,
    request: Request,
    user: AuthenticatedUser = Depends(get_current_user),
    session: AsyncSession = Depends(get_tenant_db),
) -> DemoSeedResponse:
    """Idempotently load synthetic demonstration records for one owned agent."""
    settings: Settings = request.app.state.settings
    if not settings.enable_demo_seed:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "code": "demo_seed_disabled",
                "message": "Demo data seeding is disabled on this server.",
            },
        )
    agent = await _get_owned_agent(session, user, agent_id)
    counts = await seed_agent_business_data(
        session,
        user_id=user.user_id,
        organization_id=agent.organization_id,
        agent_id=agent.id,
        domain=payload.domain,
        timezone_name=settings.business_timezone,
    )
    return DemoSeedResponse(agent_id=agent.id, domain=payload.domain, **counts)


@router.get("/agents/{agent_id}/business-data", response_model=AgentBusinessDataResponse)
async def get_agent_business_data(
    agent_id: uuid.UUID,
    request: Request,
    user: AuthenticatedUser = Depends(get_current_user),
    session: AsyncSession = Depends(get_tenant_db),
) -> AgentBusinessDataResponse:
    """Return read-only demo appointment slots and property listings for this agent."""
    settings: Settings = request.app.state.settings
    tz = get_business_tz(settings.business_timezone)
    agent = await _get_owned_agent(session, user, agent_id)

    slot_rows = (
        await session.execute(
            select(AppointmentSlot, Appointment.booking_reference)
            .outerjoin(
                Appointment,
                and_(
                    Appointment.slot_id == AppointmentSlot.id,
                    Appointment.status == "confirmed",
                ),
            )
            .where(
                AppointmentSlot.organization_id == agent.organization_id,
                AppointmentSlot.agent_id == agent.id,
            )
            .order_by(AppointmentSlot.starts_at.asc())
            .limit(40)
        )
    ).all()

    slots: list[BusinessSlotSummary] = []
    for slot, booking_ref in slot_rows:
        local_dt = slot.starts_at.astimezone(tz)
        hour_12 = local_dt.hour % 12 or 12
        ampm = "AM" if local_dt.hour < 12 else "PM"
        slot_status = (
            "inactive" if not slot.is_active else ("booked" if booking_ref else "available")
        )
        slots.append(
            BusinessSlotSummary(
                id=slot.id,
                provider_name=slot.provider_name,
                service_name=slot.service_name,
                starts_at=slot.starts_at,
                ends_at=slot.ends_at,
                local_date=local_dt.strftime("%A, %d %B"),
                local_time=f"{hour_12}:{local_dt.minute:02d} {ampm}",
                status=slot_status,
                booking_reference=booking_ref,
            )
        )

    prop_rows = (
        await session.execute(
            select(Property)
            .where(
                Property.organization_id == agent.organization_id,
                Property.agent_id == agent.id,
            )
            .order_by(Property.city.asc(), Property.price_inr.asc())
            .limit(40)
        )
    ).scalars().all()

    properties = [
        BusinessPropertySummary(
            id=p.id,
            listing_reference=p.listing_reference,
            title=p.title,
            property_type=p.property_type,
            location=p.location,
            city=p.city,
            bedrooms=p.bedrooms,
            bathrooms=p.bathrooms,
            area_sqft=p.area_sqft,
            price_inr=p.price_inr,
            price_spoken=format_inr_spoken(p.price_inr),
            furnishing_status=p.furnishing_status,
            amenities=list(p.amenities or []),
            availability_status=p.availability_status,
        )
        for p in prop_rows
    ]

    return AgentBusinessDataResponse(
        agent_id=agent.id,
        timezone=settings.business_timezone,
        slots=slots,
        properties=properties,
    )
