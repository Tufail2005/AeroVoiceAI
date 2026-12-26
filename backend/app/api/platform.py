"""Authenticated REST API routes for profile, voices, organizations, and agents."""

import logging
import uuid
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth import AuthenticatedUser, get_current_user, get_tenant_db
from app.db.models import Agent, Document, Organization
from app.rag.storage import SupabaseStorageClient
from app.schemas import (
    AgentCreate,
    AgentResponse,
    AgentUpdate,
    OrganizationCreate,
    OrganizationResponse,
    OrganizationUpdate,
    UserProfileResponse,
    VoiceResponse,
)
from app.session_manager import SessionManager
from app.voices import ALLOWED_VOICES

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")

_MAX_AGENTS_LIMIT = 100


async def _get_user_organization(
    session: AsyncSession, owner_id: uuid.UUID
) -> Organization | None:
    result = await session.execute(
        select(Organization).where(Organization.owner_id == owner_id)
    )
    return result.scalar_one_or_none()


@router.get("/voices", response_model=list[VoiceResponse])
async def list_voices(
    _user: AuthenticatedUser = Depends(get_current_user),
) -> list[VoiceResponse]:
    """Return the server-controlled allowlist of English Deepgram Aura voices."""
    return [
        VoiceResponse(
            voice_id=v.voice_id,
            display_name=v.display_name,
            language=v.language,
            description=v.description,
        )
        for v in ALLOWED_VOICES
    ]


@router.get("/me", response_model=UserProfileResponse)
async def get_me(
    user: AuthenticatedUser = Depends(get_current_user),
    session: AsyncSession = Depends(get_tenant_db),
) -> UserProfileResponse:
    """Return the authenticated user's profile and organization (if initialized)."""
    org = await _get_user_organization(session, user.user_id)
    return UserProfileResponse(
        id=user.user_id,
        email=user.email,
        organization=OrganizationResponse.model_validate(org) if org else None,
    )


@router.get("/organizations", response_model=list[OrganizationResponse])
async def list_organizations(
    user: AuthenticatedUser = Depends(get_current_user),
    session: AsyncSession = Depends(get_tenant_db),
) -> list[OrganizationResponse]:
    """List organizations owned by the authenticated user."""
    result = await session.execute(
        select(Organization)
        .where(Organization.owner_id == user.user_id)
        .order_by(Organization.created_at.asc())
    )
    return [OrganizationResponse.model_validate(org) for org in result.scalars().all()]


@router.post("/organizations", response_model=OrganizationResponse)
async def create_organization(
    payload: OrganizationCreate,
    response: Response,
    user: AuthenticatedUser = Depends(get_current_user),
    session: AsyncSession = Depends(get_tenant_db),
) -> OrganizationResponse:
    """Idempotently initialize the caller's single default organization.

    Uses PostgreSQL ``INSERT ... ON CONFLICT (owner_id) DO NOTHING`` so concurrent
    onboarding requests never duplicate organizations or raise unhandled errors.
    """
    now = datetime.now(tz=UTC)
    stmt = (
        pg_insert(Organization)
        .values(
            id=uuid.uuid4(),
            owner_id=user.user_id,
            name=payload.name,
            created_at=now,
            updated_at=now,
        )
        .on_conflict_do_nothing(index_elements=["owner_id"])
        .returning(Organization.id)
    )
    inserted_id = (await session.execute(stmt)).scalar_one_or_none()
    org = await _get_user_organization(session, user.user_id)
    if org is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"code": "organization_error", "message": "Unable to initialize organization."},
        )
    response.status_code = (
        status.HTTP_201_CREATED if inserted_id is not None else status.HTTP_200_OK
    )
    return OrganizationResponse.model_validate(org)


@router.patch("/organizations/{organization_id}", response_model=OrganizationResponse)
async def update_organization(
    organization_id: uuid.UUID,
    payload: OrganizationUpdate,
    user: AuthenticatedUser = Depends(get_current_user),
    session: AsyncSession = Depends(get_tenant_db),
) -> OrganizationResponse:
    """Update organization name; ownership cannot be reassigned."""
    result = await session.execute(
        select(Organization).where(
            Organization.id == organization_id,
            Organization.owner_id == user.user_id,
        )
    )
    org = result.scalar_one_or_none()
    if org is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "not_found", "message": "Organization not found."},
        )
    org.name = payload.name
    org.updated_at = datetime.now(tz=UTC)
    await session.flush()
    return OrganizationResponse.model_validate(org)


@router.get("/agents", response_model=list[AgentResponse])
async def list_agents(
    is_active: bool | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=_MAX_AGENTS_LIMIT),
    user: AuthenticatedUser = Depends(get_current_user),
    session: AsyncSession = Depends(get_tenant_db),
) -> list[AgentResponse]:
    """List voice agents belonging to the caller's organization."""
    org = await _get_user_organization(session, user.user_id)
    if org is None:
        return []
    stmt = select(Agent).where(Agent.organization_id == org.id)
    if is_active is not None:
        stmt = stmt.where(Agent.is_active == is_active)
    stmt = stmt.order_by(Agent.created_at.desc()).limit(limit)
    result = await session.execute(stmt)
    return [AgentResponse.model_validate(agent) for agent in result.scalars().all()]


@router.post("/agents", response_model=AgentResponse, status_code=status.HTTP_201_CREATED)
async def create_agent(
    payload: AgentCreate,
    user: AuthenticatedUser = Depends(get_current_user),
    session: AsyncSession = Depends(get_tenant_db),
) -> AgentResponse:
    """Create a voice agent within the caller's organization."""
    org = await _get_user_organization(session, user.user_id)
    if org is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "organization_required",
                "message": "Initialize your organization before creating agents.",
            },
        )
    now = datetime.now(tz=UTC)
    agent = Agent(
        id=uuid.uuid4(),
        organization_id=org.id,
        name=payload.name,
        system_prompt=payload.system_prompt,
        greeting_message=payload.greeting_message,
        voice_id=payload.voice_id,
        is_active=payload.is_active,
        created_at=now,
        updated_at=now,
    )
    session.add(agent)
    await session.flush()
    logger.info(
        "agent_created",
        extra={"organization_id": str(org.id), "agent_id": str(agent.id)},
    )
    return AgentResponse.model_validate(agent)


@router.get("/agents/{agent_id}", response_model=AgentResponse)
async def get_agent(
    agent_id: uuid.UUID,
    user: AuthenticatedUser = Depends(get_current_user),
    session: AsyncSession = Depends(get_tenant_db),
) -> AgentResponse:
    """Return a single voice agent owned by the caller's organization."""
    result = await session.execute(
        select(Agent)
        .join(Organization, Organization.id == Agent.organization_id)
        .where(Agent.id == agent_id, Organization.owner_id == user.user_id)
    )
    agent = result.scalar_one_or_none()
    if agent is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "not_found", "message": "Agent not found."},
        )
    return AgentResponse.model_validate(agent)


@router.patch("/agents/{agent_id}", response_model=AgentResponse)
async def update_agent(
    agent_id: uuid.UUID,
    payload: AgentUpdate,
    user: AuthenticatedUser = Depends(get_current_user),
    session: AsyncSession = Depends(get_tenant_db),
) -> AgentResponse:
    """Update allowed fields of an agent owned by the caller's organization."""
    result = await session.execute(
        select(Agent)
        .join(Organization, Organization.id == Agent.organization_id)
        .where(Agent.id == agent_id, Organization.owner_id == user.user_id)
    )
    agent = result.scalar_one_or_none()
    if agent is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "not_found", "message": "Agent not found."},
        )

    fields_set = payload.model_fields_set
    if "name" in fields_set and payload.name is not None:
        agent.name = payload.name
    if "system_prompt" in fields_set and payload.system_prompt is not None:
        agent.system_prompt = payload.system_prompt
    if "greeting_message" in fields_set:
        agent.greeting_message = payload.greeting_message
    if "voice_id" in fields_set and payload.voice_id is not None:
        agent.voice_id = payload.voice_id
    if "is_active" in fields_set and payload.is_active is not None:
        agent.is_active = payload.is_active

    agent.updated_at = datetime.now(tz=UTC)
    await session.flush()
    return AgentResponse.model_validate(agent)


@router.delete("/agents/{agent_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_agent(
    agent_id: uuid.UUID,
    request: Request,
    user: AuthenticatedUser = Depends(get_current_user),
    session: AsyncSession = Depends(get_tenant_db),
) -> Response:
    """Delete an agent unless it is currently participating in an active voice session."""
    result = await session.execute(
        select(Agent)
        .join(Organization, Organization.id == Agent.organization_id)
        .where(Agent.id == agent_id, Organization.owner_id == user.user_id)
    )
    agent = result.scalar_one_or_none()
    if agent is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "not_found", "message": "Agent not found."},
        )

    manager: SessionManager = request.app.state.session_manager
    if manager.is_agent_active(str(agent_id)):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "agent_in_use",
                "message": "End the active voice session using this agent before deleting it.",
            },
        )

    # Collect private storage keys before cascade deletion so objects aren't orphaned.
    storage_paths_result = await session.execute(
        select(Document.storage_path).where(
            Document.agent_id == agent.id,
            Document.organization_id == agent.organization_id,
        )
    )
    storage_paths = [row for row in storage_paths_result.scalars().all()]

    await session.delete(agent)
    await session.flush()
    await session.commit()

    storage: SupabaseStorageClient | None = getattr(request.app.state, "storage", None)
    if storage is not None and storage.is_configured and storage_paths:
        deleted, failed = await storage.delete_objects(storage_paths)
        if failed:
            logger.warning(
                "agent_delete_storage_cleanup_partial",
                extra={
                    "agent_id": str(agent.id),
                    "deleted_count": len(deleted),
                    "failed_count": len(failed),
                },
            )

    logger.info(
        "agent_deleted",
        extra={"organization_id": str(agent.organization_id), "agent_id": str(agent.id)},
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)
