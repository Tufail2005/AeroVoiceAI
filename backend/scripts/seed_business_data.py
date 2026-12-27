"""Idempotent development seed script for synthetic business data.

Usage:
    cd backend
    uv run python scripts/seed_business_data.py --user-id <USER_UUID> --agent-id <AGENT_UUID> --domain dental
"""

import argparse
import asyncio
import uuid

from sqlalchemy import select

from app.config import get_settings
from app.db.models import Agent, Organization
from app.db.session import DatabaseManager, set_transaction_identity
from app.tools.seed import seed_agent_business_data


async def _run(user_id: uuid.UUID, agent_id: uuid.UUID, domain: str) -> None:
    settings = get_settings()
    db = DatabaseManager(settings)
    if not db.is_configured:
        raise SystemExit("DATABASE_URL is not configured.")
    try:
        factory = db.session_factory()
        async with factory() as session:
            async with session.begin():
                await set_transaction_identity(session, user_id)
                agent = (
                    await session.execute(
                        select(Agent)
                        .join(Organization, Organization.id == Agent.organization_id)
                        .where(Agent.id == agent_id, Organization.owner_id == user_id)
                    )
                ).scalar_one_or_none()
                if agent is None:
                    raise SystemExit("Agent not found or not owned by the provided user.")
                result = await seed_agent_business_data(
                    session,
                    user_id=user_id,
                    organization_id=agent.organization_id,
                    agent_id=agent.id,
                    domain=domain,  # type: ignore[arg-type]
                    timezone_name=settings.business_timezone,
                )
        print(
            f"Seed complete for agent={agent_id} domain={domain}: "
            f"slots_created={result['slots_created']} slots_existing={result['slots_existing']} "
            f"properties_created={result['properties_created']} properties_existing={result['properties_existing']}"
        )
    finally:
        await db.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed synthetic business data for one agent.")
    parser.add_argument("--user-id", required=True, type=uuid.UUID)
    parser.add_argument("--agent-id", required=True, type=uuid.UUID)
    parser.add_argument(
        "--domain",
        choices=("dental", "real_estate", "both"),
        default="both",
    )
    args = parser.parse_args()
    asyncio.run(_run(args.user_id, args.agent_id, args.domain))


if __name__ == "__main__":
    main()
