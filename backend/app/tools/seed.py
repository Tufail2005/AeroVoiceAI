"""Idempotent synthetic business data seed service (dental + real estate)."""

import uuid
from datetime import UTC, datetime, time, timedelta
from typing import Literal

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Appointment, AppointmentSlot, Property
from app.db.session import set_transaction_identity_and_agent
from app.tools.confirmation import compute_request_fingerprint, generate_booking_reference
from app.tools.schemas import get_business_tz

SeedDomain = Literal["dental", "real_estate", "both"]

_DENTAL_SCHEDULE = (
    # (provider_name, service_name, hour, minute, duration_minutes)
    ("Dr. Priya Nair", "General consultation", 10, 0, 30),
    ("Dr. Priya Nair", "Dental cleaning", 11, 0, 45),
    ("Dr. Priya Nair", "General consultation", 14, 0, 30),
    ("Dr. Arjun Rao", "General consultation", 15, 30, 30),
    ("Dr. Arjun Rao", "Root canal consultation", 16, 30, 45),
)

_SYNTHETIC_PROPERTIES: list[dict[str, object]] = [
    {
        "listing_reference": "GH-101",
        "title": "Beltola Residency 2BHK",
        "property_type": "apartment",
        "location": "Beltola",
        "city": "Guwahati",
        "bedrooms": 2,
        "bathrooms": 2,
        "area_sqft": 1080,
        "price_inr": 5200000,
        "maintenance_inr": 2500,
        "furnishing_status": "semi-furnished",
        "amenities": ["covered parking", "lift", "24x7 security", "power backup"],
        "description": "Bright corner two-bedroom apartment near Beltola market with covered car parking.",
        "availability_status": "available",
    },
    {
        "listing_reference": "GH-102",
        "title": "Six Mile Heights 2BHK",
        "property_type": "apartment",
        "location": "Six Mile",
        "city": "Guwahati",
        "bedrooms": 2,
        "bathrooms": 2,
        "area_sqft": 1140,
        "price_inr": 5800000,
        "maintenance_inr": 2800,
        "furnishing_status": "furnished",
        "amenities": ["covered parking", "gym", "lift", "balcony"],
        "description": "Well-ventilated two-bedroom flat on Six Mile main road with gym and basement parking.",
        "availability_status": "available",
    },
    {
        "listing_reference": "GH-103",
        "title": "Beltola Heights 2BHK",
        "property_type": "apartment",
        "location": "Beltola",
        "city": "Guwahati",
        "bedrooms": 2,
        "bathrooms": 2,
        "area_sqft": 1020,
        "price_inr": 5400000,
        "maintenance_inr": 2200,
        "furnishing_status": "unfurnished",
        "amenities": ["lift", "water harvesting", "security"],
        "description": "Quiet residential two-bedroom home in Beltola close to schools.",
        "availability_status": "available",
    },
    {
        "listing_reference": "GH-104",
        "title": "GS Road Enclave 3BHK",
        "property_type": "apartment",
        "location": "GS Road",
        "city": "Guwahati",
        "bedrooms": 3,
        "bathrooms": 3,
        "area_sqft": 1620,
        "price_inr": 9500000,
        "maintenance_inr": 4200,
        "furnishing_status": "semi-furnished",
        "amenities": ["covered parking", "clubhouse", "lift", "power backup"],
        "description": "Spacious three-bedroom family residence on GS Road.",
        "availability_status": "available",
    },
    {
        "listing_reference": "GH-105",
        "title": "Zoo Road Terrace 2BHK",
        "property_type": "apartment",
        "location": "Zoo Road",
        "city": "Guwahati",
        "bedrooms": 2,
        "bathrooms": 2,
        "area_sqft": 1100,
        "price_inr": 6200000,
        "maintenance_inr": 2600,
        "furnishing_status": "furnished",
        "amenities": ["parking", "lift", "intercom"],
        "description": "Corner two-bedroom unit near Zoo Road Tiniali.",
        "availability_status": "reserved",
    },
    {
        "listing_reference": "BLR-201",
        "title": "Indiranagar Courtyard 2BHK",
        "property_type": "apartment",
        "location": "Indiranagar",
        "city": "Bengaluru",
        "bedrooms": 2,
        "bathrooms": 2,
        "area_sqft": 1180,
        "price_inr": 13500000,
        "maintenance_inr": 4500,
        "furnishing_status": "semi-furnished",
        "amenities": ["covered parking", "gym", "lift", "power backup"],
        "description": "Modern two-bedroom apartment five minutes from Indiranagar Metro.",
        "availability_status": "available",
    },
    {
        "listing_reference": "BLR-202",
        "title": "Whitefield Palms 2BHK",
        "property_type": "apartment",
        "location": "Whitefield",
        "city": "Bengaluru",
        "bedrooms": 2,
        "bathrooms": 2,
        "area_sqft": 1220,
        "price_inr": 8800000,
        "maintenance_inr": 3800,
        "furnishing_status": "semi-furnished",
        "amenities": ["covered parking", "swimming pool", "gym", "clubhouse"],
        "description": "Gated community two-bedroom apartment near ITPL Whitefield.",
        "availability_status": "available",
    },
    {
        "listing_reference": "BLR-203",
        "title": "Whitefield Palms 3BHK",
        "property_type": "apartment",
        "location": "Whitefield",
        "city": "Bengaluru",
        "bedrooms": 3,
        "bathrooms": 3,
        "area_sqft": 1680,
        "price_inr": 12800000,
        "maintenance_inr": 5200,
        "furnishing_status": "furnished",
        "amenities": ["covered parking", "swimming pool", "gym", "children play area"],
        "description": "Three-bedroom park-facing apartment inside Whitefield Palms.",
        "availability_status": "available",
    },
    {
        "listing_reference": "BLR-204",
        "title": "HSR Layout Studio",
        "property_type": "studio",
        "location": "HSR Layout",
        "city": "Bengaluru",
        "bedrooms": 1,
        "bathrooms": 1,
        "area_sqft": 640,
        "price_inr": 4800000,
        "maintenance_inr": 1800,
        "furnishing_status": "furnished",
        "amenities": ["two-wheeler parking", "lift", "security"],
        "description": "Compact furnished studio in Sector 2, HSR Layout.",
        "availability_status": "sold",
    },
    {
        "listing_reference": "BLR-205",
        "title": "Koramangala Villa 4BHK",
        "property_type": "villa",
        "location": "Koramangala",
        "city": "Bengaluru",
        "bedrooms": 4,
        "bathrooms": 4,
        "area_sqft": 2900,
        "price_inr": 38500000,
        "maintenance_inr": 8000,
        "furnishing_status": "furnished",
        "amenities": ["private parking", "garden", "solar power", "security"],
        "description": "Independent gated villa in Koramangala 4th Block.",
        "availability_status": "available",
    },
    {
        "listing_reference": "HYD-301",
        "title": "Gachibowli Skyline 2BHK",
        "property_type": "apartment",
        "location": "Gachibowli",
        "city": "Hyderabad",
        "bedrooms": 2,
        "bathrooms": 2,
        "area_sqft": 1240,
        "price_inr": 7600000,
        "maintenance_inr": 3200,
        "furnishing_status": "semi-furnished",
        "amenities": ["covered parking", "gym", "lift", "power backup"],
        "description": "East-facing two-bedroom home close to Financial District.",
        "availability_status": "available",
    },
    {
        "listing_reference": "HYD-302",
        "title": "Gachibowli Skyline 3BHK",
        "property_type": "apartment",
        "location": "Gachibowli",
        "city": "Hyderabad",
        "bedrooms": 3,
        "bathrooms": 3,
        "area_sqft": 1750,
        "price_inr": 11500000,
        "maintenance_inr": 4500,
        "furnishing_status": "furnished",
        "amenities": ["covered parking", "clubhouse", "swimming pool", "gym"],
        "description": "Corner three-bedroom residence with skyline view.",
        "availability_status": "available",
    },
    {
        "listing_reference": "HYD-303",
        "title": "Kondapur Crest 2BHK",
        "property_type": "apartment",
        "location": "Kondapur",
        "city": "Hyderabad",
        "bedrooms": 2,
        "bathrooms": 2,
        "area_sqft": 1120,
        "price_inr": 6800000,
        "maintenance_inr": 2900,
        "furnishing_status": "unfurnished",
        "amenities": ["parking", "lift", "security"],
        "description": "Newly handed-over two-bedroom apartment in Kondapur.",
        "availability_status": "reserved",
    },
    {
        "listing_reference": "HYD-304",
        "title": "Madhapur Breeze 2BHK",
        "property_type": "apartment",
        "location": "Madhapur",
        "city": "Hyderabad",
        "bedrooms": 2,
        "bathrooms": 2,
        "area_sqft": 1160,
        "price_inr": 7400000,
        "maintenance_inr": 3100,
        "furnishing_status": "semi-furnished",
        "amenities": ["covered parking", "lift", "power backup"],
        "description": "Two-bedroom apartment walking distance to Hitec City metro.",
        "availability_status": "available",
    },
    {
        "listing_reference": "HYD-305",
        "title": "Jubilee Garden 3BHK",
        "property_type": "apartment",
        "location": "Jubilee Hills",
        "city": "Hyderabad",
        "bedrooms": 3,
        "bathrooms": 3,
        "area_sqft": 2100,
        "price_inr": 19500000,
        "maintenance_inr": 6000,
        "furnishing_status": "furnished",
        "amenities": ["two covered parking", "clubhouse", "concierge", "gym"],
        "description": "Luxury three-bedroom apartment in Jubilee Hills.",
        "availability_status": "unavailable",
    },
]


def _upcoming_business_days(start_date, count: int = 7):
    days = []
    current = start_date + timedelta(days=1)
    while len(days) < count:
        if current.weekday() < 6:  # Monday–Saturday clinic hours
            days.append(current)
        current += timedelta(days=1)
    return days


async def seed_agent_business_data(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    organization_id: uuid.UUID,
    agent_id: uuid.UUID,
    domain: SeedDomain = "both",
    timezone_name: str = "Asia/Kolkata",
) -> dict[str, int]:
    """Idempotently seed synthetic business records strictly for one authorized agent.

    Never overwrites existing appointments or user-modified property records.
    """
    await set_transaction_identity_and_agent(session, user_id, agent_id)
    now_utc = datetime.now(tz=UTC)
    tz = get_business_tz(timezone_name)
    today_local = now_utc.astimezone(tz).date()

    slots_created = 0
    slots_existing = 0
    props_created = 0
    props_existing = 0

    if domain in ("dental", "both"):
        before_count = int(
            (
                await session.execute(
                    select(func.count(AppointmentSlot.id)).where(
                        AppointmentSlot.agent_id == agent_id
                    )
                )
            ).scalar_one()
        )
        days = _upcoming_business_days(today_local, count=7)
        slot_values: list[dict[str, object]] = []
        for day in days:
            for provider, service, hour, minute, dur_min in _DENTAL_SCHEDULE:
                start_local = datetime.combine(day, time(hour, minute), tzinfo=tz)
                end_local = start_local + timedelta(minutes=dur_min)
                slot_values.append(
                    {
                        "id": uuid.uuid4(),
                        "organization_id": organization_id,
                        "agent_id": agent_id,
                        "provider_name": provider,
                        "service_name": service,
                        "starts_at": start_local.astimezone(UTC),
                        "ends_at": end_local.astimezone(UTC),
                        "is_active": True,
                        "created_at": now_utc,
                        "updated_at": now_utc,
                    }
                )
        inserted_ids = (
            await session.execute(
                pg_insert(AppointmentSlot)
                .values(slot_values)
                .on_conflict_do_nothing(
                    index_elements=["agent_id", "provider_name", "starts_at"]
                )
                .returning(AppointmentSlot.id)
            )
        ).scalars().all()
        slots_created = len(inserted_ids)
        first_slot_id: uuid.UUID | None = inserted_ids[0] if inserted_ids else None
        slots_existing = before_count

        # Seed one occupied sample slot only if we just created it on a fresh agent.
        if first_slot_id is not None:
            idem_key = f"seed_{agent_id.hex[:12]}_demo_01"
            fp = compute_request_fingerprint(
                organization_id=str(organization_id),
                agent_id=str(agent_id),
                slot_id=str(first_slot_id),
                service_name="General consultation",
                customer_name="Demo Patient",
            )
            await session.execute(
                pg_insert(Appointment)
                .values(
                    id=uuid.uuid4(),
                    organization_id=organization_id,
                    agent_id=agent_id,
                    slot_id=first_slot_id,
                    customer_name="Demo Patient",
                    customer_phone=None,
                    booking_reference=generate_booking_reference(),
                    status="confirmed",
                    idempotency_key=idem_key,
                    request_fingerprint=fp,
                    created_at=now_utc,
                    updated_at=now_utc,
                )
                .on_conflict_do_nothing()
            )

    if domain in ("real_estate", "both"):
        before_props = int(
            (
                await session.execute(
                    select(func.count(Property.id)).where(Property.agent_id == agent_id)
                )
            ).scalar_one()
        )
        prop_values = [
            {
                "id": uuid.uuid4(),
                "organization_id": organization_id,
                "agent_id": agent_id,
                "listing_reference": item["listing_reference"],
                "title": item["title"],
                "property_type": item["property_type"],
                "location": item["location"],
                "city": item["city"],
                "bedrooms": item["bedrooms"],
                "bathrooms": item["bathrooms"],
                "area_sqft": item["area_sqft"],
                "price_inr": item["price_inr"],
                "maintenance_inr": item["maintenance_inr"],
                "furnishing_status": item["furnishing_status"],
                "amenities": item["amenities"],
                "description": item["description"],
                "availability_status": item["availability_status"],
                "created_at": now_utc,
                "updated_at": now_utc,
            }
            for item in _SYNTHETIC_PROPERTIES
        ]
        inserted_props = (
            await session.execute(
                pg_insert(Property)
                .values(prop_values)
                .on_conflict_do_nothing(
                    index_elements=["agent_id", "listing_reference"]
                )
                .returning(Property.id)
            )
        ).scalars().all()
        props_created = len(inserted_props)
        props_existing = before_props

    return {
        "slots_created": slots_created,
        "slots_existing": slots_existing,
        "properties_created": props_created,
        "properties_existing": props_existing,
    }
