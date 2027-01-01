"""Safe, idempotent local SmileCare Dental Clinic synthetic seed for latency isolation.

Strictly refuses non-loopback databases. Reuses the real project chunker
(``app.rag.chunking.chunk_document``) and ``GeminiEmbeddingClient``.

By default, only seeds Organization, Agent, and AgentTools (no fake/zero vectors).
Pass ``--with-embeddings`` manually to chunk and embed the synthetic SmileCare
documents using your real ``GEMINI_API_KEY``.

Usage (from backend/ with local DATABASE_URL set):
    uv run python scripts/local_db_seed.py --user-id <SUPABASE_USER_UUID>
    uv run python scripts/local_db_seed.py --user-id <SUPABASE_USER_UUID> --with-embeddings
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import uuid
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.engine import make_url

from app.config import get_settings
from app.db.migration_guard import _ensure_loopback_host
from app.db.models import Agent, AgentTool, Document, DocumentChunk, Organization
from app.db.session import DatabaseManager, set_transaction_identity
from app.rag.chunking import chunk_document
from app.rag.embeddings import GeminiEmbeddingClient
from app.rag.extraction import ExtractedBlock, ExtractedDocument, extract_txt

DENTAL_TOOLS = (
    "search_knowledge",
    "check_appointment_availability",
    "book_appointment",
    "cancel_appointment",
)

SMILECARE_SYSTEM_PROMPT = (
    "You are the friendly receptionist for SmileCare Dental Clinic in Guwahati. "
    "Help callers with clinic information, dental pricing, and booking appointments."
)
SMILECARE_GREETING = "Hello! Thanks for calling SmileCare Dental Clinic."
SMILECARE_VOICE = "aura-2-vesta-en"

_PRICING_GUIDE_TEXT = """# SmileCare Dental Clinic — Service & Pricing Guide

## Consultation Details
Initial dental consultation costs ₹500 for a 20-minute visit with our dentist.
The consultation includes an oral examination, basic diagnosis, and a written treatment plan.
X-rays, blood tests, lab charges, and treatment procedures are billed separately and are not included in the ₹500 consultation fee.
Follow-up review within 7 days for the same issue costs ₹250.

## Clinic Location and Doctors
SmileCare Dental Clinic is located at 2nd Floor, GS Road, Six Mile, Guwahati, Assam 781022, opposite City Plaza.
Free two-wheeler and limited car parking are available behind the building.
Dr. Ananya Sharma (BDS, MDS Endodontics) handles root canals, crowns, and general consultations.
Dr. Rohan Das (BDS, MDS Prosthodontics) handles dental implants, dentures, and cosmetic crowns.
Dr. Meera Nair (BDS) handles routine check-ups, teeth cleaning, scaling, and pediatric dental care.

## Treatment Notes
Root canal treatment costs ₹4,500 per tooth for standard anterior teeth and excludes the dental crown and X-rays.
Teeth cleaning with ultrasonic scaling and polishing costs ₹1,200 per session.
Porcelain-fused-to-metal (PFM) crown costs ₹6,000 per tooth; Zirconia crown costs ₹10,500 per tooth.
Simple tooth extraction costs ₹1,000; surgical wisdom tooth extraction starts at ₹3,500 depending on impaction.
All prices are in INR and exclude any applicable lab rush fees.
"""

_PRICING_TABLE_ROWS: list[list[str]] = [
    ["Initial Consultation", "₹500", "20 min", "Oral exam & treatment plan; X-rays excluded"],
    ["Follow-up Review (7 days)", "₹250", "15 min", "Same concern only"],
    ["Teeth Cleaning & Scaling", "₹1,200", "40 min", "Ultrasonic scaling & polishing"],
    ["Root Canal Treatment", "₹4,500 per tooth", "60 min", "Crown and X-rays excluded"],
    ["PFM Crown", "₹6,000 per tooth", "2 visits", "Standard shade matching included"],
    ["Zirconia Crown", "₹10,500 per tooth", "2 visits", "Metal-free; 5-year clinic warranty"],
    ["Composite Filling", "₹1,500 per tooth", "30 min", "Tooth-colored restoration"],
    ["Simple Extraction", "₹1,000 per tooth", "30 min", "Local anesthesia included"],
    ["Surgical Wisdom Extraction", "₹3,500 onwards", "60 min", "Depends on impaction complexity"],
    ["Teeth Whitening (In-office)", "₹8,000", "60 min", "Full-arch session"],
]

_POLICIES_FAQ_TEXT = """# SmileCare Dental Clinic — Policies & Frequently Asked Questions

## Opening Hours
SmileCare Dental Clinic is open Monday to Saturday from 9:00 AM to 7:00 PM.
Lunch break is from 1:30 PM to 2:30 PM (reception remains open for phone inquiries).
The clinic is closed on Sundays and major public holidays.
Evening slots between 5:00 PM and 7:00 PM fill quickly, so advance booking is recommended.

## Appointment Policies
Walk-ins are accepted based on availability, though pre-booked appointments are prioritized.
Please arrive 10 minutes before your scheduled slot with any prior dental records or prescriptions.
If you are more than 15 minutes late, the slot may be rescheduled to avoid delaying other patients.
Reminders are sent 24 hours before confirmed visits.

## Cancellation and Rescheduling Policy
Appointments can be cancelled or rescheduled free of charge up to 4 hours before the scheduled start time.
Cancellations within 4 hours of the slot or no-shows may attract a ₹200 rescheduling fee on the next visit.
Emergency cases are accommodated free of rescheduling penalties when you inform the clinic promptly.

## Frequently Asked Questions
Q: Do you accept dental insurance?
A: We provide itemized GST invoices and clinical receipts for reimbursement claims with major insurers. Direct cashless billing is currently unavailable.

Q: Is emergency dental care available?
A: Yes, same-day emergency slots are reserved Monday to Saturday during clinic hours for severe toothache, swelling, or trauma. Emergency consultation costs ₹800.

Q: Do you treat children?
A: Yes, Dr. Meera Nair sees children aged 4 and above. Routine pediatric check-ups receive a 10% discount under age 12.

Q: What payment methods do you accept?
A: We accept UPI, debit cards, credit cards, and cash at the front desk.
"""


def _assert_local_db_url(raw_url: str) -> None:
    parsed = make_url(raw_url)
    host = parsed.host or ""
    port = parsed.port or 5432
    _ensure_loopback_host(host, port, label=f"host={host!r} port={port} db={parsed.database!r}")


def _build_pricing_doc() -> ExtractedDocument:
    doc = extract_txt(_PRICING_GUIDE_TEXT.encode("utf-8"), title="SmileCare Service & Pricing Guide")
    doc.blocks.append(
        ExtractedBlock(
            block_type="table",
            text="",
            page_number=2,
            section_title="Dental Pricing Table",
            table_title="SmileCare Treatment Charges (INR)",
            table_headers=["Treatment", "Fee", "Duration", "Inclusions / Exclusions"],
            table_rows=_PRICING_TABLE_ROWS,
            numerical_status="verified",
        )
    )
    doc.page_count = 2
    return doc


def _build_policies_doc() -> ExtractedDocument:
    return extract_txt(_POLICIES_FAQ_TEXT.encode("utf-8"), title="SmileCare Clinic Policies & FAQ")


async def _upsert_document_with_chunks(
    session,
    *,
    user_id: uuid.UUID,
    org_id: uuid.UUID,
    agent_id: uuid.UUID,
    filename: str,
    raw_bytes: bytes,
    extracted: ExtractedDocument,
    embedder: GeminiEmbeddingClient,
    settings,
) -> tuple[bool, int]:
    sha = hashlib.sha256(raw_bytes).hexdigest()
    existing = (
        await session.execute(
            select(Document).where(
                Document.agent_id == agent_id,
                Document.content_sha256 == sha,
                Document.status != "deleting",
            )
        )
    ).scalar_one_or_none()
    if existing is not None and existing.status == "ready":
        return False, existing.chunk_count

    chunks = chunk_document(
        extracted,
        target_tokens=settings.rag_chunk_target_tokens,
        overlap_tokens=settings.rag_chunk_overlap_tokens,
        max_tokens=settings.rag_max_chunk_tokens,
    )
    vectors = await embedder.embed_documents([c.content for c in chunks])
    if len(vectors) != len(chunks):
        raise RuntimeError("Embedding count mismatch.")

    now = datetime.now(timezone.utc)
    if existing is not None:
        await session.delete(existing)
        await session.flush()

    doc_id = uuid.uuid4()
    doc = Document(
        id=doc_id,
        organization_id=org_id,
        agent_id=agent_id,
        uploaded_by=user_id,
        original_filename=filename,
        display_title=extracted.title,
        storage_path=f"local-seed/{org_id}/{agent_id}/{doc_id}/{filename}",
        content_type="text/plain",
        file_size_bytes=len(raw_bytes),
        content_sha256=sha,
        status="ready",
        page_count=extracted.page_count,
        chunk_count=len(chunks),
        processing_started_at=now,
        processed_at=now,
    )
    session.add(doc)
    await session.flush()

    for draft, vec in zip(chunks, vectors, strict=True):
        session.add(
            DocumentChunk(
                id=uuid.uuid4(),
                document_id=doc_id,
                organization_id=org_id,
                agent_id=agent_id,
                chunk_index=draft.chunk_index,
                content=draft.content,
                embedding=vec,
                page_start=draft.page_start,
                page_end=draft.page_end,
                section_title=draft.section_title,
                chunk_type=draft.chunk_type,
                token_count=draft.token_count,
                chunk_metadata=draft.metadata,
                embedding_model=settings.gemini_embedding_model,
            )
        )
    return True, len(chunks)


async def _run(user_id: uuid.UUID, with_embeddings: bool) -> None:
    settings = get_settings()
    if settings.database_url is None:
        raise SystemExit("DATABASE_URL is not set.")
    _assert_local_db_url(settings.database_url.get_secret_value())

    if with_embeddings and not settings.is_gemini_configured:
        raise SystemExit("GEMINI_API_KEY is required when using --with-embeddings.")

    db = DatabaseManager(settings)
    embedder = (
        GeminiEmbeddingClient(
            api_key=settings.gemini_api_key.get_secret_value(),  # type: ignore[union-attr]
            model=settings.gemini_embedding_model,
            dimensions=settings.gemini_embedding_dimensions,
            timeout_seconds=settings.gemini_embedding_timeout_seconds,
        )
        if with_embeddings
        else None
    )

    docs_created = 0
    docs_existing = 0
    chunks_total = 0
    try:
        factory = db.session_factory()
        async with factory() as session:
            async with session.begin():
                await set_transaction_identity(session, user_id)

                org = (
                    await session.execute(
                        select(Organization).where(Organization.owner_id == user_id)
                    )
                ).scalar_one_or_none()
                if org is None:
                    org = Organization(
                        id=uuid.uuid4(),
                        owner_id=user_id,
                        name="SmileCare Demo Org",
                    )
                    session.add(org)
                    await session.flush()

                agent = (
                    await session.execute(
                        select(Agent).where(
                            Agent.organization_id == org.id,
                            Agent.name == "SmileCare Dental Clinic",
                        )
                    )
                ).scalar_one_or_none()
                if agent is None:
                    agent = Agent(
                        id=uuid.uuid4(),
                        organization_id=org.id,
                        name="SmileCare Dental Clinic",
                        system_prompt=SMILECARE_SYSTEM_PROMPT,
                        greeting_message=SMILECARE_GREETING,
                        voice_id=SMILECARE_VOICE,
                        is_active=True,
                    )
                    session.add(agent)
                    await session.flush()

                existing_tools = {
                    t.tool_name: t
                    for t in (
                        await session.execute(
                            select(AgentTool).where(AgentTool.agent_id == agent.id)
                        )
                    )
                    .scalars()
                    .all()
                }
                for tool_name in DENTAL_TOOLS:
                    row = existing_tools.get(tool_name)
                    if row is None:
                        session.add(
                            AgentTool(
                                id=uuid.uuid4(),
                                organization_id=org.id,
                                agent_id=agent.id,
                                tool_name=tool_name,
                                enabled=True,
                            )
                        )
                    elif not row.enabled:
                        row.enabled = True

                if embedder is not None:
                    specs = (
                        (
                            "smilecare_pricing_guide.txt",
                            _PRICING_GUIDE_TEXT.encode("utf-8"),
                            _build_pricing_doc(),
                        ),
                        (
                            "smilecare_policies_faq.txt",
                            _POLICIES_FAQ_TEXT.encode("utf-8"),
                            _build_policies_doc(),
                        ),
                    )
                    for fname, raw_b, extracted in specs:
                        created, n_chunks = await _upsert_document_with_chunks(
                            session,
                            user_id=user_id,
                            org_id=org.id,
                            agent_id=agent.id,
                            filename=fname,
                            raw_bytes=raw_b,
                            extracted=extracted,
                            embedder=embedder,
                            settings=settings,
                        )
                        if created:
                            docs_created += 1
                        else:
                            docs_existing += 1
                        chunks_total += n_chunks

        print(
            f"Local seed complete: org_id={org.id} agent_id={agent.id} "
            f"tools={len(DENTAL_TOOLS)} docs_created={docs_created} "
            f"docs_existing={docs_existing} chunks={chunks_total}"
        )
    finally:
        await db.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Idempotent local-only SmileCare Dental Clinic synthetic seed."
    )
    parser.add_argument("--user-id", required=True, type=uuid.UUID)
    parser.add_argument(
        "--with-embeddings",
        action="store_true",
        help="Chunk and embed synthetic SmileCare docs using Gemini (live API call).",
    )
    args = parser.parse_args()
    asyncio.run(_run(args.user_id, args.with_embeddings))


if __name__ == "__main__":
    main()
