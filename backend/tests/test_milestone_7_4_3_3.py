"""Milestone 7.4.3.3 — Adaptive RAG Evidence Integrity regression tests."""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock

import pytest

from app.rag.retrieval import (
    RetrievedChunk,
    RetrievalResult,
    assess_evidence,
    format_knowledge_context,
    select_adaptive_context,
)


def _mk(
    cid: int,
    content: str,
    *,
    doc_id: str = "d1",
    doc_title: str = "Clinic Guide",
    section: str = "Pricing",
    ctype: str = "text",
    dist: float = 0.25,
    fts: float = 0.2,
    page: int = 1,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"c{cid}",
        document_id=doc_id,
        document_title=doc_title,
        content=content,
        page_start=page,
        page_end=page,
        section_title=section,
        chunk_type=ctype,
        semantic_distance=dist,
        fts_rank=fts,
        rrf_score=round(0.03 - cid * 0.002, 4),
    )


def test_relevant_exclusion_at_rank_3() -> None:
    chunks = [
        _mk(1, "Root canal treatment starts at INR 4,500.", dist=0.22),
        _mk(2, "Root canal treatment usually takes two visits.", dist=0.28, section="Procedures"),
        _mk(3, "Crown is excluded from the root canal price.", dist=0.31),
        _mk(4, "Parking is available behind the clinic.", dist=0.45, section="Access"),
        _mk(5, "Dental cleaning excludes polishing.", dist=0.50, section="Cleaning"),
    ]
    sel, meta = select_adaptive_context(chunks, query="How much is a root canal?", target_k=3, max_k=5)
    ids = [c.chunk_id for c in sel]
    assert ids == ["c1", "c3"]
    assert [c.source_label for c in sel] == ["S1", "S2"]
    assert "evidence_exclusion" in meta["signals"]


def test_relevant_exclusion_at_rank_4_non_contiguous() -> None:
    """Exact prompt scenario: preserve ranks 1 and 4, exclude ranks 3 and 5."""
    chunks = [
        _mk(1, "Root canal starts at INR 4500.", dist=0.22),
        _mk(2, "Root canal treatment duration is typically two visits.", dist=0.27, section="Procedures"),
        _mk(3, "General consultation fee is INR 500.", dist=0.30, section="Consultation"),
        _mk(4, "Crown excluded from root canal price.", dist=0.34),
        _mk(5, "Unrelated dental cleaning restrictions apply after scaling.", dist=0.48, section="Cleaning"),
    ]
    sel, meta = select_adaptive_context(chunks, query="How much is a root canal?", target_k=3, max_k=5)
    assert [c.chunk_id for c in sel] == ["c1", "c4"]
    assert [c.source_label for c in sel] == ["S1", "S2"]
    assert meta["reason"] == "evidence_preserved"


def test_relevant_exclusion_at_rank_5() -> None:
    chunks = [
        _mk(1, "Root canal starts at INR 4500.", dist=0.22),
        _mk(2, "Root canal treatment takes two visits.", dist=0.27, section="Procedures"),
        _mk(3, "General consultation fee is INR 500.", dist=0.30, section="Consultation"),
        _mk(4, "Clinic is open Monday to Saturday.", dist=0.35, section="Hours"),
        _mk(5, "Crown is excluded from the root canal price.", dist=0.38),
    ]
    sel, meta = select_adaptive_context(chunks, query="How much is a root canal?", target_k=3, max_k=5)
    assert [c.chunk_id for c in sel] == ["c1", "c5"]
    assert [c.source_label for c in sel] == ["S1", "S2"]


def test_unrelated_exclusion_at_rank_5_is_not_included() -> None:
    chunks = [
        _mk(1, "SmileCare Clinic is open Monday to Saturday from 9 AM to 7 PM.", dist=0.18, section="Hours"),
        _mk(2, "Parking is free behind the building.", dist=0.42, section="Access"),
        _mk(3, "UPI and cards accepted.", dist=0.48, section="Payments"),
        _mk(4, "Consultation takes 20 minutes.", dist=0.52, section="Procedures"),
        _mk(5, "Whitening discount excludes weekend bookings.", dist=0.56, section="Promotions"),
    ]
    sel, meta = select_adaptive_context(chunks, query="What are your opening hours?", target_k=3, max_k=5)
    assert [c.chunk_id for c in sel] == ["c1"]
    assert "evidence_exclusion" not in meta["signals"]
    assert meta["reason"] == "dominant_single_chunk"


def test_same_document_unrelated_section_excluded() -> None:
    chunks = [
        _mk(1, "Root canal starts at INR 4500.", doc_id="same-doc", section="Endodontics", dist=0.20),
        _mk(2, "Dental cleaning excludes fluoride polish and scaling.", doc_id="same-doc", section="Hygiene", dist=0.36),
        _mk(3, "Whitening packages exclude sensitivity gel.", doc_id="same-doc", section="Cosmetic", dist=0.40),
        _mk(4, "Braces require monthly adjustments.", doc_id="same-doc", section="Orthodontics", dist=0.44),
        _mk(5, "Parking is closed on Sundays.", doc_id="same-doc", section="Access", dist=0.50),
    ]
    sel, _meta = select_adaptive_context(chunks, query="How much is a root canal?", target_k=3, max_k=5)
    ids = [c.chunk_id for c in sel]
    assert "c1" in ids
    assert "c2" not in ids
    assert "c3" not in ids
    assert "c5" not in ids


def test_multiple_contradictory_prices_preserved() -> None:
    chunks = [
        _mk(1, "2 BHK maintenance fee is INR 3,500 per month at Skyline Towers.", dist=0.22),
        _mk(2, "Parking is in basement B1.", dist=0.35, section="Amenities"),
        _mk(3, "Security deposit is 2 months rent.", dist=0.40, section="Lease"),
        _mk(4, "2 BHK maintenance fee is INR 4,200 per month at Skyline Towers.", dist=0.24),
        _mk(5, "2 BHK maintenance fee is INR 4,800 per month at Skyline Towers.", dist=0.28),
    ]
    sel, meta = select_adaptive_context(chunks, query="What is the maintenance fee?", target_k=3, max_k=5)
    ids = [c.chunk_id for c in sel]
    assert "c1" in ids and "c4" in ids and "c5" in ids
    assert "conflicting_evidence" in meta["signals"]


def test_cross_document_relevant_exclusion_preserved_with_provenance() -> None:
    chunks = [
        _mk(1, "Root canal treatment starts at INR 4,500.", doc_id="doc-pricing", doc_title="Price List", section="Pricing", dist=0.21),
        _mk(2, "Clinic address is MG Road.", doc_id="doc-info", doc_title="Clinic Info", section="Location", dist=0.34),
        _mk(3, "Parking is free.", doc_id="doc-info", doc_title="Clinic Info", section="Access", dist=0.40),
        _mk(4, "Root canal pricing excludes the porcelain crown and anesthesia.", doc_id="doc-terms", doc_title="Terms PDF", section="Exclusions", page=3, dist=0.32),
        _mk(5, "Bleaching excludes home kit.", doc_id="doc-terms", doc_title="Terms PDF", section="Cosmetic", page=5, dist=0.48),
    ]
    sel, _meta = select_adaptive_context(chunks, query="How much is a root canal?", target_k=3, max_k=5)
    assert [c.chunk_id for c in sel] == ["c1", "c4"]
    assert sel[0].document_id == "doc-pricing"
    assert sel[0].document_title == "Price List"
    assert sel[1].document_id == "doc-terms"
    assert sel[1].document_title == "Terms PDF"
    assert sel[1].page_start == 3
    assert [c.source_label for c in sel] == ["S1", "S2"]


def test_opening_hour_exceptions_preserved() -> None:
    chunks = [
        _mk(1, "Clinic is open Monday to Saturday from 9:00 AM to 7:00 PM.", dist=0.19, section="Hours"),
        _mk(2, "Cleaning costs INR 1,200.", dist=0.36, section="Pricing"),
        _mk(3, "Parking is behind the building.", dist=0.42, section="Access"),
        _mk(4, "Clinic is closed on Sundays and public festival holidays.", dist=0.30, section="Hours"),
        _mk(5, "Dental cleaning excludes polishing.", dist=0.50, section="Cleaning"),
    ]
    sel, meta = select_adaptive_context(chunks, query="What are your opening hours?", target_k=3, max_k=5)
    assert [c.chunk_id for c in sel] == ["c1", "c4"]
    assert "opening_hour_exception" in meta["signals"]


def test_cancellation_restrictions_preserved() -> None:
    chunks = [
        _mk(1, "Appointments can be cancelled free of charge.", dist=0.20, section="Policy"),
        _mk(2, "Cleaning costs INR 1,200.", dist=0.38, section="Pricing"),
        _mk(3, "Parking is free.", dist=0.45, section="Access"),
        _mk(4, "Late cancellations with less than 24 hours notice incur a INR 300 penalty.", dist=0.30, section="Policy"),
        _mk(5, "Root canal excludes crown.", dist=0.52, section="Pricing"),
    ]
    sel, meta = select_adaptive_context(chunks, query="What is the cancellation policy?", target_k=3, max_k=5)
    assert [c.chunk_id for c in sel] == ["c1", "c4"]
    assert "cancellation_restriction" in meta["signals"]


def test_single_fact_query_stays_compact() -> None:
    chunks = [
        _mk(1, "SmileCare Dental Clinic is open Monday to Saturday from 9:00 AM to 7:00 PM.", dist=0.18, section="Hours"),
        _mk(2, "Teeth cleaning costs INR 1,200.", dist=0.45, section="Pricing"),
        _mk(3, "Parking is available behind the clinic.", dist=0.50, section="Access"),
    ]
    sel, meta = select_adaptive_context(chunks, query="What are your opening hours?", target_k=3, max_k=5)
    assert len(sel) == 1
    assert meta["reason"] == "dominant_single_chunk"


def test_pricing_followup_preserves_exclusions() -> None:
    chunks = [
        _mk(1, "Consultation fee is INR 500.", dist=0.22, section="Pricing"),
        _mk(2, "Parking is free.", dist=0.38, section="Access"),
        _mk(3, "UPI accepted.", dist=0.42, section="Payments"),
        _mk(4, "Consultation fee covers examination only and excludes X-rays and treatment.", dist=0.29, section="Pricing"),
        _mk(5, "Dental cleaning excludes polishing.", dist=0.50, section="Cleaning"),
    ]
    sel, meta = select_adaptive_context(chunks, query="Does that include X-rays?", target_k=3, max_k=5)
    ids = [c.chunk_id for c in sel]
    assert "c1" in ids and "c4" in ids
    assert "c5" not in ids
    assert "followup" in meta["signals"]


def test_real_estate_maintenance_exclusions_preserved() -> None:
    chunks = [
        _mk(1, "2 BHK maintenance is INR 3,500 per month at Skyline Towers.", doc_id="re1", section="Fees", dist=0.22),
        _mk(2, "Gym opens at 6 AM.", doc_id="re1", section="Amenities", dist=0.38),
        _mk(3, "Swimming pool is on the terrace.", doc_id="re1", section="Amenities", dist=0.44),
        _mk(4, "Skyline Towers maintenance excludes water tanker surcharge and GST.", doc_id="re1", section="Fees", dist=0.30),
        _mk(5, "Commercial shop lease excludes signage.", doc_id="re1", section="Commercial", dist=0.49),
    ]
    sel, _meta = select_adaptive_context(chunks, query="What is the maintenance fee?", target_k=3, max_k=5)
    assert [c.chunk_id for c in sel] == ["c1", "c4"]


def test_missing_information_returns_insufficient() -> None:
    chunks = [
        _mk(1, "Parking is free behind the building.", dist=0.68, fts=0.01, section="Access"),
        _mk(2, "We accept UPI and cards.", dist=0.72, fts=0.01, section="Payments"),
    ]
    sel, _meta = select_adaptive_context(chunks, query="What is your international warranty policy?", target_k=3, max_k=5)
    assert assess_evidence(sel, query="What is your international warranty policy?", semantic_available=True) == "insufficient"


def test_budget_overflow_flags_limited_evidence_state() -> None:
    chunks = [
        _mk(1, "Root canal starts at INR 4,500.", dist=0.20),
        _mk(2, "Root canal excludes crown.", dist=0.22),
        _mk(3, "Root canal excludes anesthesia surcharge.", dist=0.24),
        _mk(4, "Root canal excludes GST tax.", dist=0.26),
    ]
    sel, meta = select_adaptive_context(chunks, query="How much is a root canal?", target_k=2, max_k=2)
    assert len(sel) == 2
    assert meta["evidence_truncated"] is True
    assert meta["omitted_material_count"] == 2
    assert meta["reason"] == "limited_by_context_budget"

    formatted = format_knowledge_context(
        RetrievalResult(
            status="weak",
            chunks=sel,
            adaptive_selection_reason=meta["reason"],
            adaptive_signals=meta["signals"],
        )
    )
    assert "do not present any price or policy above as comprehensive" in formatted.lower()
