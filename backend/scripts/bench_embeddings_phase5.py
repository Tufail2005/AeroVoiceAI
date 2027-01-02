"""Standalone Phase 5 benchmark: Gemini vs. Cloudflare Workers AI 768-d embeddings.

Read-only benchmark script. Does NOT change production routing, does NOT modify
the database, and never logs or prints API keys or tokens.

Usage:
    cd backend
    uv run python scripts/bench_embeddings_phase5.py
    uv run python scripts/bench_embeddings_phase5.py --runs 3 --user-id <uuid>
"""

from __future__ import annotations

import argparse
import asyncio
import math
import statistics
import sys
import time
import uuid
from dataclasses import dataclass
from typing import Any

import httpx
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.config import Settings, get_settings
from app.db.session import DatabaseManager, normalize_asyncpg_url, set_transaction_identity
from app.rag.embeddings import EmbeddingError, GeminiEmbeddingClient, validate_embedding_vector

CF_MODEL = "@cf/baai/bge-base-en-v1.5"
CF_DIMENSIONS = 768


@dataclass(frozen=True)
class BenchQuery:
    query: str
    kind: str  # "single" | "multi"
    fact_checks: tuple[tuple[str, tuple[str, ...]], ...] = ()


BENCH_QUERIES: tuple[BenchQuery, ...] = (
    BenchQuery(
        "consultation cost",
        "single",
        fact_checks=(("consult_price", ("500",)),),
    ),
    BenchQuery(
        "opening hours",
        "single",
        fact_checks=(
            ("mon_sat_hours", ("monday", "saturday")),
            ("sunday_hours", ("sunday",)),
        ),
    ),
    BenchQuery(
        "clinic location",
        "single",
        fact_checks=(("indiranagar_addr", ("indiranagar",)),),
    ),
    BenchQuery(
        "root canal price",
        "single",
        fact_checks=(("root_canal_price", ("4,500", "4500")),),
    ),
    BenchQuery(
        "teeth cleaning fee",
        "single",
        fact_checks=(("cleaning_fee", ("1,200", "1200")),),
    ),
    BenchQuery(
        "cancellation policy",
        "single",
        fact_checks=(("cancel_policy", ("cancel", "24")),),
    ),
    BenchQuery(
        "dental crown cost",
        "single",
        fact_checks=(("crown_cost", ("6,000", "6000")),),
    ),
    BenchQuery(
        "What are your opening hours and where is the clinic located?",
        "multi",
        fact_checks=(
            ("mon_sat_hours", ("monday", "saturday")),
            ("sunday_hours", ("sunday",)),
            ("indiranagar_addr", ("indiranagar",)),
        ),
    ),
    BenchQuery(
        "How much is a root canal and does it include a crown?",
        "multi",
        fact_checks=(
            ("root_canal_price", ("4,500", "4500")),
            ("crown_cost", ("6,000", "6000")),
        ),
    ),
    BenchQuery(
        "Do you treat children and accept insurance?",
        "multi",
        fact_checks=(
            ("insurance", ("insurance",)),
        ),
    ),
)


@dataclass(frozen=True)
class ChunkRow:
    chunk_id: str
    document_title: str
    section_title: str | None
    content: str
    embedding_model: str | None
    stored_embedding: list[float] | None


def _cosine_sim(a: list[float], b: list[float]) -> float:
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b, strict=True):
        dot += x * y
        na += x * x
        nb += y * y
    denom = math.sqrt(na) * math.sqrt(nb)
    return dot / denom if denom > 0.0 else 0.0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


class CloudflareEmbeddingClient:
    """Minimal read-only async client for Cloudflare Workers AI BGE 768-d embeddings."""

    def __init__(
        self,
        *,
        account_id: str,
        api_token: str,
        model: str = CF_MODEL,
        pooling: str | None = None,
        timeout_seconds: float = 10.0,
    ) -> None:
        self._account_id = account_id
        self._api_token = api_token
        self._model = model
        self._pooling = pooling
        self._timeout = timeout_seconds
        self._client = httpx.AsyncClient(
            timeout=timeout_seconds,
            limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
        )

    @property
    def label(self) -> str:
        return f"cf:{self._model}({self._pooling or 'mean'})"

    async def close(self) -> None:
        await self._client.aclose()

    def _endpoint(self) -> str:
        return f"https://api.cloudflare.com/client/v4/accounts/{self._account_id}/ai/run/{self._model}"

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        payload: dict[str, Any] = {"text": texts}
        if self._pooling is not None:
            payload["pooling"] = self._pooling
        resp = await self._client.post(
            self._endpoint(),
            headers={
                "Authorization": f"Bearer {self._api_token}",
                "Content-Type": "application/json",
            },
            json=payload,
        )
        if resp.status_code != 200:
            raise EmbeddingError(
                "cf_embedding_http_error",
                f"Cloudflare returned HTTP {resp.status_code}",
            )
        body = resp.json()
        data = body.get("result", {}).get("data")
        if not isinstance(data, list) or len(data) != len(texts):
            raise EmbeddingError(
                "cf_embedding_malformed",
                "Cloudflare returned unexpected embedding payload shape.",
            )
        return [validate_embedding_vector(v, expected_dimensions=CF_DIMENSIONS) for v in data]

    async def embed_query(self, query: str) -> list[float]:
        return (await self.embed_batch([query]))[0]


def _parse_pgvector_text(raw: Any) -> list[float] | None:
    if raw is None:
        return None
    if isinstance(raw, list):
        return [float(x) for x in raw]
    s = str(raw).strip()
    if not (s.startswith("[") and s.endswith("]")):
        return None
    try:
        return [float(x) for x in s[1:-1].split(",") if x.strip()]
    except ValueError:
        return None


async def _resolve_smilecare_owner_id(settings: Settings) -> uuid.UUID | None:
    """Resolve SmileCare agent's owner_id read-only via migration URL if available."""
    if settings.migration_database_url is None:
        return None
    raw = settings.migration_database_url.get_secret_value()
    url, connect_args = normalize_asyncpg_url(raw)
    engine = create_async_engine(url, connect_args=connect_args)
    try:
        async with engine.connect() as conn:
            res = await conn.execute(
                text(
                    """
                    SELECT o.owner_id
                    FROM public.documents d
                    INNER JOIN public.organizations o ON o.id = d.organization_id
                    WHERE d.status = 'ready'
                    LIMIT 1
                    """
                )
            )
            owner = res.scalar_one_or_none()
            return uuid.UUID(str(owner)) if owner is not None else None
    finally:
        await engine.dispose()


async def _fetch_chunks_with_rls(
    db: DatabaseManager,
    user_id: uuid.UUID | None,
) -> list[ChunkRow]:
    """Fetch existing SmileCare chunks read-only with RLS preserved."""
    factory = db.session_factory()
    async with factory() as session:
        async with session.begin():
            if user_id is not None:
                await set_transaction_identity(session, user_id)

            res = await session.execute(
                text(
                    """
                    SELECT
                        c.id::text AS chunk_id,
                        d.display_title AS document_title,
                        c.section_title,
                        c.content,
                        c.embedding_model,
                        c.embedding::text AS embedding_text
                    FROM public.document_chunks c
                    INNER JOIN public.documents d
                        ON d.id = c.document_id
                       AND d.agent_id = c.agent_id
                       AND d.organization_id = c.organization_id
                    WHERE d.status = 'ready'
                    ORDER BY d.display_title ASC, c.chunk_index ASC
                    """
                )
            )
            rows: list[ChunkRow] = []
            for r in res.mappings().all():
                rows.append(
                    ChunkRow(
                        chunk_id=r["chunk_id"],
                        document_title=r["document_title"],
                        section_title=r["section_title"],
                        content=r["content"],
                        embedding_model=r["embedding_model"],
                        stored_embedding=_parse_pgvector_text(r["embedding_text"]),
                    )
                )
            return rows


def _rank_top_k(query_vec: list[float], chunks: list[ChunkRow], chunk_vecs: list[list[float]], k: int = 5) -> list[int]:
    scored = [(_cosine_sim(query_vec, cv), i) for i, cv in enumerate(chunk_vecs)]
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [i for _, i in scored[:k]]


def _check_facts(bq: BenchQuery, chunks: list[ChunkRow], top5_indices: list[int]) -> list[tuple[str, bool]]:
    blob = "\n".join(
        f"{chunks[i].document_title} {chunks[i].section_title or ''} {chunks[i].content}"
        for i in top5_indices
    ).lower()
    results: list[tuple[str, bool]] = []
    for name, needles in bq.fact_checks:
        found = all(n.lower() in blob for n in needles) if name == "mon_sat_hours" else any(
            n.lower() in blob for n in needles
        )
        results.append((name, found))
    return results


async def _bench_provider_latency(
    name: str,
    embed_fn: Any,
    queries: tuple[BenchQuery, ...],
    runs: int,
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    # 1 warmup call
    try:
        await embed_fn("warmup clinic query")
    except Exception as exc:
        print(f"  [warmup warning] {name}: {type(exc).__name__}: {exc}")

    latencies: list[float] = []
    errors = 0
    total = 0
    last_vectors: dict[str, list[float]] = {}

    for _ in range(runs):
        for bq in queries:
            total += 1
            t0 = time.perf_counter()
            try:
                vec = await embed_fn(bq.query)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                latencies.append(elapsed_ms)
                last_vectors[bq.query] = vec
            except Exception:
                errors += 1

    stats = {
        "name": name,
        "total": total,
        "errors": errors,
        "error_rate_pct": round((errors / total) * 100.0, 1) if total else 0.0,
        "min_ms": round(min(latencies), 1) if latencies else 0.0,
        "median_ms": round(statistics.median(latencies), 1) if latencies else 0.0,
        "p95_ms": round(_percentile(latencies, 95.0), 1) if latencies else 0.0,
    }
    return stats, last_vectors


async def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 5 embedding benchmark (read-only)")
    parser.add_argument("--runs", type=int, default=2, help="Timed runs per query per provider (default: 2)")
    parser.add_argument("--user-id", type=str, default=None, help="Optional owner user UUID for RLS scoping")
    args = parser.parse_args()

    settings = get_settings()
    if not settings.is_gemini_configured:
        print("ERROR: GEMINI_API_KEY is not configured.", file=sys.stderr)
        return 1
    if not settings.is_cloudflare_configured:
        print("ERROR: CLOUDFLARE_ACCOUNT_ID / CLOUDFLARE_API_TOKEN not configured.", file=sys.stderr)
        return 1

    user_uuid = uuid.UUID(args.user_id) if args.user_id else None

    gemini_client = GeminiEmbeddingClient(
        api_key=settings.gemini_api_key.get_secret_value(),  # type: ignore[union-attr]
        model=settings.gemini_embedding_model,
        dimensions=settings.gemini_embedding_dimensions,
        timeout_seconds=settings.gemini_embedding_timeout_seconds,
        cache_maxsize=0,
    )
    cf_account = settings.cloudflare_account_id.get_secret_value()  # type: ignore[union-attr]
    cf_token = settings.cloudflare_api_token.get_secret_value()  # type: ignore[union-attr]
    cf_mean_client = CloudflareEmbeddingClient(
        account_id=cf_account,
        api_token=cf_token,
        pooling=None,
        timeout_seconds=10.0,
    )
    cf_cls_client = CloudflareEmbeddingClient(
        account_id=cf_account,
        api_token=cf_token,
        pooling="cls",
        timeout_seconds=10.0,
    )

    chunks: list[ChunkRow] = []
    db_status = "not configured"
    db: DatabaseManager | None = None
    if settings.is_database_configured:
        try:
            if user_uuid is None:
                user_uuid = await _resolve_smilecare_owner_id(settings)
            db = DatabaseManager(settings)
            chunks = await _fetch_chunks_with_rls(db, user_uuid)
            db_status = f"loaded {len(chunks)} chunks (read-only, RLS preserved)"
        except Exception as exc:
            db_status = f"unavailable ({type(exc).__name__})"

    print(f"DB status: {db_status}")
    print(f"Queries: {len(BENCH_QUERIES)} | Runs per query: {args.runs} (+1 warmup per provider)")

    try:
        g_stats, g_vecs = await _bench_provider_latency(
            f"gemini:{settings.gemini_embedding_model}",
            gemini_client.embed_query,
            BENCH_QUERIES,
            args.runs,
        )
        cf_mean_stats, cf_mean_vecs = await _bench_provider_latency(
            cf_mean_client.label,
            cf_mean_client.embed_query,
            BENCH_QUERIES,
            args.runs,
        )
        cf_cls_stats, cf_cls_vecs = await _bench_provider_latency(
            cf_cls_client.label,
            cf_cls_client.embed_query,
            BENCH_QUERIES,
            args.runs,
        )

        # In-memory retrieval quality check (no DB writes).
        overlap_summary: dict[str, dict[str, Any]] = {}
        fact_summary: dict[str, tuple[int, int]] = {}
        if chunks:
            doc_texts = [c.content for c in chunks]
            g_chunk_vecs: list[list[float]] = []
            if all(
                c.stored_embedding is not None and len(c.stored_embedding) == settings.gemini_embedding_dimensions
                for c in chunks
            ):
                g_chunk_vecs = [c.stored_embedding for c in chunks if c.stored_embedding is not None]
            else:
                g_chunk_vecs = await gemini_client.embed_documents(
                    [(c.document_title, c.content) for c in chunks]
                )

            cf_mean_chunk_vecs = await cf_mean_client.embed_batch(doc_texts)
            cf_cls_chunk_vecs = await cf_cls_client.embed_batch(doc_texts)

            provider_data = [
                (g_stats["name"], g_vecs, g_chunk_vecs),
                (cf_mean_stats["name"], cf_mean_vecs, cf_mean_chunk_vecs),
                (cf_cls_stats["name"], cf_cls_vecs, cf_cls_chunk_vecs),
            ]

            g_top3_by_q: dict[str, set[int]] = {}
            g_top5_by_q: dict[str, set[int]] = {}

            for p_name, q_vecs, c_vecs in provider_data:
                facts_hit = 0
                facts_total = 0
                t3_overlaps: list[float] = []
                t5_overlaps: list[float] = []
                for bq in BENCH_QUERIES:
                    qv = q_vecs.get(bq.query)
                    if qv is None:
                        continue
                    top5 = _rank_top_k(qv, chunks, c_vecs, k=5)
                    top3 = top5[:3]
                    if p_name == g_stats["name"]:
                        g_top3_by_q[bq.query] = set(top3)
                        g_top5_by_q[bq.query] = set(top5)
                    else:
                        g3 = g_top3_by_q.get(bq.query, set())
                        g5 = g_top5_by_q.get(bq.query, set())
                        if g3:
                            t3_overlaps.append(len(g3 & set(top3)) / min(3, len(g3)))
                        if g5:
                            t5_overlaps.append(len(g5 & set(top5)) / min(5, len(g5)))
                    for _, ok in _check_facts(bq, chunks, top5):
                        facts_total += 1
                        if ok:
                            facts_hit += 1
                fact_summary[p_name] = (facts_hit, facts_total)
                if p_name != g_stats["name"]:
                    overlap_summary[p_name] = {
                        "top3_overlap_pct": round(statistics.mean(t3_overlaps) * 100.0, 1) if t3_overlaps else 0.0,
                        "top5_overlap_pct": round(statistics.mean(t5_overlaps) * 100.0, 1) if t5_overlaps else 0.0,
                    }

        print("\n=== Phase 5 Embedding Benchmark Results ===")
        header = f"{'Provider':<40} | {'Min':>6} | {'Med':>6} | {'P95':>6} | {'Err%':>5} | {'Top-5 Facts':>11} | {'Top-3/5 Ovlp':>13}"
        print(header)
        print("-" * len(header))
        for st in (g_stats, cf_mean_stats, cf_cls_stats):
            pname = st["name"]
            fh, ft = fact_summary.get(pname, (0, 0))
            fact_str = f"{fh}/{ft} ({round(fh / ft * 100.0, 1)}%)" if ft else "n/a"
            if pname in overlap_summary:
                ov = overlap_summary[pname]
                ov_str = f"{ov['top3_overlap_pct']}%/{ov['top5_overlap_pct']}%"
            else:
                ov_str = "baseline"
            print(
                f"{pname:<40} | {st['min_ms']:>6.1f} | {st['median_ms']:>6.1f} | {st['p95_ms']:>6.1f} | "
                f"{st['error_rate_pct']:>5.1f} | {fact_str:>11} | {ov_str:>13}"
            )
        if chunks:
            print("\n--- Per-query Top-5 Fact Recall ---")
            for bq in BENCH_QUERIES:
                if not bq.fact_checks:
                    continue
                parts: list[str] = []
                for p_name, q_vecs, c_vecs in provider_data:
                    qv = q_vecs.get(bq.query)
                    if qv is None:
                        continue
                    top5 = _rank_top_k(qv, chunks, c_vecs, k=5)
                    checks = _check_facts(bq, chunks, top5)
                    badge = ", ".join(f"{k}={'OK' if v else 'MISS'}" for k, v in checks)
                    short = "gemini" if p_name.startswith("gemini:") else p_name.split("(")[-1].rstrip(")")
                    parts.append(f"{short}:[{badge}]")
                print(f"  {bq.query!r} -> " + " | ".join(parts))
    finally:
        await gemini_client.close()
        await cf_mean_client.close()
        await cf_cls_client.close()
        if db is not None:
            await db.dispose()

    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
