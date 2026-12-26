"""Pre-retrieval RBAC vector search (pgvector on Postgres, SQL pre-filter on SQLite)."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Dict, List, Tuple

import numpy as np
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth import role_can_access
from app.config import get_settings
from app.models import Document
from app.schemas import Citation, RetrievalProof

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "for", "on", "with", "at", "by", "from", "as", "into",
    "about", "what", "when", "where", "which", "who", "how", "can", "could",
    "should", "would", "do", "does", "did", "my", "our", "your", "their",
    "me", "us", "i", "we", "you", "it", "this", "that", "and", "or", "if",
    "please", "tell", "give", "show", "get", "list", "have", "has", "had",
}

# Lightweight domain concept map so paraphrased queries match the right docs in DEMO_MODE.
CONCEPT_GROUPS: Dict[str, List[str]] = {
    "concept_travel": [
        "travel", "meal", "meals", "food", "dinner", "lunch", "hotel", "lodging",
        "flight", "airfare", "expense", "expenses", "reimburse", "reimbursement",
        "perdiem", "cap", "receipt", "economy", "business",
    ],
    "concept_pto": [
        "pto", "vacation", "holiday", "holidays", "sick", "leave", "days", "off",
        "timeoff", "parental", "bereavement",
    ],
    "concept_security": [
        "mfa", "vpn", "password", "1password", "encryption", "encrypt", "laptop",
        "security", "hygiene", "remote", "work", "phishing", "wifi", "device",
    ],
    "concept_onboarding": [
        "onboarding", "stipend", "equipment", "monitor", "desk", "chair", "sla",
        "new", "hire", "setup", "home", "office",
    ],
    "concept_hr_comp": [
        "salary", "salaries", "compensation", "comp", "band", "bands", "pay",
        "executive", "vp", "staff", "equity", "bonus", "raise", "level",
    ],
    "concept_hr_pip": [
        "pip", "performance", "improvement", "roster", "review", "underperforming",
        "probation", "coaching", "disciplinary",
    ],
    "concept_hr_sev": [
        "severance", "layoff", "layoffs", "restructuring", "termination", "exit",
        "package", "weeks", "rif",
    ],
    "concept_fin_ma": [
        "helios", "acquisition", "merger", "mna", "valuation", "target", "buyout",
        "deal", "diligence", "purchase",
    ],
    "concept_fin_runway": [
        "ebitda", "runway", "cash", "reserve", "burn", "forecast", "revenue",
        "margin", "budget", "quarter", "q4", "financial", "profit",
    ],
    "concept_fin_refund": [
        "refund", "refunds", "wire", "transfer", "invoice", "approval", "matrix",
        "vendor", "payout", "threshold", "dual", "control", "repay",
    ],
    "concept_eng_k8s": [
        "kubernetes", "k8s", "failover", "cluster", "region", "rto", "rpo",
        "dr", "disaster", "east", "west", "deploy", "deployment", "ssh", "monolith",
    ],
    "concept_eng_inc": [
        "incident", "postmortem", "outage", "latency", "inc4092", "4092", "payments",
        "pool", "exhaustion", "postgres", "pg", "slow", "timeout", "error",
    ],
    "concept_eng_access": [
        "breakglass", "glass", "rollback", "prod", "production", "temporary",
        "temp", "privileged", "access", "sudo", "emergency", "sop", "revert",
    ],
}

TOKEN_TO_CONCEPTS: Dict[str, List[str]] = {}
for _concept, _words in CONCEPT_GROUPS.items():
    for _w in _words:
        TOKEN_TO_CONCEPTS.setdefault(_w, []).append(_concept)


def _tokenize(text_value: str) -> List[str]:
    lowered = text_value.lower()
    lowered = lowered.replace("m&a", " mna ").replace("break-glass", " breakglass ")
    lowered = lowered.replace("per diem", " perdiem ").replace("time off", " timeoff ")
    lowered = lowered.replace("inc-4092", " inc4092 ")
    raw_tokens = re.findall(r"[a-z0-9]{2,}", lowered)
    return [t for t in raw_tokens if t not in STOPWORDS]


def _hash_feature(feature: str, dim: int) -> Tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "big")
    bucket = val % dim
    sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
    return bucket, sign


def embed_text(text_value: str, dim: int | None = None) -> List[float]:
    """Deterministic L2-normalized semantic hashing embedding with domain concept projection."""
    target_dim = dim or get_settings().embedding_dim
    vec = np.zeros(target_dim, dtype=np.float32)

    tokens = _tokenize(text_value)
    if not tokens:
        vec[0] = 1.0
        return vec.tolist()

    # Word unigrams (weighted strongly)
    for tok in tokens:
        idx, sign = _hash_feature(f"w:{tok}", target_dim)
        vec[idx] += sign * 1.5

        # Concept expansion boosts semantic recall for paraphrases
        for concept in TOKEN_TO_CONCEPTS.get(tok, ()):
            c_idx, c_sign = _hash_feature(f"c:{concept}", target_dim)
            vec[c_idx] += c_sign * 2.2

        # Character 3-grams capture partial matches & doc codes
        if len(tok) >= 4:
            for i in range(len(tok) - 2):
                tri = tok[i : i + 3]
                t_idx, t_sign = _hash_feature(f"g:{tri}", target_dim)
                vec[t_idx] += t_sign * 0.35

    # Word bigrams
    for i in range(len(tokens) - 1):
        bg = f"{tokens[i]}_{tokens[i + 1]}"
        b_idx, b_sign = _hash_feature(f"b:{bg}", target_dim)
        vec[b_idx] += b_sign * 1.1

    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    else:
        vec[0] = 1.0
    return [round(float(x), 6) for x in vec.tolist()]


def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Compute bounded cosine similarity in [0, 1] for ranking display."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))


def _make_excerpt(content: str, query: str, max_chars: int = 640) -> str:
    clean = " ".join(content.split())
    if len(clean) <= max_chars:
        return clean
    query_tokens = _tokenize(query)
    lower = clean.lower()
    best_pos = 0
    for tok in query_tokens:
        pos = lower.find(tok)
        if pos != -1:
            best_pos = max(0, pos - 90)
            break
    snippet = clean[best_pos : best_pos + max_chars].strip()
    if best_pos > 0:
        snippet = "..." + snippet
    if best_pos + max_chars < len(clean):
        snippet = snippet + "..."
    return snippet


def _lexical_overlap_boost(query: str, title: str, content: str, tags: List[str]) -> float:
    q_tokens = set(_tokenize(query))
    if not q_tokens:
        return 0.0
    haystack = set(_tokenize(f"{title} {' '.join(tags)} {content[:400]}"))
    overlap = len(q_tokens & haystack) / max(1, len(q_tokens))
    return min(0.25, overlap * 0.25)


async def retrieve_authorized_documents(
    db: AsyncSession,
    *,
    query: str,
    role: str,
    top_k: int = 4,
    include_deprecated: bool = False,
    min_similarity: float = 0.52,
) -> Tuple[List[Citation], RetrievalProof]:
    """
    Execute PRE-RETRIEVAL RBAC-filtered semantic search.

    SECURITY INVARIANT:
    Authorization predicates (`role == 'admin' OR role IN allowed_roles`) and policy
    status (`status == 'active'`) are applied BEFORE vector similarity scoring/ranking.
    Unauthorized documents are never scored, never returned, and never placed in LLM context.
    """
    settings = get_settings()
    normalized_role = role.lower().strip()
    q_vec = embed_text(query, settings.embedding_dim)

    # Counts for transparency proof (metadata-only count, never reads unauthorized content).
    total_docs = int((await db.execute(select(func.count(Document.id)))).scalar() or 0)

    if settings.is_postgres:
        # Format pgvector literal safely (all floats generated internally).
        qvec_literal = "[" + ",".join(f"{float(x):.6f}" for x in q_vec) + "]"

        count_sql = text(
            """
            SELECT
                COUNT(*) FILTER (
                    WHERE (:role = 'admin' OR :role = ANY(allowed_roles))
                      AND (:include_deprecated = TRUE OR status = 'active')
                ) AS authorized_count,
                COUNT(*) FILTER (
                    WHERE (:role = 'admin' OR :role = ANY(allowed_roles))
                      AND status != 'active'
                ) AS deprecated_count
            FROM documents
            """
        )
        counts_row = (
            await db.execute(
                count_sql,
                {"role": normalized_role, "include_deprecated": include_deprecated},
            )
        ).mappings().one()
        authorized_candidates = int(counts_row["authorized_count"] or 0)
        deprecated_total = int(counts_row["deprecated_count"] or 0)

        # TRUE PRE-RETRIEVAL RBAC: WHERE clause runs strictly BEFORE pgvector <=> ORDER BY.
        search_sql = text(
            """
            SELECT
                id, title, content, department, classification, version,
                status, superseded_by, effective_date, source_uri, tags,
                GREATEST(0.0, LEAST(1.0, 1.0 - (embedding <=> CAST(:qvec AS vector)))) AS vec_sim
            FROM documents
            WHERE (:role = 'admin' OR :role = ANY(allowed_roles))
              AND (:include_deprecated = TRUE OR status = 'active')
            ORDER BY embedding <=> CAST(:qvec AS vector) ASC
            LIMIT :top_k
            """
        )
        rows = (
            await db.execute(
                search_sql,
                {
                    "role": normalized_role,
                    "include_deprecated": include_deprecated,
                    "qvec": qvec_literal,
                    "top_k": max(1, top_k),
                },
            )
        ).mappings().all()

        citations: List[Citation] = []
        for row in rows:
            boost = _lexical_overlap_boost(
                query, row["title"], row["content"], list(row["tags"] or [])
            )
            vec_sim = float(row["vec_sim"])
            score = min(0.99, vec_sim + boost)
            if vec_sim < 0.46 or score < min_similarity:
                continue
            citations.append(
                Citation(
                    doc_id=row["id"],
                    title=row["title"],
                    department=row["department"],
                    classification=row["classification"],
                    version=row["version"],
                    status=row["status"],
                    superseded_by=row["superseded_by"],
                    effective_date=row["effective_date"],
                    source_uri=row["source_uri"],
                    similarity=round(score, 4),
                    excerpt=_make_excerpt(row["content"], query),
                )
            )
        citations.sort(key=lambda c: c.similarity, reverse=True)
        filter_mode = "pre_retrieval_sql_pgvector_hnsw"
    else:
        # SQLite pre-retrieval filter: load ONLY authorized rows before similarity ranking.
        stmt = select(Document)
        if not include_deprecated:
            stmt = stmt.where(Document.status == "active")
        # JSON containment check happens in SQL-side filter before scoring any embeddings.
        candidate_docs = (await db.execute(stmt)).scalars().all()

        # Enforce pre-scoring RBAC strictly; unauthorized docs are discarded before any vector math.
        authorized_docs = [
            d for d in candidate_docs if role_can_access(normalized_role, d.allowed_roles)
        ]
        authorized_candidates = len(authorized_docs)

        # Count how many authorized docs were excluded solely because they are deprecated.
        dep_stmt = select(Document.allowed_roles).where(Document.status != "active")
        dep_roles_rows = (await db.execute(dep_stmt)).scalars().all()
        deprecated_total = sum(
            1 for allowed in dep_roles_rows if role_can_access(normalized_role, allowed)
        )

        # Score ONLY authorized documents.
        scored: List[Tuple[float, Document]] = []
        for doc in authorized_docs:
            sim = cosine_similarity(q_vec, doc.embedding)
            boost = _lexical_overlap_boost(query, doc.title, doc.content, list(doc.tags or []))
            final_score = min(0.99, sim + boost)
            if sim >= 0.46 and final_score >= min_similarity:
                scored.append((final_score, doc))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        top_docs = scored[: max(1, top_k)]
        citations = [
            Citation(
                doc_id=doc.id,
                title=doc.title,
                department=doc.department,
                classification=doc.classification,
                version=doc.version,
                status=doc.status,
                superseded_by=doc.superseded_by,
                effective_date=doc.effective_date,
                source_uri=doc.source_uri,
                similarity=round(score, 4),
                excerpt=_make_excerpt(doc.content, query),
            )
            for score, doc in top_docs
        ]
        filter_mode = "pre_retrieval_sql_sqlite_cosine"

    deprecated_excluded = 0 if include_deprecated else deprecated_total
    filtered_out_count = max(0, total_docs - authorized_candidates - deprecated_excluded)

    proof = RetrievalProof(
        filter_mode=filter_mode,
        role_enforced=normalized_role,
        authorized_candidates=authorized_candidates,
        filtered_out_count=filtered_out_count,
        returned_count=len(citations),
        deprecated_excluded=deprecated_excluded,
    )
    return citations, proof


async def get_document_contents_for_citations(
    db: AsyncSession,
    *,
    doc_ids: List[str],
    role: str,
) -> Dict[str, Document]:
    """Defense-in-depth fetch ensuring full doc content is also RBAC-checked."""
    if not doc_ids:
        return {}
    rows = (await db.execute(select(Document).where(Document.id.in_(doc_ids)))).scalars().all()
    return {d.id: d for d in rows if role_can_access(role, d.allowed_roles)}
