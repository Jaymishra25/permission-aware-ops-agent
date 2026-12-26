"""Async SQLAlchemy setup, pgvector init, Redis helper, and immutable audit logging."""

from __future__ import annotations

import hashlib
import json
import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict, Optional

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from app.config import get_settings
from app.models import AuditLog, Base, utcnow

logger = logging.getLogger(__name__)

GENESIS_HASH = "0" * 64

_engine: Optional[AsyncEngine] = None
_session_factory: Optional[async_sessionmaker[AsyncSession]] = None
_redis_client: Any = None
_audit_lock_fallback = False

IMMUTABILITY_TRIGGER_SQL = """
CREATE OR REPLACE FUNCTION prevent_audit_log_mutation()
RETURNS TRIGGER AS $$
BEGIN
    RAISE EXCEPTION 'audit_logs is append-only and immutable (attempted % on id=%)', TG_OP, OLD.id;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_audit_logs_immutable ON audit_logs;

CREATE TRIGGER trg_audit_logs_immutable
BEFORE UPDATE OR DELETE ON audit_logs
FOR EACH ROW EXECUTE FUNCTION prevent_audit_log_mutation();
"""

SQLITE_IMMUTABILITY_TRIGGERS = [
    """
    CREATE TRIGGER IF NOT EXISTS trg_audit_logs_no_update
    BEFORE UPDATE ON audit_logs
    BEGIN
        SELECT RAISE(ABORT, 'audit_logs is append-only and immutable');
    END;
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_audit_logs_no_delete
    BEFORE DELETE ON audit_logs
    BEGIN
        SELECT RAISE(ABORT, 'audit_logs is append-only and immutable');
    END;
    """,
]


def get_engine() -> AsyncEngine:
    """Return or initialize the shared async SQLAlchemy engine."""
    global _engine, _session_factory
    if _engine is None:
        settings = get_settings()
        connect_args: Dict[str, Any] = {}
        engine_kwargs: Dict[str, Any] = {"echo": False, "future": True}
        if settings.is_postgres:
            engine_kwargs["pool_pre_ping"] = True
            engine_kwargs["pool_size"] = 10
            engine_kwargs["max_overflow"] = 20
        elif settings.is_sqlite:
            connect_args["check_same_thread"] = False
            engine_kwargs["connect_args"] = connect_args
        _engine = create_async_engine(settings.database_url, **engine_kwargs)
        _session_factory = async_sessionmaker(
            bind=_engine,
            class_=AsyncSession,
            expire_on_commit=False,
        )
    return _engine


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    if _session_factory is None:
        get_engine()
    assert _session_factory is not None
    return _session_factory


async def reset_db_engine() -> None:
    """Dispose and reset cached engine (useful for tests/evals switching DATABASE_URL)."""
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
    _engine = None
    _session_factory = None


async def get_db() -> AsyncIterator[AsyncSession]:
    """FastAPI dependency yielding an async database session."""
    factory = get_session_factory()
    async with factory() as session:
        yield session


@asynccontextmanager
async def session_scope() -> AsyncIterator[AsyncSession]:
    """Context manager for scripts, background tasks, and eval runners."""
    factory = get_session_factory()
    async with factory() as session:
        yield session


async def init_db() -> None:
    """Create pgvector extension, schema tables, indexes, and immutable audit triggers."""
    settings = get_settings()
    engine = get_engine()

    async with engine.begin() as conn:
        if settings.is_postgres:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)

        if settings.is_postgres:
            for statement in [
                s.strip() for s in IMMUTABILITY_TRIGGER_SQL.split("$$ LANGUAGE plpgsql;")
            ]:
                if not statement:
                    continue
                if statement.startswith("CREATE OR REPLACE FUNCTION"):
                    await conn.execute(text(statement + "$$ LANGUAGE plpgsql;"))
                else:
                    for sub in statement.split(";"):
                        if sub.strip():
                            await conn.execute(text(sub.strip()))
            # Create IVFFlat/HNSW-ready index using cosine ops (HNSW works cleanly on small datasets too).
            await conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_documents_embedding_cosine "
                    "ON documents USING hnsw (embedding vector_cosine_ops)"
                )
            )
            await conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_documents_allowed_roles_gin "
                    "ON documents USING gin (allowed_roles)"
                )
            )
        else:
            for trig in SQLITE_IMMUTABILITY_TRIGGERS:
                await conn.execute(text(trig))

    logger.info("Database schema and immutable audit triggers initialized.")


async def init_redis() -> Any:
    """Connect to Redis if available; gracefully report unavailable otherwise."""
    global _redis_client
    settings = get_settings()
    try:
        import redis.asyncio as aioredis  # type: ignore

        client = aioredis.from_url(settings.redis_url, encoding="utf-8", decode_responses=True)
        await client.ping()
        _redis_client = client
        logger.info("Connected to Redis at %s", settings.redis_url)
        return _redis_client
    except Exception as exc:
        logger.warning("Redis unavailable (%s); continuing with in-memory fallback.", exc)
        _redis_client = None
        return None


def get_redis() -> Any:
    return _redis_client


async def close_redis() -> None:
    global _redis_client
    if _redis_client is not None:
        try:
            await _redis_client.aclose()
        except Exception:
            pass
        _redis_client = None


async def publish_hitl_notification(payload: Dict[str, Any]) -> bool:
    """Push a pending HITL approval notification into Redis pub/sub & queue."""
    client = get_redis()
    if client is None:
        return False
    try:
        encoded = json.dumps(payload, default=str)
        await client.lpush("hitl:pending_queue", encoded)
        await client.ltrim("hitl:pending_queue", 0, 199)
        await client.publish("hitl:notifications", encoded)
        return True
    except Exception as exc:
        logger.warning("Failed to publish HITL notification to Redis: %s", exc)
        return False


def _canonical_audit_payload(
    *,
    timestamp_iso: str,
    request_id: str,
    actor_id: str,
    actor_username: str,
    actor_role: str,
    action: str,
    resource: str,
    decision: str,
    details: Dict[str, Any],
    prev_hash: str,
) -> str:
    payload = {
        "timestamp": timestamp_iso,
        "request_id": request_id,
        "actor_id": actor_id,
        "actor_username": actor_username,
        "actor_role": actor_role,
        "action": action,
        "resource": resource,
        "decision": decision,
        "details": details,
        "prev_hash": prev_hash,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def compute_audit_hash(
    *,
    timestamp_iso: str,
    request_id: str,
    actor_id: str,
    actor_username: str,
    actor_role: str,
    action: str,
    resource: str,
    decision: str,
    details: Dict[str, Any],
    prev_hash: str,
) -> str:
    canonical = _canonical_audit_payload(
        timestamp_iso=timestamp_iso,
        request_id=request_id,
        actor_id=actor_id,
        actor_username=actor_username,
        actor_role=actor_role,
        action=action,
        resource=resource,
        decision=decision,
        details=details,
        prev_hash=prev_hash,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _normalize_ts_iso(dt: Any) -> str:
    """Normalize timestamps identically across PostgreSQL (tz-aware) and SQLite (naive UTC)."""
    from datetime import timezone

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.isoformat(timespec="microseconds")


async def append_audit_log(
    db: AsyncSession,
    *,
    request_id: str,
    actor_id: str,
    actor_username: str,
    actor_role: str,
    action: str,
    resource: str,
    decision: str,
    details: Optional[Dict[str, Any]] = None,
    latency_ms: Optional[float] = None,
    commit: bool = True,
) -> AuditLog:
    """Append a tamper-evident hash-chained entry to audit_logs."""
    last_row = (
        await db.execute(select(AuditLog).order_by(AuditLog.id.desc()).limit(1))
    ).scalar_one_or_none()
    prev_hash = last_row.entry_hash if last_row else GENESIS_HASH
    ts = utcnow()
    ts_iso = _normalize_ts_iso(ts)
    clean_details = details or {}
    entry_hash = compute_audit_hash(
        timestamp_iso=ts_iso,
        request_id=request_id,
        actor_id=actor_id,
        actor_username=actor_username,
        actor_role=actor_role,
        action=action,
        resource=resource,
        decision=decision,
        details=clean_details,
        prev_hash=prev_hash,
    )
    entry = AuditLog(
        timestamp=ts,
        request_id=request_id,
        actor_id=actor_id,
        actor_username=actor_username,
        actor_role=actor_role,
        action=action,
        resource=resource,
        decision=decision,
        details=clean_details,
        prev_hash=prev_hash,
        entry_hash=entry_hash,
        latency_ms=round(latency_ms, 2) if latency_ms is not None else None,
    )
    db.add(entry)
    if commit:
        await db.commit()
        await db.refresh(entry)
    else:
        await db.flush()
    return entry


async def verify_audit_chain(db: AsyncSession) -> Dict[str, Any]:
    """Recompute the full SHA-256 hash chain and verify immutability trigger presence."""
    settings = get_settings()
    rows = (await db.execute(select(AuditLog).order_by(AuditLog.id.asc()))).scalars().all()
    expected_prev = GENESIS_HASH
    for row in rows:
        if row.prev_hash != expected_prev:
            return {
                "valid": False,
                "total_entries": len(rows),
                "head_hash": expected_prev,
                "broken_at_id": row.id,
                "immutability_trigger_active": await _check_immutability_trigger(db, settings.is_postgres),
                "message": f"Hash chain link broken at audit log id={row.id}.",
            }
        recomputed = compute_audit_hash(
            timestamp_iso=_normalize_ts_iso(row.timestamp),
            request_id=row.request_id,
            actor_id=row.actor_id,
            actor_username=row.actor_username,
            actor_role=row.actor_role,
            action=row.action,
            resource=row.resource,
            decision=row.decision,
            details=row.details or {},
            prev_hash=row.prev_hash,
        )
        if recomputed != row.entry_hash:
            return {
                "valid": False,
                "total_entries": len(rows),
                "head_hash": expected_prev,
                "broken_at_id": row.id,
                "immutability_trigger_active": await _check_immutability_trigger(db, settings.is_postgres),
                "message": f"Hash mismatch detected at audit log id={row.id} (possible tampering).",
            }
        expected_prev = row.entry_hash

    trigger_active = await _check_immutability_trigger(db, settings.is_postgres)
    return {
        "valid": True,
        "total_entries": len(rows),
        "head_hash": expected_prev,
        "broken_at_id": None,
        "immutability_trigger_active": trigger_active,
        "message": (
            f"All {len(rows)} audit entries verified intact."
            + (" Append-only DB trigger active." if trigger_active else "")
        ),
    }


async def _check_immutability_trigger(db: AsyncSession, is_postgres: bool) -> bool:
    try:
        if is_postgres:
            res = await db.execute(
                text(
                    "SELECT COUNT(*) FROM pg_trigger "
                    "WHERE tgname = 'trg_audit_logs_immutable'"
                )
            )
            return int(res.scalar() or 0) > 0
        res = await db.execute(
            text(
                "SELECT COUNT(*) FROM sqlite_master "
                "WHERE type='trigger' AND name IN ('trg_audit_logs_no_update', 'trg_audit_logs_no_delete')"
            )
        )
        return int(res.scalar() or 0) == 2
    except Exception:
        return False


async def check_db_health(db: AsyncSession) -> Dict[str, Any]:
    """Return DB dialect, connectivity, and pgvector extension availability."""
    settings = get_settings()
    try:
        await db.execute(text("SELECT 1"))
        pgvector_active = False
        if settings.is_postgres:
            res = await db.execute(
                text("SELECT COUNT(*) FROM pg_extension WHERE extname = 'vector'")
            )
            pgvector_active = int(res.scalar() or 0) > 0
        return {
            "status": "ok",
            "dialect": "postgresql" if settings.is_postgres else "sqlite",
            "pgvector_enabled": pgvector_active,
            "vector_mode": "pgvector_hnsw_pre_filter" if pgvector_active else "sqlite_pre_filter_cosine",
        }
    except Exception as exc:
        return {"status": "error", "error": str(exc)}
