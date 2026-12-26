"""SQLAlchemy async ORM models with pgvector support and SQLite compatibility."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, List, Optional

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    Text,
    TypeDecorator,
)
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

try:
    from pgvector.sqlalchemy import Vector as PgVectorType
except ImportError:  # pragma: no cover - optional when running lightweight local evals
    PgVectorType = None


def utcnow() -> datetime:
    """Timezone-aware UTC timestamp helper."""
    return datetime.now(timezone.utc)


def new_id(prefix: str = "") -> str:
    """Generate a compact unique string ID."""
    token = uuid.uuid4().hex[:16]
    return f"{prefix}{token}" if prefix else token


class EmbeddingVector(TypeDecorator):
    """Stores embeddings as pgvector VECTOR(dim) on Postgres and JSON float list on SQLite."""

    impl = JSON
    cache_ok = True

    def __init__(self, dim: int = 128) -> None:
        super().__init__()
        self.dim = dim

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql" and PgVectorType is not None:
            return dialect.type_descriptor(PgVectorType(self.dim))
        return dialect.type_descriptor(JSON())

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        vec = [float(x) for x in value]
        if dialect.name == "postgresql" and PgVectorType is not None:
            return vec
        return vec

    def process_result_value(self, value, dialect):
        if value is None:
            return None
        return [float(x) for x in value]


class RoleArray(TypeDecorator):
    """Stores allowed_roles as PostgreSQL TEXT[] (for ANY() pre-retrieval filter) or JSON."""

    impl = JSON
    cache_ok = True

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql":
            return dialect.type_descriptor(ARRAY(String(64)))
        return dialect.type_descriptor(JSON())

    def process_bind_param(self, value, dialect):
        if value is None:
            return []
        return [str(v).lower().strip() for v in value]

    def process_result_value(self, value, dialect):
        if value is None:
            return []
        return list(value)


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


class User(Base):
    """Enterprise user with RBAC role and department claim."""

    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: new_id("usr_"))
    username: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    full_name: Mapped[str] = mapped_column(String(128), nullable=False)
    email: Mapped[str] = mapped_column(String(160), unique=True, nullable=False)
    role: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    department: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    password_hash: Mapped[str] = mapped_column(String(256), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class Document(Base):
    """Knowledge base document with pre-retrieval RBAC metadata and vector embedding."""

    __tablename__ = "documents"
    __table_args__ = (
        Index("ix_documents_dept_status", "department", "status"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    title: Mapped[str] = mapped_column(String(256), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    department: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    classification: Mapped[str] = mapped_column(String(32), nullable=False, default="internal")
    allowed_roles: Mapped[List[str]] = mapped_column(RoleArray(), nullable=False)
    version: Mapped[str] = mapped_column(String(32), nullable=False, default="1.0")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="active", index=True)
    superseded_by: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    effective_date: Mapped[str] = mapped_column(String(32), nullable=False, default="2026-01-01")
    source_uri: Mapped[str] = mapped_column(String(256), nullable=False)
    tags: Mapped[List[str]] = mapped_column(JSON, nullable=False, default=list)
    embedding: Mapped[List[float]] = mapped_column(EmbeddingVector(128), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class Ticket(Base):
    """Operational ticket across HR, Finance, Engineering, and IT departments."""

    __tablename__ = "tickets"
    __table_args__ = (
        Index("ix_tickets_dept_status", "department", "status"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    title: Mapped[str] = mapped_column(String(256), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    department: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    priority: Mapped[str] = mapped_column(String(32), nullable=False, default="medium")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="open", index=True)
    owner_username: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    allowed_roles: Mapped[List[str]] = mapped_column(RoleArray(), nullable=False)
    resolution_note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )


class ApprovalRequest(Base):
    """Persistent HITL approval queue item for paused LangGraph write operations."""

    __tablename__ = "approval_requests"
    __table_args__ = (
        Index("ix_approvals_status_created", "status", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: new_id("apr_"))
    thread_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    request_id: Mapped[str] = mapped_column(String(64), nullable=False)
    requester_username: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    requester_role: Mapped[str] = mapped_column(String(32), nullable=False)
    requester_department: Mapped[str] = mapped_column(String(64), nullable=False)
    original_query: Mapped[str] = mapped_column(Text, nullable=False)
    agent_route: Mapped[str] = mapped_column(String(64), nullable=False)
    tool_name: Mapped[str] = mapped_column(String(64), nullable=False)
    tool_args: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    risk_level: Mapped[str] = mapped_column(String(32), nullable=False, default="medium")
    approver_roles: Mapped[List[str]] = mapped_column(RoleArray(), nullable=False)
    rationale: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending", index=True)
    reviewer_username: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    reviewer_role: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    reviewer_note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    execution_result: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    decided_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class AuditLog(Base):
    """Append-only, hash-chained immutable audit log (enforced by PG trigger)."""

    __tablename__ = "audit_logs"
    __table_args__ = (
        Index("ix_audit_actor_ts", "actor_username", "timestamp"),
        Index("ix_audit_action_ts", "action", "timestamp"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    request_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    actor_id: Mapped[str] = mapped_column(String(64), nullable=False)
    actor_username: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    actor_role: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    action: Mapped[str] = mapped_column(String(96), nullable=False)
    resource: Mapped[str] = mapped_column(String(128), nullable=False)
    decision: Mapped[str] = mapped_column(String(32), nullable=False)
    details: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    prev_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    entry_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    latency_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
